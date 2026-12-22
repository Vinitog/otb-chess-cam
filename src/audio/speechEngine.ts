/**
 * Hands-free Audio Feedback Manager combining Web Audio API chimes and Web Speech API TTS.
 *
 * Implements `AudioCueHandler` (`playCue` + `handleCue` + `stopAll`) with strict mobile /
 * iOS Safari audio hygiene:
 * - Single `unlock()` gesture call primes both `AudioContext` and a silent `SpeechSynthesisUtterance`.
 * - Cancels stale queued utterances on priority state changes so rapid events never pile up.
 * - Keeps active utterances referenced until completion to avoid WebKit/Chromium GC truncation.
 * - Prefers high-quality local English voices for offline reliability and natural cadence.
 * - Records every audio/speech event in a bounded ring buffer (`getLog`, `onLogUpdate`) so
 *   the PWA HUD can always show live subtitles/captions even while muted.
 */

import type {
  AudioCue,
  AudioCueHandler,
  AudioCuePriority,
  AudioCueType,
  MoveDetail,
  PlayerColor,
} from '../types/index.ts';
import {
  formatCueAnnouncement,
  inferGameEventSoundKind,
  type AnnouncementVerbosity,
} from './moveAnnouncer.ts';
import { SoundEffects, type GameEventSoundKind } from './soundEffects.ts';

export interface SpeechSynthesisVoiceLike {
  name: string;
  lang: string;
  localService: boolean;
  default?: boolean;
  voiceURI?: string;
}

export interface SpeechSynthesisUtteranceLike {
  text: string;
  lang: string;
  rate: number;
  pitch: number;
  volume: number;
  voice: SpeechSynthesisVoiceLike | null;
  onstart: ((ev: unknown) => void) | null;
  onend: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
}

export interface SpeechSynthesisLike {
  readonly speaking: boolean;
  readonly pending: boolean;
  readonly paused?: boolean;
  speak(utterance: SpeechSynthesisUtteranceLike): void;
  cancel(): void;
  pause?(): void;
  resume?(): void;
  getVoices(): SpeechSynthesisVoiceLike[];
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

export interface AudioFeedbackSettings {
  /** Master mute switch (silences both chimes and speech, while still recording HUD captions). */
  muted: boolean;
  /** Enable synthesized Web Audio API chimes. Default: true. */
  chimesEnabled: boolean;
  /** Enable spoken Web Speech API callouts. Default: true. */
  speechEnabled: boolean;
  /** Move announcement verbosity preset ('concise' default vs 'guided'). */
  verbosity: AnnouncementVerbosity;
  /** Speech synthesis playback rate, clamped to [0.8, 1.4]. Default: 1.05. */
  speechRate: number;
  /** Master volume in [0, 1] for both chimes and speech. Default: 0.9. */
  volume: number;
  /** Optional local player color used to distinguish victory vs loss chimes on game over. */
  playerColor?: PlayerColor;
}

export interface AudioEventLogEntry {
  id: number;
  timestamp: number;
  cueType: AudioCueType;
  text: string;
  priority: AudioCuePriority;
  spoken: boolean;
  chimePlayed: boolean;
  muted: boolean;
  uci?: string;
  san?: string;
}

export type AudioLogListener = (
  entries: AudioEventLogEntry[],
  latest: AudioEventLogEntry | null
) => void;

export interface UnlockResult {
  audioUnlocked: boolean;
  speechUnlocked: boolean;
}

export interface SpeechErrorInfo {
  error: string;
  cueType: AudioCueType | null;
  voiceName: string | null;
  voiceLocal: boolean | null;
  voiceCount: number;
  retriedWithDefault: boolean;
  speaking: boolean;
  pending: boolean;
  paused: boolean;
}

export interface SpeechDiagnostics {
  supported: boolean;
  voiceCount: number;
  selectedVoiceName: string | null;
  selectedVoiceLocal: boolean | null;
  avoidExplicitVoice: boolean;
  lastError: string | null;
  lastErrorAtMs: number;
  lastStartedAtMs: number;
  speaking: boolean;
  pending: boolean;
  paused: boolean;
}

export interface AudioFeedbackManagerOptions {
  settings?: Partial<AudioFeedbackSettings>;
  /** Maximum ring buffer entries retained for HUD captions. Default: 50. */
  maxLogEntries?: number;
  /** Optional SoundEffects instance (created automatically if omitted). */
  soundEffects?: SoundEffects;
  /** Optional SpeechSynthesis override for deterministic testing. */
  speechSynthesis?: SpeechSynthesisLike | null;
  /** Optional utterance factory override for deterministic testing. */
  utteranceFactory?: (text: string) => SpeechSynthesisUtteranceLike;
  /**
   * Delay in ms between `speechSynthesis.cancel()` and the next `speechSynthesis.speak()`
   * when preempting an active utterance. Defaults to 60ms in real browsers (prevents Android
   * Chrome's async `TextToSpeech.stop()` IPC from swallowing the new utterance) and 0ms when
   * an injected mock `speechSynthesis` is provided.
   */
  postCancelDelayMs?: number;
  /** Optional callback invoked on non-canceled Web Speech API errors for telemetry. */
  onSpeechError?: (info: SpeechErrorInfo) => void;
}

export const DEFAULT_AUDIO_SETTINGS: AudioFeedbackSettings = {
  muted: false,
  chimesEnabled: true,
  speechEnabled: true,
  verbosity: 'concise',
  speechRate: 1.05,
  volume: 0.9,
};

/** After falling back to the system voice, try the selected voice again after this long. */
const VOICE_FALLBACK_RETRY_MS = 3 * 60_000;

const PRIORITY_RANK: Record<AudioCuePriority, number> = {
  low: 1,
  normal: 2,
  high: 3,
  urgent: 4,
};

const PREFERRED_VOICE_PATTERNS = [
  /enhanced/i,
  /premium/i,
  /natural/i,
  /neural/i,
  /siri/i,
  /samantha/i,
  /daniel/i,
  /karen/i,
  /moira/i,
  /tessa/i,
  /alex/i,
  /ava/i,
  /aria/i,
  /google us english/i,
  /google uk english/i,
];

const PENALIZED_VOICE_PATTERNS = [
  /espeak/i,
  /albert/i,
  /bad news/i,
  /bahh/i,
  /bells/i,
  /boing/i,
  /bubbles/i,
  /cellos/i,
  /deranged/i,
  /good news/i,
  /hysterical/i,
  /pipe organ/i,
  /trinoids/i,
  /whisper/i,
  /zarvox/i,
];

function clamp(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function getDefaultSpeechSynthesis(): SpeechSynthesisLike | null {
  const scope = globalThis as unknown as {
    speechSynthesis?: SpeechSynthesisLike;
    window?: { speechSynthesis?: SpeechSynthesisLike };
  };
  return scope.speechSynthesis ?? scope.window?.speechSynthesis ?? null;
}

function defaultUtteranceFactory(text: string): SpeechSynthesisUtteranceLike {
  const scope = globalThis as unknown as {
    SpeechSynthesisUtterance?: new (text: string) => SpeechSynthesisUtteranceLike;
    window?: {
      SpeechSynthesisUtterance?: new (text: string) => SpeechSynthesisUtteranceLike;
    };
  };
  const Ctor = scope.SpeechSynthesisUtterance ?? scope.window?.SpeechSynthesisUtterance;
  if (Ctor) {
    return new Ctor(text);
  }
  return {
    text,
    lang: 'en-US',
    rate: 1,
    pitch: 1,
    volume: 1,
    voice: null,
    onstart: null,
    onend: null,
    onerror: null,
  };
}

/**
 * Rank available speech synthesis voices and pick the best local English voice.
 */
export function selectBestEnglishVoice(
  voices: readonly SpeechSynthesisVoiceLike[]
): SpeechSynthesisVoiceLike | null {
  if (!voices || voices.length === 0) return null;

  let bestVoice: SpeechSynthesisVoiceLike | null = null;
  let bestScore = -Infinity;

  for (const voice of voices) {
    let score = 0;
    const lang = (voice.lang || '').toLowerCase();
    const name = voice.name || '';

    const isEnglish = lang === 'en' || lang.startsWith('en-') || lang.startsWith('en_');
    if (isEnglish) {
      score += 100;
      if (lang === 'en-us' || lang === 'en_us') {
        score += 12;
      } else if (lang === 'en-gb' || lang === 'en_gb') {
        score += 10;
      }
    }

    if (voice.localService) {
      score += 50;
    }

    if (isEnglish && voice.default) {
      score += 8;
    }

    if (PREFERRED_VOICE_PATTERNS.some((pattern) => pattern.test(name))) {
      score += 25;
    }

    if (PENALIZED_VOICE_PATTERNS.some((pattern) => pattern.test(name))) {
      score -= 45;
    }

    if (score > bestScore) {
      bestScore = score;
      bestVoice = voice;
    }
  }

  return bestVoice ?? voices.find((v) => v.default) ?? voices[0] ?? null;
}

export class AudioFeedbackManager implements AudioCueHandler {
  private settings: AudioFeedbackSettings;
  private readonly soundEffects: SoundEffects;
  private readonly synth: SpeechSynthesisLike | null;
  private readonly utteranceFactory: (text: string) => SpeechSynthesisUtteranceLike;
  private readonly maxLogEntries: number;
  private readonly postCancelDelayMs: number;
  private readonly onSpeechError?: (info: SpeechErrorInfo) => void;

  private selectedVoice: SpeechSynthesisVoiceLike | null = null;
  private alternateVoice: SpeechSynthesisVoiceLike | null = null;
  /** 0 = selectedVoice, 1 = OS untouched default (voice=null, lang=''), 2 = alternate English voice */
  private voiceFallbackStage = 0;
  private voiceFallbackAtMs = 0;
  private avoidExplicitVoice = false;
  private lastSpeechError: string | null = null;
  private lastSpeechErrorAtMs = 0;
  private lastSpeechStartedAtMs = 0;
  private speechUnlocked = false;
  private disposed = false;
  private primerUtterance: SpeechSynthesisUtteranceLike | null = null;
  private pendingSpeakTimer: ReturnType<typeof setTimeout> | null = null;
  private deferredSpeakQueue: Array<() => void> = [];
  private activeUtterances = new Map<
    SpeechSynthesisUtteranceLike,
    { priority: AudioCuePriority; cueType: AudioCueType | null }
  >();
  private activePriority: AudioCuePriority | null = null;
  private activeCueType: AudioCueType | null = null;
  private activeStartedAtMs = 0;

  private log: AudioEventLogEntry[] = [];
  private nextLogId = 1;
  private logListeners = new Set<AudioLogListener>();
  private readonly voicesChangedHandler: (() => void) | null = null;

  constructor(options: AudioFeedbackManagerOptions = {}) {
    this.settings = {
      ...DEFAULT_AUDIO_SETTINGS,
      ...options.settings,
      speechRate: clamp(
        options.settings?.speechRate ?? DEFAULT_AUDIO_SETTINGS.speechRate,
        0.8,
        1.4
      ),
      volume: clamp(options.settings?.volume ?? DEFAULT_AUDIO_SETTINGS.volume, 0, 1),
    };

    this.maxLogEntries = Math.max(1, options.maxLogEntries ?? 50);
    this.soundEffects =
      options.soundEffects ??
      new SoundEffects({
        volume: this.settings.volume,
        muted: this.settings.muted || !this.settings.chimesEnabled,
      });

    this.synth =
      options.speechSynthesis !== undefined
        ? options.speechSynthesis
        : getDefaultSpeechSynthesis();
    this.utteranceFactory = options.utteranceFactory ?? defaultUtteranceFactory;
    this.postCancelDelayMs =
      options.postCancelDelayMs !== undefined
        ? Math.max(0, options.postCancelDelayMs)
        : options.speechSynthesis === undefined
          ? 60
          : 0;
    this.onSpeechError = options.onSpeechError;

    this.syncSoundEffectsState();
    this.refreshVoice();

    if (this.synth && typeof this.synth.addEventListener === 'function') {
      this.voicesChangedHandler = () => this.refreshVoice();
      this.synth.addEventListener('voiceschanged', this.voicesChangedHandler);
    }
  }

  /**
   * Unlock and prime both Web Audio API and Web Speech API on the first user gesture.
   * Mandatory for reliable playback on iOS Safari and mobile Chrome.
   *
   * Skips queuing a silent primer once speech is already unlocked, while speech is active,
   * or when the caller is about to speak a real utterance immediately (`skipSpeechPrimer: true`)
   * so Android Chrome never hits a primer-then-cancel race.
   */
  public unlock(options: { skipSpeechPrimer?: boolean } = {}): Promise<UnlockResult> {
    const audioPromise = this.soundEffects.unlockAudio();
    let speechUnlocked = this.speechUnlocked;

    if (this.synth) {
      try {
        this.refreshVoice();
        if (this.synth.paused && typeof this.synth.resume === 'function') {
          this.synth.resume();
        }
        const synthBusy = Boolean(
          this.synth.speaking ||
            this.synth.pending ||
            this.activeUtterances.size > 0 ||
            this.pendingSpeakTimer !== null
        );
        if (!this.speechUnlocked && !options.skipSpeechPrimer && !synthBusy) {
          const primer = this.utteranceFactory('');
          primer.volume = 0;
          primer.rate = 1;
          primer.lang = this.selectedVoice?.lang || 'en-US';
          if (this.selectedVoice && !this.avoidExplicitVoice) {
            primer.voice = this.selectedVoice;
          }
          const clearPrimer = () => {
            if (this.primerUtterance === primer) {
              this.primerUtterance = null;
            }
          };
          primer.onend = clearPrimer;
          primer.onerror = clearPrimer;
          this.primerUtterance = primer;
          this.synth.speak(primer);
          this.speechUnlocked = true;
          speechUnlocked = true;
        }
      } catch {
        speechUnlocked = false;
      }
    }

    return audioPromise.then((audioUnlocked) => ({
      audioUnlocked,
      speechUnlocked,
    }));
  }

  public getLastSpeechError(): string | null {
    return this.lastSpeechError;
  }

  public getLastSpeechStartedAtMs(): number {
    return this.lastSpeechStartedAtMs;
  }

  public getSpeechDiagnostics(): SpeechDiagnostics {
    let voiceCount = 0;
    if (this.synth) {
      try {
        voiceCount = this.synth.getVoices().length;
      } catch {
        voiceCount = 0;
      }
    }
    return {
      supported: Boolean(this.synth),
      voiceCount,
      selectedVoiceName: this.avoidExplicitVoice ? null : (this.selectedVoice?.name ?? null),
      selectedVoiceLocal: this.avoidExplicitVoice
        ? null
        : (this.selectedVoice?.localService ?? null),
      avoidExplicitVoice: this.avoidExplicitVoice,
      lastError: this.lastSpeechError,
      lastErrorAtMs: this.lastSpeechErrorAtMs,
      lastStartedAtMs: this.lastSpeechStartedAtMs,
      speaking: Boolean(this.synth?.speaking),
      pending: Boolean(this.synth?.pending),
      paused: Boolean(this.synth?.paused),
    };
  }

  public isUnlocked(): UnlockResult {
    return {
      audioUnlocked: this.soundEffects.isUnlocked(),
      speechUnlocked: this.speechUnlocked,
    };
  }

  public getSelectedVoice(): SpeechSynthesisVoiceLike | null {
    return this.selectedVoice;
  }

  public refreshVoice(): SpeechSynthesisVoiceLike | null {
    if (!this.synth) {
      this.selectedVoice = null;
      this.alternateVoice = null;
      return null;
    }
    try {
      const voices = this.synth.getVoices();
      this.selectedVoice = selectBestEnglishVoice(voices);
      this.alternateVoice = this.pickAlternateEnglishVoice(voices, this.selectedVoice);
    } catch {
      this.selectedVoice = null;
      this.alternateVoice = null;
    }
    return this.selectedVoice;
  }

  private pickAlternateEnglishVoice(
    voices: readonly SpeechSynthesisVoiceLike[],
    primary: SpeechSynthesisVoiceLike | null
  ): SpeechSynthesisVoiceLike | null {
    if (!voices || voices.length === 0) return null;
    const primaryLang = (primary?.lang || '').toLowerCase();
    const primaryName = primary?.name || '';
    const english = voices.filter((v) => {
      const lang = (v.lang || '').toLowerCase();
      return (
        (lang === 'en' || lang.startsWith('en-') || lang.startsWith('en_')) &&
        v.name !== primaryName &&
        !PENALIZED_VOICE_PATTERNS.some((p) => p.test(v.name || ''))
      );
    });
    if (english.length === 0) return null;
    // Prefer a different English locale (e.g. en-GB / en-IN when en-US pack is broken)
    // or a network Google voice if the local pack failed.
    const diffLocale = english.find((v) => (v.lang || '').toLowerCase() !== primaryLang);
    return diffLocale ?? english[0] ?? null;
  }

  public getSoundEffects(): SoundEffects {
    return this.soundEffects;
  }

  /**
   * Play the crisp board-locked chime when auto-calibration locks onto the physical board.
   */
  public playBoardLockedChime(): boolean {
    if (this.settings.muted || !this.settings.chimesEnabled) {
      return false;
    }
    return this.soundEffects.playBoardLocked();
  }

  /* ==========================================================================
   * Settings Management
   * ======================================================================== */

  public getSettings(): AudioFeedbackSettings {
    return { ...this.settings };
  }

  public updateSettings(patch: Partial<AudioFeedbackSettings>): AudioFeedbackSettings {
    const next: AudioFeedbackSettings = {
      ...this.settings,
      ...patch,
    };
    next.speechRate = clamp(next.speechRate, 0.8, 1.4);
    next.volume = clamp(next.volume, 0, 1);

    const becameMuted = !this.settings.muted && next.muted;
    const speechDisabled = this.settings.speechEnabled && !next.speechEnabled;

    this.settings = next;
    this.syncSoundEffectsState();

    if (becameMuted) {
      this.stopAll();
    } else if (speechDisabled) {
      this.cancelSpeech();
    }

    return this.getSettings();
  }

  public setMuted(muted: boolean): void {
    this.updateSettings({ muted });
  }

  public setChimesEnabled(chimesEnabled: boolean): void {
    this.updateSettings({ chimesEnabled });
  }

  public setSpeechEnabled(speechEnabled: boolean): void {
    this.updateSettings({ speechEnabled });
  }

  public setVerbosity(verbosity: AnnouncementVerbosity): void {
    this.updateSettings({ verbosity });
  }

  public setSpeechRate(speechRate: number): void {
    this.updateSettings({ speechRate });
  }

  public setVolume(volume: number): void {
    this.updateSettings({ volume });
  }

  /* ==========================================================================
   * AudioCueHandler Implementation
   * ======================================================================== */

  /**
   * Primary `AudioCueHandler` entrypoint.
   */
  public playCue(cue: AudioCue, moveDetail?: MoveDetail): void {
    this.handleCue(cue, moveDetail);
  }

  /**
   * Process an `AudioCue` from `GameSyncStateMachine`:
   * - Formats natural spoken phrasing honoring `verbosity`
   * - Cancels stale queued speech on priority state changes
   * - Plays matching Web Audio chime (when unmuted & `chimesEnabled`)
   * - Speaks phrasing via Web Speech API (when unmuted & `speechEnabled`)
   * - Always records the event to the caption ring buffer (even when muted)
   */
  public handleCue(cue: AudioCue, moveDetail?: MoveDetail): void {
    // Capture playerColor automatically from gameStart cues if not explicitly configured
    if (
      cue.type === 'GAME_EVENT' &&
      (cue.details?.playerColor === 'w' || cue.details?.playerColor === 'b')
    ) {
      this.settings.playerColor = cue.details.playerColor;
    }

    const text = formatCueAnnouncement(cue, {
      verbosity: this.settings.verbosity,
      moveDetail,
    });

    const canChime = !this.settings.muted && this.settings.chimesEnabled;
    const canSpeak = !this.settings.muted && this.settings.speechEnabled;

    let chimePlayed = false;
    let spoken = false;

    switch (cue.type) {
      case 'ANNOUNCE_OPPONENT_MOVE': {
        if (canChime) {
          chimePlayed = this.soundEffects.playOpponentMoveArrival();
        }
        if (canSpeak) {
          spoken = this.speak(text, {
            priority: cue.priority,
            cancelPending: true,
            cueType: cue.type,
            preserveActiveCueTypes: ['PENDING_SEND_READOUT', 'MISMATCH_WARNING'],
          });
        } else {
          this.cancelSpeechForTypes([
            'REPEAT_OPPONENT_MOVE',
            'MISMATCH_WARNING',
            'ANNOUNCE_OPPONENT_MOVE',
          ]);
        }
        break;
      }

      case 'REPEAT_OPPONENT_MOVE': {
        if (canSpeak) {
          spoken = this.speak(text, {
            priority: cue.priority,
            cancelPending: false,
            cueType: cue.type,
          });
        }
        break;
      }

      case 'CONFIRM_OPPONENT_PLACED': {
        // State resolved: silence any stale repeat, mismatch, or opponent prompt without
        // truncating a player's active "Sending ..." move readout.
        this.cancelSpeechForTypes([
          'REPEAT_OPPONENT_MOVE',
          'MISMATCH_WARNING',
          'ANNOUNCE_OPPONENT_MOVE',
        ]);
        if (canChime) {
          chimePlayed = this.soundEffects.playConfirmPlaced();
        }
        break;
      }

      case 'MISMATCH_WARNING': {
        if (canChime) {
          chimePlayed = this.soundEffects.playMismatchWarning();
        }
        if (canSpeak) {
          spoken = this.speak(text, {
            priority: cue.priority,
            cancelPending: true,
            cueType: cue.type,
            // Non-urgent AI mismatch/setup warnings queue cleanly behind an active
            // "Game started..." or in-progress mismatch hint instead of chopping it mid-sentence.
            preserveActiveCueTypes:
              cue.priority === 'urgent' ? undefined : ['GAME_EVENT', 'MISMATCH_WARNING'],
          });
        } else {
          this.cancelSpeech();
        }
        break;
      }

      case 'PENDING_SEND_READOUT': {
        if (canChime) {
          chimePlayed = this.soundEffects.playPendingSend();
        }
        if (canSpeak) {
          spoken = this.speak(text, {
            priority: cue.priority,
            cancelPending: true,
            cueType: cue.type,
          });
        } else {
          this.cancelSpeech();
        }
        break;
      }

      case 'SEND_CANCELED': {
        if (canChime) {
          chimePlayed = this.soundEffects.playSendCanceled();
        }
        if (canSpeak) {
          spoken = this.speak(text, {
            priority: cue.priority,
            cancelPending: true,
            cueType: cue.type,
          });
        } else {
          this.cancelSpeech();
        }
        break;
      }

      case 'MOVE_SENT': {
        // Let any active "Sending ..." readout finish cleanly instead of chopping it off
        // mid-sentence when the undo timer completes; only clear stale repeat/mismatch speech.
        this.cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE', 'MISMATCH_WARNING']);
        if (canChime) {
          chimePlayed = this.soundEffects.playMoveSent();
        }
        break;
      }

      case 'GAME_EVENT': {
        const kind: GameEventSoundKind = inferGameEventSoundKind(
          cue,
          this.settings.playerColor
        );
        if (canChime) {
          chimePlayed = this.soundEffects.playGameEvent(kind);
        }
        if (canSpeak) {
          spoken = this.speak(text, {
            priority: cue.priority,
            cancelPending: true,
            cueType: cue.type,
            preserveActiveCueTypes: [
              'PENDING_SEND_READOUT',
              'ANNOUNCE_OPPONENT_MOVE',
              'MISMATCH_WARNING',
            ],
          });
        } else {
          this.cancelSpeech();
        }
        break;
      }
    }

    this.recordLog({
      id: this.nextLogId++,
      timestamp: cue.timestamp || Date.now(),
      cueType: cue.type,
      text,
      priority: cue.priority,
      spoken,
      chimePlayed,
      muted: this.settings.muted,
      uci: cue.uci,
      san: cue.san,
    });
  }

  /**
   * Speak arbitrary text with mobile-safe queue cancellation hygiene.
   */
  public speak(
    text: string,
    options: {
      priority?: AudioCuePriority;
      cancelPending?: boolean;
      cueType?: AudioCueType | null;
      preserveActiveCueTypes?: readonly AudioCueType[];
    } = {}
  ): boolean {
    return this.speakInternal(text, options, false);
  }

  private speakInternal(
    text: string,
    options: {
      priority?: AudioCuePriority;
      cancelPending?: boolean;
      cueType?: AudioCueType | null;
      preserveActiveCueTypes?: readonly AudioCueType[];
    },
    retriedWithDefaultVoice: boolean
  ): boolean {
    const trimmed = text.trim();
    if (!trimmed || this.disposed) return false;
    if (this.settings.muted || !this.settings.speechEnabled || this.settings.volume <= 0) {
      return false;
    }
    if (!this.synth) {
      return false;
    }

    // Recover from mobile Chrome/Safari utterances whose `onend` callback never fired (>15s stale)
    if (
      this.activeUtterances.size > 0 &&
      this.activeStartedAtMs > 0 &&
      Date.now() - this.activeStartedAtMs > 15_000
    ) {
      this.activeUtterances.clear();
      this.activePriority = null;
      this.activeCueType = null;
      this.activeStartedAtMs = 0;
    }

    const priority: AudioCuePriority = options.priority ?? 'normal';
    const incomingRank = PRIORITY_RANK[priority];
    const activeRank = this.activePriority ? PRIORITY_RANK[this.activePriority] : 0;
    const isBusy = Boolean(
      this.synth.speaking ||
        this.synth.pending ||
        this.activeUtterances.size > 0 ||
        this.pendingSpeakTimer !== null
    );

    // Never let a lower-priority repeat interrupt or pile up behind a higher-priority active announcement
    if (!retriedWithDefaultVoice && isBusy && !options.cancelPending && incomingRank < activeRank) {
      return false;
    }

    // Do not interrupt or queue a duplicate MISMATCH_WARNING while one is already actively speaking
    if (
      !retriedWithDefaultVoice &&
      isBusy &&
      options.cueType === 'MISMATCH_WARNING' &&
      this.activeCueType === 'MISMATCH_WARNING' &&
      priority !== 'urgent' &&
      Date.now() - this.activeStartedAtMs < 6500
    ) {
      return false;
    }

    // Protect a recently started readout (e.g. "Sending Knight f3" or "Wrong move...") from being
    // chopped mid-sentence when another event arrives; cap protection at 6.5s so stuck mobile
    // TTS callbacks can never stall the speech queue.
    const preserveActive =
      Boolean(options.preserveActiveCueTypes?.length) &&
      isBusy &&
      this.activeCueType !== null &&
      options.preserveActiveCueTypes!.includes(this.activeCueType) &&
      Date.now() - this.activeStartedAtMs < 6500;

    // Cancel stale queued/active utterances ONLY when speechSynthesis is actually busy.
    // Calling `synth.cancel()` unconditionally when idle triggers an Android Chrome race where
    // the async `TextToSpeech.stop()` IPC swallows the immediately following `synth.speak()`.
    let didCancel = false;
    if (
      !preserveActive &&
      isBusy &&
      (options.cancelPending ||
        incomingRank >= PRIORITY_RANK.high ||
        incomingRank >= activeRank)
    ) {
      this.cancelSpeech();
      didCancel = true;
    }

    // Work around Chromium/Safari stuck paused speechSynthesis state
    if (this.synth.paused && typeof this.synth.resume === 'function') {
      try {
        this.synth.resume();
      } catch {
        // Ignore resume errors
      }
    }

    // A TTS hiccup must not cost the player their chosen voice and speed for the rest of the session.
    if (
      this.voiceFallbackStage !== 0 &&
      !retriedWithDefaultVoice &&
      Date.now() - this.voiceFallbackAtMs >= VOICE_FALLBACK_RETRY_MS
    ) {
      this.voiceFallbackStage = 0;
      this.avoidExplicitVoice = false;
    }

    if (!this.selectedVoice && this.voiceFallbackStage === 0) {
      this.refreshVoice();
    }

    const utterance = this.utteranceFactory(trimmed);
    const activeVoice =
      this.voiceFallbackStage === 0
        ? this.selectedVoice
        : this.voiceFallbackStage === 2
          ? this.alternateVoice
          : null;
    // Stage 1 leaves `lang` empty so Android uses its own system default TTS locale (e.g. en-IN/en-GB)
    // instead of forcing `en-US` when the en-US voice pack is broken/missing.
    utterance.lang =
      this.voiceFallbackStage === 1
        ? ''
        : (activeVoice?.lang || 'en-US');
    utterance.rate = this.voiceFallbackStage === 1 ? 1.0 : this.settings.speechRate;
    utterance.pitch = 1.0;
    utterance.volume = this.settings.volume;
    if (activeVoice) {
      utterance.voice = activeVoice;
    }

    // Keep strong reference until finished to prevent mobile WebKit/Chromium GC mid-utterance
    const cueType = options.cueType ?? null;
    this.activeUtterances.set(utterance, { priority, cueType });
    if (!preserveActive) {
      this.activePriority = priority;
      this.activeCueType = cueType;
      this.activeStartedAtMs = Date.now();
    }

    utterance.onstart = () => {
      if (this.disposed || !this.activeUtterances.has(utterance)) return;
      this.lastSpeechError = null;
      this.lastSpeechErrorAtMs = 0;
      this.lastSpeechStartedAtMs = Date.now();
      this.speechUnlocked = true;
      this.activePriority = priority;
      this.activeCueType = cueType;
      this.activeStartedAtMs = Date.now();
    };

    const cleanup = () => {
      if (!this.activeUtterances.has(utterance)) return;
      this.activeUtterances.delete(utterance);
      const next = this.activeUtterances.values().next().value;
      if (next) {
        this.activePriority = next.priority;
        this.activeCueType = next.cueType;
        this.activeStartedAtMs = Date.now();
      } else {
        this.activePriority = null;
        this.activeCueType = null;
        this.activeStartedAtMs = 0;
      }
    };
    utterance.onend = () => {
      if (this.disposed || !this.activeUtterances.has(utterance)) return;
      cleanup();
    };
    utterance.onerror = (ev: unknown) => {
      // Ignore stale error events from utterances already canceled or after dispose()
      if (this.disposed || !this.activeUtterances.has(utterance)) return;
      cleanup();
      const errCode =
        typeof ev === 'object' && ev !== null && 'error' in ev && typeof (ev as { error?: unknown }).error === 'string'
          ? (ev as { error: string }).error
          : null;
      if (errCode === 'canceled' || errCode === 'interrupted') {
        return;
      }
      this.lastSpeechError = errCode ?? 'unknown';
      this.lastSpeechErrorAtMs = Date.now();
      // Multi-stage fallback ladder on Android/desktop TTS errors:
      // Stage 0 (selectedVoice) -> Stage 1 (OS untouched default: voice=null, lang='')
      // -> Stage 2 (alternate English locale/voice if available).
      const nextStage =
        this.voiceFallbackStage === 0
          ? 1
          : this.voiceFallbackStage === 1 && this.alternateVoice
            ? 2
            : null;
      const willRetryWithFallback = nextStage !== null && !retriedWithDefaultVoice;
      const diag = this.getSpeechDiagnostics();
      this.onSpeechError?.({
        error: this.lastSpeechError,
        cueType,
        voiceName: activeVoice?.name ?? null,
        voiceLocal: activeVoice?.localService ?? null,
        voiceCount: diag.voiceCount,
        retriedWithDefault: willRetryWithFallback,
        speaking: diag.speaking,
        pending: diag.pending,
        paused: diag.paused,
      });
      if (willRetryWithFallback && nextStage !== null) {
        this.voiceFallbackStage = nextStage;
        this.voiceFallbackAtMs = Date.now();
        this.avoidExplicitVoice = nextStage === 1;
        this.speakInternal(trimmed, { ...options, cancelPending: false }, true);
      }
    };

    const dispatchSpeak = (): boolean => {
      if (this.disposed || !this.synth || !this.activeUtterances.has(utterance)) {
        cleanup();
        return false;
      }
      try {
        if (this.synth.paused && typeof this.synth.resume === 'function') {
          this.synth.resume();
        }
        this.synth.speak(utterance);
        this.speechUnlocked = true;
        return true;
      } catch {
        cleanup();
        return false;
      }
    };

    // If a post-cancel timer is already active and this utterance preserved the pending one,
    // queue it behind the timer in FIFO order so it neither violates postCancelDelayMs nor plays out of order.
    if (this.pendingSpeakTimer !== null) {
      this.deferredSpeakQueue.push(() => {
        dispatchSpeak();
      });
      return true;
    }

    if (didCancel && this.postCancelDelayMs > 0) {
      this.deferredSpeakQueue.push(() => {
        dispatchSpeak();
      });
      this.pendingSpeakTimer = setTimeout(() => {
        this.pendingSpeakTimer = null;
        const queued = this.deferredSpeakQueue.splice(0);
        for (const run of queued) {
          if (this.disposed) break;
          run();
        }
      }, this.postCancelDelayMs);
      return true;
    }

    return dispatchSpeak();
  }

  /**
   * Cancel active/queued speech only if it belongs to one of the specified cue types
   * (e.g. silence stale repeats or mismatch warnings without interrupting initial move callouts).
   */
  public cancelSpeechForTypes(types: readonly AudioCueType[]): boolean {
    const activeMatches = this.activeCueType !== null && types.includes(this.activeCueType);
    let queuedMatches = false;
    if (!activeMatches) {
      for (const entry of this.activeUtterances.values()) {
        if (entry.cueType !== null && types.includes(entry.cueType)) {
          queuedMatches = true;
          break;
        }
      }
    }
    if (!activeMatches && !queuedMatches) {
      return false;
    }
    this.cancelSpeech();
    return true;
  }

  /**
   * Immediately cancel all active/queued TTS utterances and silence active chimes.
   */
  public stopAll(): void {
    this.cancelSpeech();
    this.soundEffects.stopAll();
  }

  /**
   * Clean up event listeners and audio resources.
   */
  public dispose(): void {
    this.disposed = true;
    this.stopAll();
    if (
      this.synth &&
      this.voicesChangedHandler &&
      typeof this.synth.removeEventListener === 'function'
    ) {
      this.synth.removeEventListener('voiceschanged', this.voicesChangedHandler);
    }
    this.logListeners.clear();
    this.soundEffects.dispose();
  }

  /* ==========================================================================
   * Caption / Event Ring Buffer (HUD Subtitles even when muted)
   * ======================================================================== */

  public getLog(): AudioEventLogEntry[] {
    return this.log.slice();
  }

  public getLatestCaption(): AudioEventLogEntry | null {
    return this.log.length > 0 ? this.log[this.log.length - 1] : null;
  }

  public clearLog(): void {
    this.log = [];
    this.notifyLogListeners(null);
  }

  /**
   * Subscribe to ring buffer updates for HUD live subtitles/event feed.
   * Returns an unsubscribe function.
   */
  public onLogUpdate(listener: AudioLogListener): () => void {
    this.logListeners.add(listener);
    return () => {
      this.logListeners.delete(listener);
    };
  }

  /* ==========================================================================
   * Internal Helpers
   * ======================================================================== */

  private cancelSpeech(): void {
    if (this.pendingSpeakTimer !== null) {
      clearTimeout(this.pendingSpeakTimer);
      this.pendingSpeakTimer = null;
    }
    this.deferredSpeakQueue = [];
    this.primerUtterance = null;
    this.activeUtterances.clear();
    this.activePriority = null;
    this.activeCueType = null;
    this.activeStartedAtMs = 0;
    if (!this.synth) return;
    try {
      this.synth.cancel();
    } catch {
      // Ignore cancel errors in restricted WebViews
    }
  }

  private syncSoundEffectsState(): void {
    this.soundEffects.setVolume(this.settings.volume);
    this.soundEffects.setMuted(this.settings.muted || !this.settings.chimesEnabled);
  }

  private recordLog(entry: AudioEventLogEntry): void {
    this.log.push(entry);
    if (this.log.length > this.maxLogEntries) {
      this.log.splice(0, this.log.length - this.maxLogEntries);
    }
    this.notifyLogListeners(entry);
  }

  private notifyLogListeners(latest: AudioEventLogEntry | null): void {
    if (this.logListeners.size === 0) return;
    const snapshot = this.log.slice();
    for (const listener of this.logListeners) {
      listener(snapshot, latest);
    }
  }
}
