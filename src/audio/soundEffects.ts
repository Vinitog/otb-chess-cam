/**
 * Zero-dependency Web Audio API sound effects synthesizer for hands-free OTB chess feedback.
 *
 * Designed for offline PWA operation and strict iOS/Android Safari compatibility:
 * - Synthesizes crisp, warm acoustic-inspired tones (marimba/woodblock chimes, soft ticks,
 *   gentle double-pulse alerts, and game lifecycle cadences) without external audio assets.
 * - Requires calling `unlockAudio()` inside a user gesture handler on iOS Safari to create
 *   and resume the AudioContext and play a silent 1-sample buffer.
 */

export type GameEventSoundKind = 'start' | 'check' | 'victory' | 'loss' | 'draw';

export interface SoundEffectsOptions {
  /** Master output volume in [0, 1]. Default: 0.85. */
  volume?: number;
  /** Whether chimes start muted. Default: false. */
  muted?: boolean;
  /** Optional factory for creating an AudioContext (useful for testing or shared context). */
  audioContextFactory?: () => AudioContext | null;
}

interface ToneSpec {
  /** Starting frequency in Hz. */
  freq: number;
  /** Optional ending frequency for pitch glide in Hz. */
  endFreq?: number;
  /** Offset in seconds from AudioContext.currentTime. */
  startOffset: number;
  /** Total duration in seconds. */
  duration: number;
  /** Oscillator waveform. */
  type?: OscillatorType;
  /** Peak gain relative to master volume (0..1). */
  peakGain: number;
  /** Attack time in seconds. Default: 0.006. */
  attack?: number;
}

interface WindowWithWebkitAudio {
  AudioContext?: typeof AudioContext;
  webkitAudioContext?: typeof AudioContext;
}

function clamp(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function createDefaultAudioContext(): AudioContext | null {
  const scope = globalThis as unknown as WindowWithWebkitAudio;
  const Ctor = scope.AudioContext ?? scope.webkitAudioContext;
  if (!Ctor) return null;
  try {
    return new Ctor();
  } catch {
    return null;
  }
}

export class SoundEffects {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private activeNodes = new Set<AudioScheduledSourceNode>();
  private volume: number;
  private muted: boolean;
  private unlocked = false;
  private readonly audioContextFactory: () => AudioContext | null;

  constructor(options: SoundEffectsOptions = {}) {
    this.volume = clamp(options.volume ?? 0.85, 0, 1);
    this.muted = options.muted ?? false;
    this.audioContextFactory = options.audioContextFactory ?? createDefaultAudioContext;
  }

  /**
   * Unlock and prime the Web Audio API context.
   * Must be invoked directly inside a user gesture (click / touchend) on iOS Safari.
   */
  public unlockAudio(): Promise<boolean> {
    const ctx = this.ensureContext();
    if (!ctx) {
      return Promise.resolve(false);
    }

    // Play a 1-sample silent buffer synchronously inside the user gesture stack (iOS WebKit requirement)
    try {
      const buffer = ctx.createBuffer(1, 1, 22050);
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
      source.start(0);
    } catch {
      // Ignore if environment mock does not implement createBufferSource fully
    }

    if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      return ctx
        .resume()
        .then(() => {
          this.unlocked = ctx.state === 'running';
          return this.unlocked;
        })
        .catch(() => false);
    }

    this.unlocked = ctx.state !== 'closed';
    return Promise.resolve(this.unlocked);
  }

  public isUnlocked(): boolean {
    return this.unlocked && this.ctx !== null && this.ctx.state !== 'closed';
  }

  public getVolume(): number {
    return this.volume;
  }

  public setVolume(volume: number): void {
    this.volume = clamp(volume, 0, 1);
    this.syncMasterGain();
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    this.syncMasterGain();
    if (muted) {
      this.stopAll();
    }
  }

  /**
   * Immediately silence and release any currently scheduled/playing tones.
   */
  public stopAll(): void {
    for (const node of this.activeNodes) {
      try {
        node.stop();
      } catch {
        // Node may have already stopped
      }
      try {
        node.disconnect();
      } catch {
        // Ignore disconnect errors
      }
    }
    this.activeNodes.clear();
  }

  /**
   * Release Web Audio resources cleanly.
   */
  public dispose(): void {
    this.stopAll();
    if (this.ctx && this.ctx.state !== 'closed' && typeof this.ctx.close === 'function') {
      void this.ctx.close().catch(() => {});
    }
    this.ctx = null;
    this.masterGain = null;
    this.unlocked = false;
  }

  /**
   * Warm two-tone wooden/marimba chime indicating the opponent's move
   * has been physically verified on the board and it is now the player's turn.
   */
  public playConfirmPlaced(): boolean {
    if (!this.canPlay()) return false;
    // Ascending G5 -> C6 marimba pair (fundamental + warm 2nd harmonic)
    this.scheduleMarimbaNote(783.99, 0.0, 0.16, 0.48);
    this.scheduleMarimbaNote(1046.5, 0.095, 0.22, 0.55);
    return true;
  }

  /**
   * Crisp, warm ascending two-note lock chime indicating the physical chessboard
   * has been automatically detected and locked in.
   */
  public playBoardLocked(): boolean {
    if (!this.canPlay()) return false;
    // Ascending E5 -> B5 resonant marimba fifth for satisfying lock-on feedback
    this.scheduleMarimbaNote(659.25, 0.0, 0.13, 0.42);
    this.scheduleMarimbaNote(987.77, 0.085, 0.24, 0.5);
    return true;
  }

  /**
   * Low, gentle double-pulse alert indicating a board mismatch
   * (wrong square or incomplete castling).
   */
  public playMismatchWarning(): boolean {
    if (!this.canPlay()) return false;
    this.scheduleTone({
      freq: 262,
      endFreq: 235,
      startOffset: 0.0,
      duration: 0.13,
      type: 'triangle',
      peakGain: 0.42,
      attack: 0.01,
    });
    this.scheduleTone({
      freq: 235,
      endFreq: 196,
      startOffset: 0.17,
      duration: 0.16,
      type: 'triangle',
      peakGain: 0.45,
      attack: 0.01,
    });
    return true;
  }

  /**
   * Soft single woody tick indicating the player's move was detected
   * and entered the 1.5s physical undo grace window.
   */
  public playPendingSend(): boolean {
    if (!this.canPlay()) return false;
    this.scheduleTone({
      freq: 660,
      endFreq: 520,
      startOffset: 0.0,
      duration: 0.055,
      type: 'sine',
      peakGain: 0.32,
      attack: 0.003,
    });
    this.scheduleTone({
      freq: 1320,
      endFreq: 980,
      startOffset: 0.0,
      duration: 0.03,
      type: 'triangle',
      peakGain: 0.14,
      attack: 0.002,
    });
    return true;
  }

  /**
   * Soft descending tone confirming a pending move was physically undone / canceled.
   */
  public playSendCanceled(): boolean {
    if (!this.canPlay()) return false;
    this.scheduleTone({
      freq: 523.25,
      endFreq: 440,
      startOffset: 0.0,
      duration: 0.09,
      type: 'sine',
      peakGain: 0.34,
      attack: 0.006,
    });
    this.scheduleTone({
      freq: 415.3,
      endFreq: 329.63,
      startOffset: 0.085,
      duration: 0.14,
      type: 'sine',
      peakGain: 0.3,
      attack: 0.006,
    });
    return true;
  }

  /**
   * Crisp confirmation snap indicating the player's UCI move was submitted online.
   */
  public playMoveSent(): boolean {
    if (!this.canPlay()) return false;
    // Crisp high transient + clean confirmation ping
    this.scheduleTone({
      freq: 880,
      endFreq: 1174.66,
      startOffset: 0.0,
      duration: 0.055,
      type: 'triangle',
      peakGain: 0.36,
      attack: 0.002,
    });
    this.scheduleTone({
      freq: 1174.66,
      startOffset: 0.045,
      duration: 0.11,
      type: 'sine',
      peakGain: 0.34,
      attack: 0.003,
    });
    return true;
  }

  /**
   * Subtle attention ping played right before speaking an incoming opponent move.
   */
  public playOpponentMoveArrival(): boolean {
    if (!this.canPlay()) return false;
    this.scheduleTone({
      freq: 698.46, // F5
      startOffset: 0.0,
      duration: 0.14,
      type: 'sine',
      peakGain: 0.28,
      attack: 0.005,
    });
    this.scheduleTone({
      freq: 1396.91, // F6 soft shimmer
      startOffset: 0.0,
      duration: 0.08,
      type: 'sine',
      peakGain: 0.09,
      attack: 0.004,
    });
    return true;
  }

  /**
   * Distinct musical chimes for game lifecycle and tactical milestones.
   */
  public playGameEvent(kind: GameEventSoundKind): boolean {
    if (!this.canPlay()) return false;

    switch (kind) {
      case 'start': {
        // Welcoming C5 -> E5 -> G5 triad
        this.scheduleMarimbaNote(523.25, 0.0, 0.14, 0.38);
        this.scheduleMarimbaNote(659.25, 0.09, 0.14, 0.42);
        this.scheduleMarimbaNote(783.99, 0.18, 0.22, 0.48);
        return true;
      }
      case 'check': {
        // Crisp two-note warning accent A5 -> E6
        this.scheduleTone({
          freq: 880,
          startOffset: 0.0,
          duration: 0.08,
          type: 'triangle',
          peakGain: 0.4,
          attack: 0.003,
        });
        this.scheduleTone({
          freq: 1318.51,
          startOffset: 0.075,
          duration: 0.14,
          type: 'triangle',
          peakGain: 0.44,
          attack: 0.003,
        });
        return true;
      }
      case 'victory': {
        // Bright ascending major arpeggio C5 -> E5 -> G5 -> C6
        this.scheduleMarimbaNote(523.25, 0.0, 0.15, 0.42);
        this.scheduleMarimbaNote(659.25, 0.09, 0.15, 0.44);
        this.scheduleMarimbaNote(783.99, 0.18, 0.16, 0.48);
        this.scheduleMarimbaNote(1046.5, 0.28, 0.34, 0.54);
        return true;
      }
      case 'loss': {
        // Gentle descending minor cadence A4 -> F4 -> D4
        this.scheduleTone({
          freq: 440,
          startOffset: 0.0,
          duration: 0.16,
          type: 'sine',
          peakGain: 0.38,
          attack: 0.01,
        });
        this.scheduleTone({
          freq: 349.23,
          startOffset: 0.14,
          duration: 0.16,
          type: 'sine',
          peakGain: 0.36,
          attack: 0.01,
        });
        this.scheduleTone({
          freq: 293.66,
          startOffset: 0.28,
          duration: 0.3,
          type: 'sine',
          peakGain: 0.34,
          attack: 0.01,
        });
        return true;
      }
      case 'draw': {
        // Balanced neutral resolution F5 -> G5 -> F5
        this.scheduleMarimbaNote(698.46, 0.0, 0.14, 0.36);
        this.scheduleMarimbaNote(783.99, 0.12, 0.14, 0.36);
        this.scheduleMarimbaNote(698.46, 0.24, 0.24, 0.34);
        return true;
      }
    }
  }

  /* ==========================================================================
   * Internal Web Audio Helpers
   * ======================================================================== */

  private ensureContext(): AudioContext | null {
    if (this.ctx && this.ctx.state !== 'closed') {
      return this.ctx;
    }
    const created = this.audioContextFactory();
    if (!created) return null;

    this.ctx = created;
    this.masterGain = created.createGain();
    this.masterGain.gain.value = this.muted ? 0 : this.volume;
    this.masterGain.connect(created.destination);
    return this.ctx;
  }

  private canPlay(): boolean {
    if (this.muted || this.volume <= 0) return false;
    const ctx = this.ensureContext();
    if (!ctx || ctx.state === 'closed') return false;
    if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      void ctx.resume().catch(() => {});
    }
    return true;
  }

  private syncMasterGain(): void {
    if (!this.masterGain || !this.ctx) return;
    const target = this.muted ? 0 : this.volume;
    try {
      this.masterGain.gain.setValueAtTime(target, this.ctx.currentTime);
    } catch {
      this.masterGain.gain.value = target;
    }
  }

  private scheduleMarimbaNote(
    freq: number,
    startOffset: number,
    duration: number,
    peakGain: number
  ): void {
    // Fundamental sine tone
    this.scheduleTone({
      freq,
      startOffset,
      duration,
      type: 'sine',
      peakGain,
      attack: 0.004,
    });
    // Warm wooden overtone (roughly 3.9x / 2x blend; 2x gives clean resonant marimba character)
    this.scheduleTone({
      freq: freq * 2,
      startOffset,
      duration: Math.max(0.035, duration * 0.42),
      type: 'triangle',
      peakGain: peakGain * 0.22,
      attack: 0.002,
    });
  }

  private scheduleTone(spec: ToneSpec): void {
    if (!this.ctx || !this.masterGain) return;

    const now = this.ctx.currentTime;
    const startTime = now + Math.max(0, spec.startOffset);
    const attack = Math.min(spec.attack ?? 0.006, spec.duration * 0.4);
    const endTime = startTime + Math.max(0.015, spec.duration);

    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();

    osc.type = spec.type ?? 'sine';
    osc.frequency.setValueAtTime(spec.freq, startTime);
    if (spec.endFreq !== undefined && spec.endFreq !== spec.freq) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, spec.endFreq), endTime);
    }

    const peak = Math.max(0.001, spec.peakGain);
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peak, startTime + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, endTime);

    osc.connect(gain);
    gain.connect(this.masterGain);

    this.activeNodes.add(osc);
    osc.onended = () => {
      this.activeNodes.delete(osc);
      try {
        osc.disconnect();
        gain.disconnect();
      } catch {
        // Ignore cleanup errors
      }
    };

    osc.start(startTime);
    osc.stop(endTime + 0.01);
  }
}
