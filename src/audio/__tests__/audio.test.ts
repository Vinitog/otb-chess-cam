import { describe, expect, it, vi } from 'vitest';
import { resolveUciMove, STARTING_FEN } from '../../core/legalMoveTracker.ts';
import { GameSyncStateMachine } from '../../core/gameSyncStateMachine.ts';
import type { AudioCue, MismatchDiagnostics, MoveDetail } from '../../types/index.ts';
import {
  AudioFeedbackManager,
  SoundEffects,
  expandPieceCodesInText,
  expandSquaresInText,
  formatCueAnnouncement,
  formatMismatchDiagnostics,
  formatMoveAnnouncement,
  formatSquareSpoken,
  inferGameEventSoundKind,
  selectBestEnglishVoice,
  type AudioEventLogEntry,
  type GameEventSoundKind,
  type SpeechSynthesisLike,
  type SpeechSynthesisUtteranceLike,
  type SpeechSynthesisVoiceLike,
} from '../index.ts';

function mustResolveMove(fen: string, uci: string): MoveDetail {
  const detail = resolveUciMove(fen, uci);
  if (!detail) {
    throw new Error(`Expected legal move "${uci}" in FEN "${fen}"`);
  }
  return detail;
}

/* ============================================================================
 * Mock Web Audio & Web Speech Harness
 * ========================================================================== */

interface MockOscillatorRecord {
  type: OscillatorType;
  freqCalls: Array<{ method: string; value: number; time: number }>;
  startedAt: number | null;
  stoppedAt: number | null;
  stopped: boolean;
  disconnected: boolean;
  onended: (() => void) | null;
}

function createMockAudioContext(initialState: AudioContextState = 'suspended') {
  const oscillators: MockOscillatorRecord[] = [];
  let bufferSourcesStarted = 0;
  let resumeCalls = 0;
  let closeCalls = 0;
  let state: AudioContextState = initialState;

  const ctx = {
    get state() {
      return state;
    },
    currentTime: 10.0,
    destination: {} as AudioDestinationNode,
    resume: vi.fn(async () => {
      resumeCalls += 1;
      state = 'running';
    }),
    close: vi.fn(async () => {
      closeCalls += 1;
      state = 'closed';
    }),
    createBuffer: vi.fn(() => ({}) as AudioBuffer),
    createBufferSource: vi.fn(() => ({
      buffer: null as AudioBuffer | null,
      connect: vi.fn(),
      start: vi.fn(() => {
        bufferSourcesStarted += 1;
      }),
    })),
    createGain: vi.fn(() => ({
      gain: {
        value: 1,
        setValueAtTime: vi.fn(),
        linearRampToValueAtTime: vi.fn(),
        exponentialRampToValueAtTime: vi.fn(),
      },
      connect: vi.fn(),
      disconnect: vi.fn(),
    })),
    createOscillator: vi.fn(() => {
      const rec: MockOscillatorRecord = {
        type: 'sine',
        freqCalls: [],
        startedAt: null,
        stoppedAt: null,
        stopped: false,
        disconnected: false,
        onended: null,
      };
      oscillators.push(rec);
      return {
        get type() {
          return rec.type;
        },
        set type(v: OscillatorType) {
          rec.type = v;
        },
        frequency: {
          setValueAtTime: vi.fn((value: number, time: number) => {
            rec.freqCalls.push({ method: 'setValueAtTime', value, time });
          }),
          exponentialRampToValueAtTime: vi.fn((value: number, time: number) => {
            rec.freqCalls.push({ method: 'exponentialRampToValueAtTime', value, time });
          }),
        },
        connect: vi.fn(),
        disconnect: vi.fn(() => {
          rec.disconnected = true;
        }),
        start: vi.fn((when = 0) => {
          rec.startedAt = when;
        }),
        stop: vi.fn((when?: number) => {
          rec.stopped = true;
          if (when !== undefined) rec.stoppedAt = when;
        }),
        get onended() {
          return rec.onended;
        },
        set onended(fn: (() => void) | null) {
          rec.onended = fn;
        },
      };
    }),
  };

  return {
    ctx: ctx as unknown as AudioContext,
    oscillators,
    getBufferSourcesStarted: () => bufferSourcesStarted,
    getResumeCalls: () => resumeCalls,
    getCloseCalls: () => closeCalls,
  };
}

function createMockSpeechSynthesis(voices: SpeechSynthesisVoiceLike[] = []) {
  const spokenUtterances: SpeechSynthesisUtteranceLike[] = [];
  let speaking = false;
  let pending = false;
  let paused = false;
  let cancelCount = 0;
  let resumeCount = 0;
  let currentVoices = voices.slice();
  const listeners = new Map<string, Set<() => void>>();

  const synth: SpeechSynthesisLike = {
    get speaking() {
      return speaking;
    },
    get pending() {
      return pending;
    },
    get paused() {
      return paused;
    },
    speak: vi.fn((utterance: SpeechSynthesisUtteranceLike) => {
      spokenUtterances.push(utterance);
      if (utterance.text.length > 0) {
        speaking = true;
      }
    }),
    cancel: vi.fn(() => {
      cancelCount += 1;
      speaking = false;
      pending = false;
    }),
    resume: vi.fn(() => {
      resumeCount += 1;
      paused = false;
    }),
    getVoices: vi.fn(() => currentVoices.slice()),
    addEventListener: vi.fn((type: string, cb: () => void) => {
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(cb);
    }),
    removeEventListener: vi.fn((type: string, cb: () => void) => {
      listeners.get(type)?.delete(cb);
    }),
  };

  const utteranceFactory = (text: string): SpeechSynthesisUtteranceLike => ({
    text,
    lang: 'en-US',
    rate: 1,
    pitch: 1,
    volume: 1,
    voice: null,
    onstart: null,
    onend: null,
    onerror: null,
  });

  return {
    synth,
    utteranceFactory,
    spokenUtterances,
    getCancelCount: () => cancelCount,
    getResumeCount: () => resumeCount,
    setPaused: (v: boolean) => {
      paused = v;
    },
    finishCurrentSpeech: () => {
      speaking = false;
      pending = false;
      const last = spokenUtterances[spokenUtterances.length - 1];
      last?.onend?.({});
    },
    setVoicesAndEmit: (nextVoices: SpeechSynthesisVoiceLike[]) => {
      currentVoices = nextVoices.slice();
      for (const cb of listeners.get('voiceschanged') ?? []) {
        cb();
      }
    },
  };
}

/* ============================================================================
 * 1. Move Announcement Phrasing Tests (Guided vs Concise)
 * ========================================================================== */

describe('moveAnnouncer — move phrasing (guided vs concise)', () => {
  it('formats algebraic squares with space separation for crisp TTS', () => {
    expect(formatSquareSpoken('g8')).toBe('g 8');
    expect(formatSquareSpoken('E4')).toBe('e 4');
    expect(expandSquaresInText('Move rook h8 to f8')).toBe('Move rook h 8 to f 8');
  });

  it('formats normal piece and pawn moves in guided and concise modes', () => {
    const e4 = mustResolveMove(STARTING_FEN, 'e2e4');
    expect(formatMoveAnnouncement(e4, 'guided')).toBe('Pawn e 2 to e 4');
    expect(formatMoveAnnouncement(e4, 'concise')).toBe('e 4');

    const nf6 = mustResolveMove(e4.fenAfter, 'g8f6');
    expect(formatMoveAnnouncement(nf6, 'guided')).toBe('Knight g 8 to f 6');
    expect(formatMoveAnnouncement(nf6, 'concise')).toBe('Knight f 6');
  });

  it('formats captures and checks in guided and concise modes', () => {
    // Italian-style position where Bc4 captures f7 with check
    const fen = 'r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4';
    const bxf7Check = mustResolveMove(fen, 'c4f7');
    expect(bxf7Check.san).toBe('Bxf7+');
    expect(formatMoveAnnouncement(bxf7Check, 'guided')).toBe('Bishop c 4 takes f 7, check');
    expect(formatMoveAnnouncement(bxf7Check, 'concise')).toBe('Bishop takes f 7, check');

    // Pawn capture
    const pawnCapFen = 'rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2';
    const exd5 = mustResolveMove(pawnCapFen, 'e4d5');
    expect(formatMoveAnnouncement(exd5, 'guided')).toBe('Pawn e 4 takes d 5');
    expect(formatMoveAnnouncement(exd5, 'concise')).toBe('e takes d 5');
  });

  it('formats SAN disambiguation (file, rank, full-square, and capture)', () => {
    // File disambiguation: Rooks on a1 and f1, Rae1
    const fileDisambigFen = '4k3/8/8/8/8/8/8/R4R1K w - - 0 1';
    const rae1 = mustResolveMove(fileDisambigFen, 'a1e1');
    expect(rae1.san).toBe('Rae1+');
    expect(formatMoveAnnouncement(rae1, 'guided')).toBe('Rook a 1 to e 1, check');
    expect(formatMoveAnnouncement(rae1, 'concise')).toBe('Rook a to e 1, check');

    // File disambiguation with capture: Raxd1
    const fileCapFen = '4k3/8/8/8/8/8/8/R2n1R1K w - - 0 1';
    const raxd1 = mustResolveMove(fileCapFen, 'a1d1');
    expect(raxd1.san).toBe('Raxd1');
    expect(formatMoveAnnouncement(raxd1, 'guided')).toBe('Rook a 1 takes d 1');
    expect(formatMoveAnnouncement(raxd1, 'concise')).toBe('Rook a takes d 1');

    // Rank disambiguation: Rooks on e1 and e4, R1e2
    const rankDisambigFen = '7k/8/8/8/4R3/8/8/4R2K w - - 0 1';
    const r1e2 = mustResolveMove(rankDisambigFen, 'e1e2');
    expect(r1e2.san).toBe('R1e2');
    expect(formatMoveAnnouncement(r1e2, 'guided')).toBe('Rook e 1 to e 2');
    expect(formatMoveAnnouncement(r1e2, 'concise')).toBe('Rook 1 to e 2');

    // Full-square disambiguation: Queens on h4, h1, e4 can all reach e1 -> Qh4e1
    const fullDisambigFen = '2k5/8/8/8/4Q2Q/8/8/K6Q w - - 0 1';
    const qh4e1 = mustResolveMove(fullDisambigFen, 'h4e1');
    expect(qh4e1.san).toBe('Qh4e1');
    expect(formatMoveAnnouncement(qh4e1, 'guided')).toBe('Queen h 4 to e 1');
    expect(formatMoveAnnouncement(qh4e1, 'concise')).toBe('Queen h 4 to e 1');
  });

  it('formats kingside and queenside castling for White and Black', () => {
    const whiteCastleFen = 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1';
    const wOO = mustResolveMove(whiteCastleFen, 'e1g1');
    const wOOO = mustResolveMove(whiteCastleFen, 'e1c1');

    expect(formatMoveAnnouncement(wOO, 'guided')).toBe('White castles kingside');
    expect(formatMoveAnnouncement(wOO, 'concise')).toBe('Castles kingside');
    expect(formatMoveAnnouncement(wOOO, 'guided')).toBe('White castles queenside');
    expect(formatMoveAnnouncement(wOOO, 'concise')).toBe('Castles queenside');

    const blackCastleFen = 'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1';
    const bOO = mustResolveMove(blackCastleFen, 'e8g8');
    const bOOO = mustResolveMove(blackCastleFen, 'e8c8');

    expect(formatMoveAnnouncement(bOO, 'guided')).toBe('Black castles kingside');
    expect(formatMoveAnnouncement(bOO, 'concise')).toBe('Castles kingside');
    expect(formatMoveAnnouncement(bOOO, 'guided')).toBe('Black castles queenside');
    expect(formatMoveAnnouncement(bOOO, 'concise')).toBe('Castles queenside');
  });

  it('formats en passant captures in guided and concise modes', () => {
    const epFen = 'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3';
    const ep = mustResolveMove(epFen, 'e5d6');
    expect(ep.flags).toContain('e');
    expect(formatMoveAnnouncement(ep, 'guided')).toBe('e 5 takes d 6, en passant');
    expect(formatMoveAnnouncement(ep, 'concise')).toBe('e takes d 6, en passant');
  });

  it('formats pawn promotions (quiet Queen promotion and underpromotion capture with check)', () => {
    const promoFen = '8/4P2k/8/8/8/8/8/4K3 w - - 0 1';
    const e8q = mustResolveMove(promoFen, 'e7e8q');
    expect(e8q.san).toBe('e8=Q');
    expect(formatMoveAnnouncement(e8q, 'guided')).toBe('Pawn e 7 to e 8, promotes to Queen');
    expect(formatMoveAnnouncement(e8q, 'concise')).toBe('e 8, promotes to Queen');

    // Black king on f7 so exd8=N+ gives check
    const underPromoCheckFen = '3r4/4Pk2/8/8/8/8/8/4K3 w - - 0 1';
    const exd8nCheck = mustResolveMove(underPromoCheckFen, 'e7d8n');
    expect(exd8nCheck.san).toBe('exd8=N+');
    expect(formatMoveAnnouncement(exd8nCheck, 'guided')).toBe(
      'Pawn e 7 takes d 8, promotes to Knight, check'
    );
    expect(formatMoveAnnouncement(exd8nCheck, 'concise')).toBe(
      'e takes d 8, promotes to Knight, check'
    );
  });

  it('formats checkmate in guided and concise modes', () => {
    // Scholar's mate: Qxf7#
    const mateFen = 'r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4';
    const qxf7Mate = mustResolveMove(mateFen, 'h5f7');
    expect(qxf7Mate.san).toBe('Qxf7#');
    expect(formatMoveAnnouncement(qxf7Mate, 'guided')).toBe('Queen h 5 takes f 7, checkmate');
    expect(formatMoveAnnouncement(qxf7Mate, 'concise')).toBe('Queen takes f 7, checkmate');
  });
});

/* ============================================================================
 * 2. AudioCue & Mismatch Phrasing Tests
 * ========================================================================== */

describe('moveAnnouncer — AudioCue & mismatch diagnostics formatting', () => {
  it('formats PENDING_SEND_READOUT, SEND_CANCELED, and REPEAT_OPPONENT_MOVE', () => {
    const pendingCue: AudioCue = {
      type: 'PENDING_SEND_READOUT',
      text: 'Sending Knight f3',
      priority: 'high',
      timestamp: 1000,
      uci: 'g1f3',
      san: 'Nf3',
    };
    expect(formatCueAnnouncement(pendingCue, { verbosity: 'guided' })).toBe(
      'Sending Knight f 3'
    );

    const canceledCue: AudioCue = {
      type: 'SEND_CANCELED',
      text: 'Canceled Knight f3',
      priority: 'high',
      timestamp: 1500,
      uci: 'g1f3',
      san: 'Nf3',
    };
    expect(formatCueAnnouncement(canceledCue)).toBe('Canceled');

    const repeatCue: AudioCue = {
      type: 'REPEAT_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'normal',
      timestamp: 7000,
      uci: 'g8f6',
      san: 'Nf6',
    };
    expect(formatCueAnnouncement(repeatCue, { verbosity: 'guided' })).toBe(
      'Repeat: Knight g 8 to f 6'
    );
    expect(formatCueAnnouncement(repeatCue, { verbosity: 'concise' })).toBe(
      'Repeat: Knight f 6'
    );
  });

  it('formats MISMATCH_WARNING for single square, multiple squares, and partial castling', () => {
    const singleSquareDiag: MismatchDiagnostics = {
      hint: 'Board mismatch on f6 (expected Black Knight, saw Empty).',
      wrongSquares: ['f6'],
      discrepancies: [],
      isPartialCastle: false,
    };
    expect(formatMismatchDiagnostics(singleSquareDiag)).toBe('Check f 6');

    const twoSquaresDiag: MismatchDiagnostics = {
      hint: 'Board mismatch on g8; f6.',
      wrongSquares: ['g8', 'f6'],
      discrepancies: [],
      isPartialCastle: false,
    };
    expect(formatMismatchDiagnostics(twoSquaresDiag)).toBe('Check g 8 and f 6');

    const threeSquaresDiag: MismatchDiagnostics = {
      hint: 'Board mismatch on g8; f6; h8.',
      wrongSquares: ['g8', 'f6', 'h8', 'e8'],
      discrepancies: [],
      isPartialCastle: false,
    };
    expect(formatMismatchDiagnostics(threeSquaresDiag)).toBe('Check g 8, f 6, and h 8');

    const partialCastleRookCue: AudioCue = {
      type: 'MISMATCH_WARNING',
      text: 'Castling incomplete: move Black Rook from h8 to f8.',
      priority: 'urgent',
      timestamp: 2000,
      details: { wrongSquares: ['h8', 'f8'], isPartialCastle: true },
    };
    expect(formatCueAnnouncement(partialCastleRookCue)).toBe(
      'Move rook h 8 to f 8 to finish castling'
    );

    const partialCastleKingCue: AudioCue = {
      type: 'MISMATCH_WARNING',
      text: 'Castling incomplete: move White King from e1 to g1.',
      priority: 'urgent',
      timestamp: 2100,
      details: { wrongSquares: ['e1', 'g1'], isPartialCastle: true },
    };
    expect(formatCueAnnouncement(partialCastleKingCue)).toBe(
      'Move king e 1 to g 1 to finish castling'
    );

    const wrongSquaresCue: AudioCue = {
      type: 'MISMATCH_WARNING',
      text: 'Board mismatch on f6 (expected Black Knight, saw Empty).',
      priority: 'urgent',
      timestamp: 2200,
      details: { wrongSquares: ['f6'], isPartialCastle: false },
    };
    expect(formatCueAnnouncement(wrongSquaresCue)).toBe('Check f 6');
  });

  it('infers GameEventSoundKind accurately from GAME_EVENT cues', () => {
    expect(
      inferGameEventSoundKind({
        type: 'GAME_EVENT',
        text: 'Game started against Maia. You are playing White.',
        priority: 'normal',
        timestamp: 100,
        details: { gameId: 'g1', playerColor: 'w' },
      })
    ).toBe('start');

    expect(
      inferGameEventSoundKind(
        {
          type: 'GAME_EVENT',
          text: 'Checkmate. White wins.',
          priority: 'high',
          timestamp: 200,
          details: { status: 'mate', winner: 'w' },
        },
        'w'
      )
    ).toBe('victory');

    expect(
      inferGameEventSoundKind(
        {
          type: 'GAME_EVENT',
          text: 'Checkmate. White wins.',
          priority: 'high',
          timestamp: 200,
          details: { status: 'mate', winner: 'w' },
        },
        'b'
      )
    ).toBe('loss');

    expect(
      inferGameEventSoundKind({
        type: 'GAME_EVENT',
        text: 'Stalemate. Game drawn.',
        priority: 'high',
        timestamp: 300,
        details: { status: 'stalemate' },
      })
    ).toBe('draw');

    expect(
      inferGameEventSoundKind({
        type: 'GAME_EVENT',
        text: 'Check!',
        priority: 'high',
        timestamp: 400,
        details: { kind: 'check' },
      })
    ).toBe('check');
  });
});

/* ============================================================================
 * 3. SoundEffects Web Audio Synthesizer Tests
 * ========================================================================== */

describe('SoundEffects — Web Audio API synthesizer', () => {
  it('unlocks suspended AudioContext and primes a silent buffer on first user gesture', async () => {
    const mock = createMockAudioContext('suspended');
    const sfx = new SoundEffects({ audioContextFactory: () => mock.ctx });

    expect(sfx.isUnlocked()).toBe(false);
    const unlocked = await sfx.unlockAudio();

    expect(unlocked).toBe(true);
    expect(sfx.isUnlocked()).toBe(true);
    expect(mock.getResumeCalls()).toBe(1);
    expect(mock.getBufferSourcesStarted()).toBe(1);
  });

  it('synthesizes every required audio cue and game event chime', () => {
    const mock = createMockAudioContext('running');
    const sfx = new SoundEffects({ audioContextFactory: () => mock.ctx, volume: 0.8 });

    expect(sfx.playConfirmPlaced()).toBe(true);
    const afterConfirm = mock.oscillators.length;
    expect(afterConfirm).toBeGreaterThanOrEqual(2);

    expect(sfx.playMismatchWarning()).toBe(true);
    expect(mock.oscillators.length).toBeGreaterThan(afterConfirm);

    const beforePending = mock.oscillators.length;
    expect(sfx.playPendingSend()).toBe(true);
    expect(mock.oscillators.length).toBeGreaterThan(beforePending);

    const beforeCancel = mock.oscillators.length;
    expect(sfx.playSendCanceled()).toBe(true);
    expect(mock.oscillators.length).toBeGreaterThan(beforeCancel);

    const beforeSent = mock.oscillators.length;
    expect(sfx.playMoveSent()).toBe(true);
    expect(mock.oscillators.length).toBeGreaterThan(beforeSent);

    const beforeArrival = mock.oscillators.length;
    expect(sfx.playOpponentMoveArrival()).toBe(true);
    expect(mock.oscillators.length).toBeGreaterThan(beforeArrival);

    const beforeLocked = mock.oscillators.length;
    expect(sfx.playBoardLocked()).toBe(true);
    // Ascending 2-note marimba chime (2 notes × 2 oscillators each)
    expect(mock.oscillators.length - beforeLocked).toBeGreaterThanOrEqual(2);
    const lockNote1Freq = mock.oscillators[beforeLocked].freqCalls[0]?.value ?? 0;
    const lockNote2Freq = mock.oscillators[beforeLocked + 2]?.freqCalls[0]?.value ?? 0;
    expect(lockNote2Freq).toBeGreaterThan(lockNote1Freq);

    const kinds: GameEventSoundKind[] = ['start', 'check', 'victory', 'loss', 'draw'];
    for (const kind of kinds) {
      const before = mock.oscillators.length;
      expect(sfx.playGameEvent(kind)).toBe(true);
      expect(mock.oscillators.length).toBeGreaterThan(before);
    }

    sfx.stopAll();
    expect(mock.oscillators.every((o) => o.stopped && o.disconnected)).toBe(true);

    sfx.dispose();
    expect(mock.getCloseCalls()).toBe(1);
  });

  it('respects mute/volume and degrades gracefully without AudioContext', async () => {
    const mock = createMockAudioContext('running');
    const sfx = new SoundEffects({ audioContextFactory: () => mock.ctx });
    sfx.setMuted(true);
    expect(sfx.playConfirmPlaced()).toBe(false);
    expect(sfx.playBoardLocked()).toBe(false);
    expect(mock.oscillators.length).toBe(0);

    sfx.setMuted(false);
    sfx.setVolume(0);
    expect(sfx.playMoveSent()).toBe(false);
    expect(sfx.playBoardLocked()).toBe(false);
    expect(mock.oscillators.length).toBe(0);

    // No Web Audio environment (SSR / Node)
    const noAudio = new SoundEffects({ audioContextFactory: () => null });
    expect(await noAudio.unlockAudio()).toBe(false);
    expect(noAudio.playConfirmPlaced()).toBe(false);
    expect(noAudio.playBoardLocked()).toBe(false);
  });

  it('wires playBoardLockedChime() through AudioFeedbackManager respecting mute and chimesEnabled', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();
    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    expect(manager.playBoardLockedChime()).toBe(true);
    const afterFirst = audioMock.oscillators.length;
    expect(afterFirst).toBeGreaterThanOrEqual(2);

    manager.setChimesEnabled(false);
    expect(manager.playBoardLockedChime()).toBe(false);
    expect(audioMock.oscillators.length).toBe(afterFirst);

    manager.setChimesEnabled(true);
    manager.setMuted(true);
    expect(manager.playBoardLockedChime()).toBe(false);
    expect(audioMock.oscillators.length).toBe(afterFirst);

    manager.dispose();
  });
});

/* ============================================================================
 * 4. AudioFeedbackManager — Hygiene, Voice Selection, Mute, Settings, Captions
 * ========================================================================== */

describe('AudioFeedbackManager — TTS hygiene, voice ranking, settings & captions', () => {
  it('prefers local high-quality English voices over remote, novelty, or non-English voices', () => {
    const voices: SpeechSynthesisVoiceLike[] = [
      { name: 'French Local', lang: 'fr-FR', localService: true },
      { name: 'Cloud English', lang: 'en-US', localService: false },
      { name: 'Zarvox', lang: 'en-US', localService: true },
      { name: 'Samantha (Enhanced)', lang: 'en-US', localService: true, default: false },
      { name: 'Basic English', lang: 'en-GB', localService: true },
    ];

    const best = selectBestEnglishVoice(voices);
    expect(best?.name).toBe('Samantha (Enhanced)');
  });

  it('unlock() primes both AudioContext and a silent SpeechSynthesisUtterance', async () => {
    const audioMock = createMockAudioContext('suspended');
    const speechMock = createMockSpeechSynthesis([
      { name: 'Samantha', lang: 'en-US', localService: true, default: true },
    ]);

    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    const result = await manager.unlock();
    expect(result).toEqual({ audioUnlocked: true, speechUnlocked: true });
    expect(audioMock.getResumeCalls()).toBe(1);
    expect(speechMock.spokenUtterances.length).toBe(1);
    expect(speechMock.spokenUtterances[0].text).toBe('');
    expect(speechMock.spokenUtterances[0].volume).toBe(0);
    expect(manager.getSelectedVoice()?.name).toBe('Samantha');
  });

  it('cancels stale queued utterances on priority state changes and avoids pileups', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis([
      { name: 'Daniel', lang: 'en-GB', localService: true },
    ]);

    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    // 1. Incoming opponent move arrives (high priority) on idle synth -> speaks without spurious cancel()
    manager.handleCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'high',
      timestamp: 1000,
      uci: 'g8f6',
      san: 'Nf6',
    });
    expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual(['Knight f 6']);
    expect(speechMock.getCancelCount()).toBe(0);

    // 2. While high-priority announcement is still speaking, a normal-priority repeat should NOT interrupt/pile up
    manager.handleCue({
      type: 'REPEAT_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'normal',
      timestamp: 1100,
      uci: 'g8f6',
      san: 'Nf6',
    });
    expect(speechMock.spokenUtterances.length).toBe(1);

    // 3. Urgent mismatch warning arrives -> MUST cancel stale speech and speak immediately
    manager.handleCue({
      type: 'MISMATCH_WARNING',
      text: 'Board mismatch on f6.',
      priority: 'urgent',
      timestamp: 2500,
      details: { wrongSquares: ['f6'], isPartialCastle: false },
    });
    expect(speechMock.getCancelCount()).toBe(1);
    expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual([
      'Knight f 6',
      'Check f 6',
    ]);

    // 4. Opponent move confirmed placed -> cancels stale mismatch speech and plays chime only (no TTS)
    const oscBeforeConfirm = audioMock.oscillators.length;
    manager.handleCue({
      type: 'CONFIRM_OPPONENT_PLACED',
      text: 'Confirmed Knight f6',
      priority: 'normal',
      timestamp: 3000,
      uci: 'g8f6',
      san: 'Nf6',
    });
    expect(speechMock.getCancelCount()).toBe(2);
    expect(speechMock.spokenUtterances.length).toBe(2); // no new speech
    expect(audioMock.oscillators.length).toBeGreaterThan(oscBeforeConfirm);

    // 5. Pending send readout -> then SEND_CANCELED cancels pending readout
    speechMock.setPaused(true); // verify stuck-paused Safari/Chrome workaround
    manager.handleCue({
      type: 'PENDING_SEND_READOUT',
      text: 'Sending Knight f3',
      priority: 'high',
      timestamp: 4000,
      uci: 'g1f3',
      san: 'Nf3',
    });
    expect(speechMock.getResumeCount()).toBe(1);
    expect(speechMock.spokenUtterances[2].text).toBe('Sending Knight f 3');

    manager.handleCue({
      type: 'SEND_CANCELED',
      text: 'Canceled Knight f3',
      priority: 'high',
      timestamp: 4500,
      uci: 'g1f3',
      san: 'Nf3',
    });
    expect(speechMock.spokenUtterances[3].text).toBe('Canceled');
    expect(speechMock.getCancelCount()).toBe(3);
  });

  it('enforces mute, chimesEnabled, speechEnabled, verbosity, speechRate, and volume clamping', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();

    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
      settings: {
        speechRate: 2.5, // should clamp to 1.4
        volume: -0.5, // should clamp to 0
      },
    });

    expect(manager.getSettings().speechRate).toBe(1.4);
    expect(manager.getSettings().volume).toBe(0);

    manager.updateSettings({ speechRate: 0.4, volume: 0.75, verbosity: 'concise' });
    expect(manager.getSettings().speechRate).toBe(0.8);
    expect(manager.getSettings().volume).toBe(0.75);
    expect(manager.getSettings().verbosity).toBe('concise');

    // Chimes off, speech on -> concise utterance spoken with clamped rate & volume, no oscillators
    manager.setChimesEnabled(false);
    manager.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'high',
      timestamp: 1000,
      uci: 'g8f6',
      san: 'Nf6',
    });
    expect(audioMock.oscillators.length).toBe(0);
    expect(speechMock.spokenUtterances.length).toBe(1);
    expect(speechMock.spokenUtterances[0].text).toBe('Knight f 6');
    expect(speechMock.spokenUtterances[0].rate).toBe(0.8);
    expect(speechMock.spokenUtterances[0].volume).toBe(0.75);

    // Switching runtime verbosity to 'guided' announces full origin -> destination
    manager.updateSettings({ verbosity: 'guided' });
    manager.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'high',
      timestamp: 1500,
      uci: 'g8f6',
      san: 'Nf6',
    });
    expect(speechMock.spokenUtterances.length).toBe(2);
    expect(speechMock.spokenUtterances[1].text).toBe('Knight g 8 to f 6');

    // Chimes on, speech off -> chime played, no speech
    manager.setChimesEnabled(true);
    manager.setSpeechEnabled(false);
    manager.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Bishop from c4 takes f7, check',
      priority: 'high',
      timestamp: 2000,
      uci: 'c4f7',
      san: 'Bxf7+',
    });
    expect(audioMock.oscillators.length).toBeGreaterThan(0);
    expect(speechMock.spokenUtterances.length).toBe(2);

    // Muted -> silences both chimes & speech immediately AND still logs captions!
    const oscBeforeMute = audioMock.oscillators.length;
    manager.setSpeechEnabled(true);
    manager.setMuted(true);

    const logUpdates: AudioEventLogEntry[] = [];
    const unsubscribe = manager.onLogUpdate((_entries, latest) => {
      if (latest) logUpdates.push(latest);
    });

    manager.playCue({
      type: 'MISMATCH_WARNING',
      text: 'Board mismatch on f6.',
      priority: 'urgent',
      timestamp: 3000,
      details: { wrongSquares: ['f6'], isPartialCastle: false },
    });

    expect(audioMock.oscillators.length).toBe(oscBeforeMute);
    expect(speechMock.spokenUtterances.length).toBe(2);
    expect(logUpdates).toHaveLength(1);
    expect(logUpdates[0]).toMatchObject({
      cueType: 'MISMATCH_WARNING',
      text: 'Check f 6',
      spoken: false,
      chimePlayed: false,
      muted: true,
    });
    expect(manager.getLatestCaption()?.text).toBe('Check f 6');

    unsubscribe();
    manager.playCue({
      type: 'SEND_CANCELED',
      text: 'Canceled',
      priority: 'high',
      timestamp: 3500,
    });
    expect(logUpdates).toHaveLength(1); // listener unsubscribed
  });

  it('maintains a bounded caption ring buffer and integrates cleanly with GameSyncStateMachine', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();
    const manager = new AudioFeedbackManager({
      maxLogEntries: 3,
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    const fsm = new GameSyncStateMachine(undefined, {
      onAudioCue: (cue) => manager.playCue(cue),
    });

    fsm.startGame({
      gameId: 'live-1',
      playerColor: 'w',
      opponentName: 'Maia 1500',
      nowMs: 1000,
    });
    fsm.submitManualMove('e2e4', 2000);
    fsm.receiveOpponentMove('e7e5', 3000);
    fsm.confirmOpponentMoveManually(4000);

    // 4 cues emitted (GAME_EVENT, MOVE_SENT, ANNOUNCE_OPPONENT_MOVE, CONFIRM_OPPONENT_PLACED), capped at 3
    const entries = manager.getLog();
    expect(entries).toHaveLength(3);
    expect(entries.map((e) => e.cueType)).toEqual([
      'MOVE_SENT',
      'ANNOUNCE_OPPONENT_MOVE',
      'CONFIRM_OPPONENT_PLACED',
    ]);
    expect(entries[0].text).toBe('e 4 sent');
    expect(entries[1].text).toBe('e 5');
    expect(entries[2].text).toBe('Confirmed e 5');

    // Verify playerColor was automatically captured from gameStart for victory/loss chime detection
    expect(manager.getSettings().playerColor).toBe('w');

    manager.clearLog();
    expect(manager.getLog()).toHaveLength(0);
    expect(manager.getLatestCaption()).toBeNull();
    manager.dispose();
  });

  it('silences active REPEAT_OPPONENT_MOVE and MISMATCH_WARNING via cancelSpeechForTypes without cutting off ANNOUNCE_OPPONENT_MOVE', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();
    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    // Initial opponent move announcement must NOT be canceled by transient speech cancellation
    manager.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'high',
      timestamp: 1000,
      uci: 'g8f6',
      san: 'Nf6',
    });
    const cancelsBefore = speechMock.getCancelCount();
    expect(manager.cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE', 'MISMATCH_WARNING'])).toBe(false);
    expect(speechMock.getCancelCount()).toBe(cancelsBefore);

    // Finish initial speech, then start a repeat -> cancelSpeechForTypes cancels it immediately
    speechMock.finishCurrentSpeech();
    manager.playCue({
      type: 'REPEAT_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'normal',
      timestamp: 13000,
      uci: 'g8f6',
      san: 'Nf6',
    });
    expect(manager.cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE', 'MISMATCH_WARNING'])).toBe(true);
    expect(speechMock.getCancelCount()).toBe(cancelsBefore + 1);

    manager.dispose();
  });

  it('never truncates active PENDING_SEND_READOUT when MOVE_SENT or a fast ANNOUNCE_OPPONENT_MOVE arrives', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();
    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    // 1. Detected move readout starts ("Sending Knight f 3")
    manager.playCue({
      type: 'PENDING_SEND_READOUT',
      text: 'Sending Knight f3',
      priority: 'high',
      timestamp: 1000,
      uci: 'g1f3',
      san: 'Nf3',
    });
    const cancelsAfterPending = speechMock.getCancelCount();
    expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual(['Sending Knight f 3']);

    // 2. Undo timer expires -> MOVE_SENT plays chime WITHOUT canceling "Sending Knight f 3"
    const oscBeforeMoveSent = audioMock.oscillators.length;
    manager.playCue({
      type: 'MOVE_SENT',
      text: 'Nf3 sent',
      priority: 'normal',
      timestamp: 2500,
      uci: 'g1f3',
      san: 'Nf3',
    });
    expect(speechMock.getCancelCount()).toBe(cancelsAfterPending);
    expect(audioMock.oscillators.length).toBeGreaterThan(oscBeforeMoveSent);

    // 3. Fast engine reply arrives while "Sending Knight f 3" is still speaking ->
    //    queues behind it WITHOUT calling synth.cancel()
    manager.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Knight from b8 to c6',
      priority: 'high',
      timestamp: 2700,
      uci: 'b8c6',
      san: 'Nc6',
    });
    expect(speechMock.getCancelCount()).toBe(cancelsAfterPending);
    expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual([
      'Sending Knight f 3',
      'Knight c 6',
    ]);

    // 4. Once "Sending Knight f 3" ends (even if browser skipped onstart for queued u2),
    //    u2 (ANNOUNCE_OPPONENT_MOVE) is promoted as active so CONFIRM_OPPONENT_PLACED cancels it cleanly.
    speechMock.spokenUtterances[0].onend?.({});
    manager.playCue({
      type: 'CONFIRM_OPPONENT_PLACED',
      text: 'Confirmed Knight c6',
      priority: 'normal',
      timestamp: 3200,
      uci: 'b8c6',
      san: 'Nc6',
    });
    expect(speechMock.getCancelCount()).toBe(cancelsAfterPending + 1);

    manager.dispose();
  });

  it('announces the final checkmating opponent move in full without GAME_EVENT cutting it off', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();
    const manager = new AudioFeedbackManager({
      settings: { playerColor: 'w' },
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    // Fool's mate: opponent plays d8h4 (Qh4#) delivering checkmate in a single terminal gameState event
    const fsm = new GameSyncStateMachine();
    fsm.startGame({
      gameId: 'mate-end',
      playerColor: 'w',
      opponentName: 'Maia',
      moves: ['f2f3', 'e7e5', 'g2g4'],
      nowMs: 1000,
    });

    const actions = fsm.onPlatformEvent(
      {
        type: 'gameState',
        gameId: 'mate-end',
        moves: ['f2f3', 'e7e5', 'g2g4', 'd8h4'],
        status: 'mate',
        winner: 'b',
      },
      2000
    );

    const snap = fsm.getSnapshot();
    const audioCues = actions.filter((a) => a.type === 'AUDIO_CUE').map((a) => a.cue);
    expect(audioCues.map((c) => c.type)).toEqual(['ANNOUNCE_OPPONENT_MOVE', 'GAME_EVENT']);

    const cancelsBefore = speechMock.getCancelCount();
    for (const cue of audioCues) {
      const lastMove = snap.moveHistory[snap.moveHistory.length - 1];
      const matched = lastMove && cue.uci === lastMove.uci ? lastMove : undefined;
      manager.playCue(cue, matched);
    }

    // GAME_EVENT must queue behind ANNOUNCE_OPPONENT_MOVE instead of canceling it!
    // Neither cue cancels because synth was idle for the first and GAME_EVENT preserves active ANNOUNCE_OPPONENT_MOVE.
    expect(speechMock.getCancelCount()).toBe(cancelsBefore);
    expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual([
      'Queen h 4, checkmate',
      'Checkmate. Black wins.',
    ]);

    manager.dispose();
  });

  it('never truncates active MISMATCH_WARNING on duplicate warnings, repeats cancel, or queued game-start setup alerts', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();
    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    // 1. Game started announcement followed immediately by high-priority setup warning -> queues cleanly!
    manager.playCue({
      type: 'GAME_EVENT',
      text: 'Game started against Maia. You are playing White.',
      priority: 'normal',
      timestamp: 1000,
    });
    const cancelsAfterStart = speechMock.getCancelCount();
    manager.playCue({
      type: 'MISMATCH_WARNING',
      text: 'Check board setup. Move white pawn from c3 to c2.',
      priority: 'high',
      timestamp: 1500,
    });
    expect(speechMock.getCancelCount()).toBe(cancelsAfterStart);
    expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual([
      'Game started against Maia. You are playing White.',
      'Check board setup. Move white pawn from c 3 to c 2',
    ]);

    // Finish both utterances in FIFO order
    speechMock.spokenUtterances[0].onend?.({});
    speechMock.finishCurrentSpeech();

    // 2. Active "Wrong move..." / illegal move MISMATCH_WARNING must NOT be cut off by
    //    duplicate high-priority MISMATCH_WARNING or by cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE'])
    manager.playCue({
      type: 'MISMATCH_WARNING',
      text: 'Wrong move: move the white pawn back from c4 to c2, and play e2 to e4.',
      priority: 'high',
      timestamp: 5000,
    });
    const cancelsAfterWrong = speechMock.getCancelCount();

    expect(manager.cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE'])).toBe(false);
    manager.playCue({
      type: 'MISMATCH_WARNING',
      text: 'Wrong move: move the white pawn back from c4 to c2, and play e2 to e4.',
      priority: 'high',
      timestamp: 6000,
    });
    expect(speechMock.getCancelCount()).toBe(cancelsAfterWrong);
    expect(speechMock.spokenUtterances).toHaveLength(3);

    // 3. Even if an opponent move announcement arrives while MISMATCH_WARNING is speaking, it queues behind it
    manager.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Pawn e2 to e4',
      priority: 'high',
      timestamp: 6500,
      uci: 'e2e4',
      san: 'e4',
    });
    expect(speechMock.getCancelCount()).toBe(cancelsAfterWrong);
    expect(speechMock.spokenUtterances).toHaveLength(4);

    manager.dispose();
  });

  it('returns false from SoundEffects.unlockAudio when AudioContext remains suspended after resume() (L3)', async () => {
    const audioMock = createMockAudioContext('suspended');
    // Simulate iOS Safari refusing to resume outside a user gesture (state stays 'suspended')
    (audioMock.ctx.resume as ReturnType<typeof vi.fn>).mockImplementationOnce(async () => {
      // state stays 'suspended'
    });

    const sfx = new SoundEffects({ audioContextFactory: () => audioMock.ctx });
    const unlocked = await sfx.unlockAudio();
    expect(unlocked).toBe(false);
    expect(sfx.isUnlocked()).toBe(false);
    sfx.dispose();
  });

  it('cancels queued matching utterances in cancelSpeechForTypes even when activeCueType differs (L5)', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis();
    const manager = new AudioFeedbackManager({
      settings: { playerColor: 'w' },
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    // Queue an initial ANNOUNCE_OPPONENT_MOVE (activeCueType = 'ANNOUNCE_OPPONENT_MOVE')
    manager.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Knight from g8 to f6',
      priority: 'high',
      timestamp: 1000,
      uci: 'g8f6',
      san: 'Nf6',
    });

    // Queue a MISMATCH_WARNING behind it while ANNOUNCE_OPPONENT_MOVE is preserved active
    manager.playCue({
      type: 'MISMATCH_WARNING',
      text: 'Check f6',
      priority: 'normal',
      timestamp: 1200,
    });

    // activeCueType is still ANNOUNCE_OPPONENT_MOVE, while MISMATCH_WARNING sits in activeUtterances queue
    const cancelsBefore = speechMock.getCancelCount();
    const canceled = manager.cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE', 'MISMATCH_WARNING']);
    expect(canceled).toBe(true);
    expect(speechMock.getCancelCount()).toBe(cancelsBefore + 1);

    manager.dispose();
  });

  it('does not re-speak empty primers after unlock or when skipSpeechPrimer is set', async () => {
    const audioMock = createMockAudioContext('suspended');
    const speechMock = createMockSpeechSynthesis([
      { name: 'Samantha', lang: 'en-US', localService: true, default: true },
    ]);
    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    // Skip primer when caller is about to speak a real utterance immediately (e.g. Test Voice)
    await manager.unlock({ skipSpeechPrimer: true });
    expect(speechMock.spokenUtterances).toHaveLength(0);

    // First normal unlock queues one silent primer
    await manager.unlock();
    expect(speechMock.spokenUtterances).toHaveLength(1);
    expect(speechMock.spokenUtterances[0].text).toBe('');

    // Subsequent unlock calls do NOT queue redundant empty primers
    await manager.unlock();
    expect(speechMock.spokenUtterances).toHaveLength(1);

    manager.dispose();
  });

  it('defers synth.speak after cancel when postCancelDelayMs > 0 (Android Chrome race guard)', () => {
    vi.useFakeTimers();
    try {
      const audioMock = createMockAudioContext('running');
      const speechMock = createMockSpeechSynthesis();
      const manager = new AudioFeedbackManager({
        soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
        speechSynthesis: speechMock.synth,
        utteranceFactory: speechMock.utteranceFactory,
        postCancelDelayMs: 60,
      });

      // Idle synth -> speaks synchronously with 0 cancel calls
      manager.speak('First move', { priority: 'high', cancelPending: true });
      expect(speechMock.getCancelCount()).toBe(0);
      expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual(['First move']);

      // Preempting active utterance -> cancels immediately, defers speak by postCancelDelayMs
      manager.speak('Second move', { priority: 'urgent', cancelPending: true });
      expect(speechMock.getCancelCount()).toBe(1);
      expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual(['First move']);

      vi.advanceTimersByTime(60);
      expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual(['First move', 'Second move']);

      manager.dispose();
    } finally {
      vi.useRealTimers();
    }
  });

  it('falls back to OS default voice once when an explicit voice fails with onerror', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis([
      { name: 'Broken Voice', lang: 'en-US', localService: true, default: true },
    ]);
    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
    });

    manager.speak('Knight g 8 to f 6', { priority: 'high' });
    expect(speechMock.spokenUtterances).toHaveLength(1);
    expect(speechMock.spokenUtterances[0].voice?.name).toBe('Broken Voice');

    // Simulate Android TTS failure for the explicit voice
    speechMock.spokenUtterances[0].onerror?.({ error: 'synthesis-failed' });
    expect(manager.getLastSpeechError()).toBe('synthesis-failed');
    expect(speechMock.spokenUtterances).toHaveLength(2);
    expect(speechMock.spokenUtterances[1].voice).toBeNull();
    expect(speechMock.spokenUtterances[1].text).toBe('Knight g 8 to f 6');

    // Subsequent utterances keep using OS default voice (voice = null)
    speechMock.finishCurrentSpeech();
    manager.speak('Pawn e 2 to e 4', { priority: 'high' });
    expect(speechMock.spokenUtterances).toHaveLength(3);
    expect(speechMock.spokenUtterances[2].voice).toBeNull();

    manager.dispose();
  });

  it('preserves FIFO order and postCancelDelayMs when a preserved cue arrives during pendingSpeakTimer', () => {
    vi.useFakeTimers();
    try {
      const audioMock = createMockAudioContext('running');
      const speechMock = createMockSpeechSynthesis();
      const manager = new AudioFeedbackManager({
        soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
        speechSynthesis: speechMock.synth,
        utteranceFactory: speechMock.utteranceFactory,
        postCancelDelayMs: 60,
      });

      // Utterance A starts synchronously on idle synth
      manager.speak('Old move', { priority: 'normal', cueType: 'REPEAT_OPPONENT_MOVE' });
      expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual(['Old move']);

      // Utterance B preempts A -> deferred in 60ms timer
      manager.speak('Wrong move', {
        priority: 'high',
        cancelPending: true,
        cueType: 'MISMATCH_WARNING',
      });
      // Utterance C arrives within 60ms and preserves MISMATCH_WARNING -> must queue behind B in FIFO order
      manager.speak('Knight g 8 to f 6', {
        priority: 'high',
        cancelPending: true,
        cueType: 'ANNOUNCE_OPPONENT_MOVE',
        preserveActiveCueTypes: ['MISMATCH_WARNING'],
      });
      expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual(['Old move']);

      vi.advanceTimersByTime(60);
      expect(speechMock.spokenUtterances.map((u) => u.text)).toEqual([
        'Old move',
        'Wrong move',
        'Knight g 8 to f 6',
      ]);

      manager.dispose();
    } finally {
      vi.useRealTimers();
    }
  });

  it('ignores stale onerror after cancel or dispose and invokes onSpeechError on real errors', () => {
    const audioMock = createMockAudioContext('running');
    const speechMock = createMockSpeechSynthesis([
      { name: 'Broken Voice', lang: 'en-US', localService: true, default: true },
    ]);
    const errors: string[] = [];
    const manager = new AudioFeedbackManager({
      soundEffects: new SoundEffects({ audioContextFactory: () => audioMock.ctx }),
      speechSynthesis: speechMock.synth,
      utteranceFactory: speechMock.utteranceFactory,
      onSpeechError: (info) => errors.push(info.error),
    });

    manager.speak('First', { priority: 'high', cueType: 'ANNOUNCE_OPPONENT_MOVE' });
    const firstUtterance = speechMock.spokenUtterances[0];
    manager.stopAll();
    // Stale error arriving after stopAll() must NOT trigger telemetry or retry
    firstUtterance.onerror?.({ error: 'synthesis-failed' });
    expect(errors).toEqual([]);
    expect(speechMock.spokenUtterances).toHaveLength(1);

    // Real error on active utterance invokes onSpeechError and retries once with OS default voice
    manager.speak('Second', { priority: 'high', cueType: 'ANNOUNCE_OPPONENT_MOVE' });
    speechMock.spokenUtterances[1].onerror?.({ error: 'voice-unavailable' });
    expect(errors).toEqual(['voice-unavailable']);
    expect(speechMock.spokenUtterances).toHaveLength(3);
    expect(speechMock.spokenUtterances[2].voice).toBeNull();

    manager.dispose();
  });

  it('expands raw piece codes (wP, bP, wN, etc.) into plain English in mismatch announcements without altering normal words', () => {
    expect(expandPieceCodesInText('wP on b2 and bN on g8')).toBe(
      'white pawn on b2 and black knight on g8'
    );
    expect(expandPieceCodesInText('web wrap pawn')).toBe('web wrap pawn');

    const spoken = formatCueAnnouncement({
      type: 'MISMATCH_WARNING',
      text: 'Board differs on 2 squares: b2 (expected wP, saw Empty), c4 (expected bP, saw wN).',
      priority: 'high',
      timestamp: 1000,
    });
    expect(spoken).toBe(
      'Board differs on 2 squares: b 2 (expected white pawn, saw Empty), c 4 (expected black pawn, saw white knight)'
    );
    expect(spoken).not.toMatch(/\b[wb][PNBRQK]\b/);
  });
});
