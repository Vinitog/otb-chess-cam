import { afterEach, describe, expect, it, vi } from 'vitest';
import { Chess } from 'chess.js';
import type { PlatformEvent } from '../../types/index.ts';
import { GameSyncStateMachine } from '../../core/gameSyncStateMachine.ts';
import {
  MAIA3_MODELS,
  MAIA3_NUM_PIECE_CHANNELS,
  MAIA3_TOKEN_SIZE,
  MAIA3_VOCAB_SIZE,
  decodeMaia3Output,
  decodePolicyLogits,
  decodeValueLogits,
  maia3IndexToSquare,
  maia3IndexToUci,
  mirrorFen,
  mirrorSquare,
  mirrorUci,
  prepareMaia3Position,
  sampleMaia3Move,
  selectHeuristicFallbackMove,
  squareToMaia3Index,
  toWhiteWinProb,
  tokenizeBoard,
  uciToMaia3Index,
  type Maia3LoadProgress,
  type Maia3WorkerRequest,
  type Maia3WorkerResponse,
} from '../maia3Codec.ts';
import {
  DEFAULT_MAIA3_TEMPERATURE,
  DEFAULT_MAIA3_TOP_P,
  Maia3PlatformAdapter,
  type Maia3WorkerLike,
} from '../maia3.ts';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

/* ============================================================================
 * Mock Web Worker for Full-Lifecycle Adapter Tests
 * ========================================================================== */

class MockMaia3Worker implements Maia3WorkerLike {
  public readonly sentMessages: Maia3WorkerRequest[] = [];
  public terminated = false;

  private messageListeners: Array<(event: { data: Maia3WorkerResponse }) => void> = [];
  private errorListeners: Array<(event: { message?: string; error?: unknown }) => void> = [];
  private messageErrorListeners: Array<(event: { data?: unknown; message?: string }) => void> = [];

  private readonly onInit: (
    req: Extract<Maia3WorkerRequest, { type: 'init' }>,
    emit: (msg: Maia3WorkerResponse) => void
  ) => void;

  private readonly onPredict: (
    req: Extract<Maia3WorkerRequest, { type: 'predict' }>,
    emit: (msg: Maia3WorkerResponse) => void
  ) => void;

  constructor(opts?: {
    onInit?: (
      req: Extract<Maia3WorkerRequest, { type: 'init' }>,
      emit: (msg: Maia3WorkerResponse) => void
    ) => void;
    onPredict?: (
      req: Extract<Maia3WorkerRequest, { type: 'predict' }>,
      emit: (msg: Maia3WorkerResponse) => void
    ) => void;
  }) {
    this.onInit =
      opts?.onInit ??
      ((req, emit) => {
        const approx = MAIA3_MODELS[req.modelTier].approxBytes;
        emit({
          type: 'progress',
          progress: {
            status: 'downloading',
            percent: 50,
            loadedBytes: Math.round(approx / 2),
            totalBytes: approx,
            fromCache: false,
            modelTier: req.modelTier,
            provider: null,
          },
        });
        emit({
          type: 'progress',
          progress: {
            status: 'ready',
            percent: 100,
            loadedBytes: approx,
            totalBytes: approx,
            fromCache: false,
            modelTier: req.modelTier,
            provider: 'webgpu',
          },
        });
        emit({
          type: 'ready',
          requestId: req.requestId,
          modelTier: req.modelTier,
          provider: 'webgpu',
          fromCache: false,
        });
      });

    this.onPredict =
      opts?.onPredict ??
      ((req, emit) => {
        // Build deterministic mock logits that prefer a known legal move
        const logitsMove = new Float32Array(MAIA3_VOCAB_SIZE);
        const prepared = prepareMaia3Position(req.fen);
        if (prepared.legalMoves.length > 0) {
          // Prefer e7e5 / e2e4 if legal, otherwise first legal move
          const preferred =
            prepared.legalMoves.find((m) => m.uci === 'e7e5' || m.uci === 'e2e4') ??
            prepared.legalMoves[0];
          logitsMove[preferred.index] = 5.0;
        }
        const logitsValue = new Float32Array([0.1, 0.5, 1.2]); // side-to-move slightly better
        const result = decodeMaia3Output(
          req.fen,
          logitsMove,
          logitsValue,
          { temperature: req.temperature, topP: req.topP },
          prepared
        );
        emit({
          type: 'prediction',
          requestId: req.requestId,
          result,
          latencyMs: 12.5,
          provider: 'webgpu',
        });
      });
  }

  public addEventListener(
    type: 'message' | 'error' | 'messageerror',
    listener:
      | ((event: { data: Maia3WorkerResponse }) => void)
      | ((event: { message?: string; error?: unknown }) => void)
      | ((event: { data?: unknown; message?: string }) => void)
  ): void {
    if (type === 'message') {
      this.messageListeners.push(listener as (event: { data: Maia3WorkerResponse }) => void);
    } else if (type === 'error') {
      this.errorListeners.push(listener as (event: { message?: string; error?: unknown }) => void);
    } else {
      this.messageErrorListeners.push(
        listener as (event: { data?: unknown; message?: string }) => void
      );
    }
  }

  public postMessage(message: Maia3WorkerRequest): void {
    this.sentMessages.push(message);
    const emit = (msg: Maia3WorkerResponse) => {
      for (const listener of this.messageListeners) {
        listener({ data: msg });
      }
    };

    // Deliver asynchronously on microtask like a real Worker
    queueMicrotask(() => {
      if (this.terminated) return;
      if (message.type === 'init') {
        this.onInit(message, emit);
      } else if (message.type === 'predict') {
        this.onPredict(message, emit);
      } else if (message.type === 'dispose') {
        emit({ type: 'disposed', requestId: message.requestId });
      }
    });
  }

  public triggerError(message: string): void {
    for (const listener of this.errorListeners) {
      listener({ message });
    }
  }

  public triggerMessageError(message?: string): void {
    for (const listener of this.messageErrorListeners) {
      listener({ message });
    }
  }

  public terminate(): void {
    this.terminated = true;
  }
}

async function flushMicrotasks(count = 6): Promise<void> {
  for (let i = 0; i < count; i++) {
    await Promise.resolve();
  }
}

afterEach(() => {
  vi.useRealTimers();
});

/* ============================================================================
 * 1. 4352-Move Vocabulary Codec Checkpoints
 * ========================================================================== */

describe('Maia-3 4352-move index codec', () => {
  it('matches all verified #12 move index checkpoints exactly', () => {
    expect(uciToMaia3Index('a1a1')).toBe(0);
    expect(uciToMaia3Index('e1c1')).toBe(258);
    expect(uciToMaia3Index('e1g1')).toBe(262);
    expect(uciToMaia3Index('e8g8')).toBe(3902);
    expect(uciToMaia3Index('h8h8')).toBe(4095);
    expect(uciToMaia3Index('a7a8q')).toBe(4096);
    expect(uciToMaia3Index('e7e8q')).toBe(4240);
    expect(uciToMaia3Index('e7e8r')).toBe(4241);
    expect(uciToMaia3Index('e7e8b')).toBe(4242);
    expect(uciToMaia3Index('e7e8n')).toBe(4243);
    expect(uciToMaia3Index('h7h8n')).toBe(4351);

    // Black-POV promotions are NOT in the 4352 vocab (Black must be mirrored first)
    expect(uciToMaia3Index('e2e1q')).toBe(-1);
    expect(uciToMaia3Index('a2a1n')).toBe(-1);
    expect(uciToMaia3Index('e7e8k')).toBe(-1);
    expect(uciToMaia3Index('invalid')).toBe(-1);
  });

  it('round-trips every single index 0..4351 bijectively', () => {
    const seenUcis = new Set<string>();
    for (let idx = 0; idx < MAIA3_VOCAB_SIZE; idx++) {
      const uci = maia3IndexToUci(idx);
      expect(seenUcis.has(uci)).toBe(false);
      seenUcis.add(uci);
      expect(uciToMaia3Index(uci)).toBe(idx);
    }
    expect(seenUcis.size).toBe(4352);

    expect(() => maia3IndexToUci(-1)).toThrow(RangeError);
    expect(() => maia3IndexToUci(4352)).toThrow(RangeError);
    expect(() => maia3IndexToUci(1.5)).toThrow(RangeError);
  });

  it('maps squares with a1=0..h8=63 python-chess ordering', () => {
    expect(squareToMaia3Index('a1')).toBe(0);
    expect(squareToMaia3Index('h1')).toBe(7);
    expect(squareToMaia3Index('a2')).toBe(8);
    expect(squareToMaia3Index('e1')).toBe(4);
    expect(squareToMaia3Index('a8')).toBe(56);
    expect(squareToMaia3Index('e8')).toBe(60);
    expect(squareToMaia3Index('h8')).toBe(63);

    for (let sq = 0; sq < 64; sq++) {
      expect(squareToMaia3Index(maia3IndexToSquare(sq))).toBe(sq);
    }
  });
});

/* ============================================================================
 * 2. Vertical Mirroring for Black-to-Move Positions
 * ========================================================================== */

describe('Maia-3 vertical mirroring (Black POV)', () => {
  it('mirrors squares and UCI moves symmetrically', () => {
    expect(mirrorSquare('a1')).toBe('a8');
    expect(mirrorSquare('h8')).toBe('h1');
    expect(mirrorSquare('e2')).toBe('e7');
    expect(mirrorSquare('e4')).toBe('e5');

    expect(mirrorUci('e7e5')).toBe('e2e4');
    expect(mirrorUci('e8g8')).toBe('e1g1');
    expect(mirrorUci('e8c8')).toBe('e1c1');
    expect(mirrorUci('e2e1q')).toBe('e7e8q');
    expect(mirrorUci('a2b1n')).toBe('a7b8n');

    expect(mirrorUci(mirrorUci('e2e1q'))).toBe('e2e1q');
    expect(mirrorUci(mirrorUci('e8g8'))).toBe('e8g8');
  });

  it('round-trips FEN mirroring including castling rights and en passant', () => {
    const fens = [
      START_FEN,
      // Black to move after 1. e4 with en passant on e3 and mixed castling rights
      'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b Kq e3 0 1',
      // Complex middlegame with partial castling and EP
      'r3k2r/pppq1ppp/2npbn2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b kq - 2 7',
      // Black promotion position
      '4k3/8/8/8/8/8/4p3/3R2K1 b - - 0 40',
    ];

    for (const fen of fens) {
      const mirrored = mirrorFen(fen);
      expect(mirrorFen(mirrored)).toBe(fen);
    }

    // Specific assertions on castling order (canonical KQkq) and EP square
    const afterE4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b Kq e3 0 1';
    const mirroredAfterE4 = mirrorFen(afterE4);
    expect(mirroredAfterE4).toBe(
      'rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w Qk e6 0 1'
    );
  });

  it('maps Black castling and Black promotions onto valid 4352 indices and un-mirrors back', () => {
    // Black can castle kingside (e8g8) and queenside (e8c8)
    const blackCastleFen = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1';
    const logitsCastle = new Float32Array(MAIA3_VOCAB_SIZE);
    logitsCastle[262] = 9.0; // mirrored e1g1 -> Black e8g8
    logitsCastle[258] = 7.0; // mirrored e1c1 -> Black e8c8

    const castleMoves = decodePolicyLogits(blackCastleFen, logitsCastle);
    expect(castleMoves[0].uci).toBe('e8g8');
    expect(castleMoves[0].mirroredUci).toBe('e1g1');
    expect(castleMoves[0].index).toBe(262);
    expect(castleMoves[0].san).toBe('O-O');
    expect(castleMoves[1].uci).toBe('e8c8');
    expect(castleMoves[1].index).toBe(258);
    expect(castleMoves[1].san).toBe('O-O-O');

    // Black pawn on e2 promoting to Queen or Knight on e1
    const blackPromoFen = '7k/8/8/8/8/8/4p3/7K b - - 0 40';
    const logitsPromo = new Float32Array(MAIA3_VOCAB_SIZE);
    logitsPromo[4243] = 8.0; // e7e8n -> Black e2e1n
    logitsPromo[4240] = 6.0; // e7e8q -> Black e2e1q

    const promoMoves = decodePolicyLogits(blackPromoFen, logitsPromo);
    expect(promoMoves[0].uci).toBe('e2e1n');
    expect(promoMoves[0].mirroredUci).toBe('e7e8n');
    expect(promoMoves[0].index).toBe(4243);
    expect(promoMoves[1].uci).toBe('e2e1q');
    expect(promoMoves[1].index).toBe(4240);
  });
});

/* ============================================================================
 * 3. Board Tokenization (64 x 12 Float32Array)
 * ========================================================================== */

describe('Maia-3 board tokenization', () => {
  it('encodes standard starting FEN into Float32Array(768) with a1=0..h8=63 and PNBRQKpnbrqk', () => {
    const tokens = tokenizeBoard(START_FEN);
    expect(tokens).toBeInstanceOf(Float32Array);
    expect(tokens.length).toBe(MAIA3_TOKEN_SIZE);

    // Count total active bits (32 pieces on starting board)
    let sum = 0;
    for (let i = 0; i < tokens.length; i++) sum += tokens[i];
    expect(sum).toBe(32);

    const getVal = (sqName: string, channel: number) =>
      tokens[squareToMaia3Index(sqName) * MAIA3_NUM_PIECE_CHANNELS + channel];

    // Channels: 0:P 1:N 2:B 3:R 4:Q 5:K 6:p 7:n 8:b 9:r 10:q 11:k
    expect(getVal('a1', 3)).toBe(1); // White Rook
    expect(getVal('b1', 1)).toBe(1); // White Knight
    expect(getVal('c1', 2)).toBe(1); // White Bishop
    expect(getVal('d1', 4)).toBe(1); // White Queen
    expect(getVal('e1', 5)).toBe(1); // White King
    expect(getVal('e2', 0)).toBe(1); // White Pawn
    expect(getVal('a8', 9)).toBe(1); // Black Rook
    expect(getVal('e8', 11)).toBe(1); // Black King
    expect(getVal('h8', 9)).toBe(1); // Black Rook
    expect(getVal('e4', 0)).toBe(0); // Empty square
  });

  it('auto-mirrors board tokens when Black is to move in prepareMaia3Position', () => {
    // Black to move after 1. e4
    const afterE4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1';
    const prepared = prepareMaia3Position(afterE4);
    expect(prepared.mirrored).toBe(true);
    expect(prepared.turn).toBe('b');

    // White's pawn on e4 becomes opponent ('p', channel 6) on e5 (rank 4, file 4 => sq 36)
    const e5Idx = squareToMaia3Index('e5');
    expect(prepared.tokens[e5Idx * 12 + 6]).toBe(1);
    // Black's pawn on e7 becomes side-to-move ('P', channel 0) on e2 (sq 12)
    const e2Idx = squareToMaia3Index('e2');
    expect(prepared.tokens[e2Idx * 12 + 0]).toBe(1);
  });
});

/* ============================================================================
 * 4. Legal Move Masking, Value Softmax & Sampling
 * ========================================================================== */

describe('Maia-3 legal masking, value head, and sampling', () => {
  it('strictly masks illegal moves even with huge logits, including castling and EP rights', () => {
    // Starting position: e1e8 (king teleport) is illegal
    const logits = new Float32Array(MAIA3_VOCAB_SIZE);
    const illegalIdx = uciToMaia3Index('e1e8');
    const legalIdx = uciToMaia3Index('e2e4');
    logits[illegalIdx] = 9999;
    logits[legalIdx] = 2.0;

    const scored = decodePolicyLogits(START_FEN, logits);
    expect(scored.length).toBe(20);
    expect(scored[0].uci).toBe('e2e4');
    expect(scored.some((m) => m.uci === 'e1e8')).toBe(false);

    const probSum = scored.reduce((acc, m) => acc + m.probability, 0);
    expect(probSum).toBeCloseTo(1.0, 6);

    // Castling rights lost -> e1g1 must be masked out even though board tokens are identical
    const noCastleFen = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1';
    const castleLogits = new Float32Array(MAIA3_VOCAB_SIZE);
    castleLogits[262] = 100; // e1g1
    const noCastleScored = decodePolicyLogits(noCastleFen, castleLogits);
    expect(noCastleScored.some((m) => m.uci === 'e1g1')).toBe(false);

    // En passant allowed vs disallowed
    const epAllowedFen = 'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3';
    const epDeniedFen = 'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3';
    const epLogits = new Float32Array(MAIA3_VOCAB_SIZE);
    epLogits[uciToMaia3Index('e5d6')] = 50;

    expect(decodePolicyLogits(epAllowedFen, epLogits)[0].uci).toBe('e5d6');
    expect(decodePolicyLogits(epDeniedFen, epLogits).some((m) => m.uci === 'e5d6')).toBe(false);
  });

  it('decodes [loss, draw, win] value logits and converts to White POV correctly', () => {
    // Equal logits -> 1/3 each, expected score = 0.5
    const even = decodeValueLogits([0, 0, 0], 'w');
    expect(even.lossProb).toBeCloseTo(1 / 3, 6);
    expect(even.drawProb).toBeCloseTo(1 / 3, 6);
    expect(even.winProb).toBeCloseTo(1 / 3, 6);
    expect(even.expectedScore).toBeCloseTo(0.5, 6);
    expect(even.whiteWinProb).toBeCloseTo(0.5, 6);

    // Side-to-move winning strongly: logits [loss=-2, draw=0, win=2]
    const wEval = decodeValueLogits([-2, 0, 2], 'w');
    const bEval = decodeValueLogits([-2, 0, 2], 'b');

    expect(wEval.winProb).toBeGreaterThan(wEval.drawProb);
    expect(wEval.drawProb).toBeGreaterThan(wEval.lossProb);
    expect(wEval.lossProb + wEval.drawProb + wEval.winProb).toBeCloseTo(1.0, 6);
    expect(wEval.expectedScore).toBeCloseTo(wEval.winProb + 0.5 * wEval.drawProb, 6);

    // White POV matches expectedScore for White, and 1 - expectedScore for Black
    expect(wEval.whiteWinProb).toBeCloseTo(wEval.expectedScore, 6);
    expect(bEval.whiteWinProb).toBeCloseTo(1 - bEval.expectedScore, 6);
    expect(toWhiteWinProb(0.8, 'w')).toBeCloseTo(0.8, 6);
    expect(toWhiteWinProb(0.8, 'b')).toBeCloseTo(0.2, 6);
  });

  it('supports argmax (temperature <= 0), temperature scaling, and top-p nucleus sampling', () => {
    const logits = new Float32Array(MAIA3_VOCAB_SIZE).fill(-5.0);
    logits[uciToMaia3Index('e2e4')] = 3.0;
    logits[uciToMaia3Index('d2d4')] = 2.0;
    logits[uciToMaia3Index('g1f3')] = 0.0;

    const scored = decodePolicyLogits(START_FEN, logits);
    // At T=1.0: e^3 ≈ 20.09, e^2 ≈ 7.39, e^0 = 1.0, others ≈ 0.0067 each
    // p(e2e4) ≈ 0.703, p(d2d4) ≈ 0.258, p(g1f3) ≈ 0.035

    // Argmax ignores rng
    expect(sampleMaia3Move(scored, { temperature: 0, rng: () => 0.99 }).uci).toBe('e2e4');
    expect(sampleMaia3Move(scored, { temperature: -1, rng: () => 0.99 }).uci).toBe('e2e4');

    // Temperature = 1.0: rng=0.01 -> e2e4, rng=0.80 -> d2d4, rng=0.98 -> g1f3
    expect(sampleMaia3Move(scored, { temperature: 1.0, rng: () => 0.01 }).uci).toBe('e2e4');
    expect(sampleMaia3Move(scored, { temperature: 1.0, rng: () => 0.8 }).uci).toBe('d2d4');
    expect(sampleMaia3Move(scored, { temperature: 1.0, rng: () => 0.98 }).uci).toBe('g1f3');

    // Tight topP (0.5) smaller than top-1 prob (0.703) keeps top-1 only
    expect(sampleMaia3Move(scored, { temperature: 1.0, topP: 0.5, rng: () => 0.99 }).uci).toBe(
      'e2e4'
    );

    // topP = 0.90 keeps [e2e4, d2d4] (cum ~0.961) and excludes g1f3 & tail even at rng=0.99
    expect(sampleMaia3Move(scored, { temperature: 1.0, topP: 0.9, rng: () => 0.99 }).uci).toBe(
      'd2d4'
    );

    // Default top-p (1.0, full distribution) still lets rare tail moves through: Maia's Elo
    // calibration depends on occasionally playing low-probability (often blundering) moves.
    expect(
      sampleMaia3Move(scored, { temperature: 1.0, topP: DEFAULT_MAIA3_TOP_P, rng: () => 0.999 }).uci
    ).not.toMatch(/^(e2e4|d2d4|g1f3)$/);
    // ...whereas the old 0.95 nucleus would never pick them.
    expect(
      sampleMaia3Move(scored, { temperature: 1.0, topP: 0.95, rng: () => 0.999 }).uci
    ).toMatch(/^(e2e4|d2d4|g1f3)$/);

    // High temperature flattens distribution, allowing lower-ranked moves
    const highTempMove = sampleMaia3Move(scored, { temperature: 5.0, rng: () => 0.95 });
    expect(highTempMove.uci).not.toBe('e2e4');
  });

  it('returns move: null on checkmate/stalemate positions', () => {
    // Fool's mate (White checkmated)
    const mateFen = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3';
    const result = decodeMaia3Output(
      mateFen,
      new Float32Array(MAIA3_VOCAB_SIZE),
      new Float32Array([5, 0, -5])
    );
    expect(result.move).toBeNull();
    expect(result.topMoves).toEqual([]);
    expect(result.value.lossProb).toBeGreaterThan(0.95);
  });
});

/* ============================================================================
 * 5. Maia3PlatformAdapter Full Turn Lifecycle & Local Clock
 * ========================================================================== */

describe('Maia3PlatformAdapter lifecycle', () => {
  it('preloads model with progress events, plays full turns, exposes eval/topMoves, and handles Elo conditioning', async () => {
    vi.useFakeTimers();
    const worker = new MockMaia3Worker();
    const events: PlatformEvent[] = [];
    const progressUpdates: Maia3LoadProgress[] = [];

    const adapter = new Maia3PlatformAdapter({
      maiaElo: 1650,
      playerElo: 1400,
      modelTier: '5m',
      temperature: 0,
      thinkingDelayMs: [600, 1200],
      workerFactory: () => worker,
      rng: () => 0.5, // midpoint -> 900ms thinking delay
    });

    adapter.onEvent((e) => events.push(e));
    adapter.onLoadProgress((p) => progressUpdates.push(p));

    await adapter.connect();
    expect(events.some((e) => e.type === 'connected')).toBe(true);
    expect(progressUpdates.some((p) => p.percent === 50 && p.status === 'downloading')).toBe(true);
    expect(adapter.getLoadProgress().status).toBe('ready');
    expect(adapter.getLoadProgress().provider).toBe('webgpu');

    const { gameId } = await adapter.startGame({
      mode: 'local',
      color: 'white',
      timeControl: { initialSeconds: 300, incrementSeconds: 5 },
    });

    expect(gameId).toMatch(/^maia3-/);
    const startEvt = events.find((e) => e.type === 'gameStart');
    expect(startEvt).toBeDefined();
    if (startEvt?.type === 'gameStart') {
      expect(startEvt.playerColor).toBe('w');
      expect(startEvt.opponentRating).toBe(1650);
      expect(startEvt.clock?.wtimeMs).toBe(300_000);
    }

    // Player plays 1. e2e4 after 2 seconds (clocks do not tick before Move 1)
    vi.advanceTimersByTime(2000);
    await adapter.submitMove('e2e4');

    // Immediately after submitMove: player's move is recorded, Maia is still thinking (900ms delay)
    const afterPlayerState = events.filter((e) => e.type === 'gameState').at(-1);
    expect(afterPlayerState?.type === 'gameState' && afterPlayerState.moves).toEqual(['e2e4']);
    // Move 1 starts the clock without deducting pre-move-1 time
    expect(afterPlayerState?.type === 'gameState' && afterPlayerState.clock?.wtimeMs).toBe(300_000);

    // Worker received predict request with exact Elo conditioning
    await flushMicrotasks();
    const predictReq = worker.sentMessages.find((m) => m.type === 'predict');
    expect(predictReq).toBeDefined();
    if (predictReq?.type === 'predict') {
      expect(predictReq.eloSelf).toBe(1650);
      expect(predictReq.eloOppo).toBe(1400);
    }

    // Advance past 900ms thinking delay -> Maia plays e7e5
    await vi.advanceTimersByTimeAsync(950);

    const afterMaiaState = events.filter((e) => e.type === 'gameState').at(-1);
    expect(afterMaiaState?.type === 'gameState' && afterMaiaState.moves).toEqual(['e2e4', 'e7e5']);

    // Eval and topMoves are populated
    const evalInfo = adapter.getEval();
    expect(evalInfo).not.toBeNull();
    expect(evalInfo!.turn).toBe('b');
    expect(evalInfo!.expectedScore).toBeGreaterThan(0.5);
    expect(adapter.getTopMoves(3).length).toBe(3);
    expect(adapter.getTopMoves(1)[0].uci).toBe('e7e5');

    // Submitting illegal move emits moveRejected
    await adapter.submitMove('e1e8');
    expect(events.some((e) => e.type === 'moveRejected' && e.uci === 'e1e8')).toBe(true);

    await adapter.disconnect();
    expect(worker.terminated).toBe(true);
    expect(events.some((e) => e.type === 'disconnected')).toBe(true);
  });

  it('makes Maia move immediately when player plays Black', async () => {
    vi.useFakeTimers();
    const worker = new MockMaia3Worker();
    const events: PlatformEvent[] = [];

    const adapter = new Maia3PlatformAdapter({
      temperature: 0,
      thinkingDelayMs: 600,
      workerFactory: () => worker,
    });
    adapter.onEvent((e) => events.push(e));

    await adapter.startGame({ mode: 'local', color: 'black', elo: 1200 });
    await vi.advanceTimersByTimeAsync(650);

    const state = events.filter((e) => e.type === 'gameState').at(-1);
    expect(state?.type === 'gameState' && state.moves).toEqual(['e2e4']);

    await adapter.disconnect();
  });

  it('waits until Move 1 before ticking local chess clock and flags when player runs out of time', async () => {
    vi.useFakeTimers();
    const worker = new MockMaia3Worker();
    const events: PlatformEvent[] = [];

    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 0,
      clockTickIntervalMs: 250,
      workerFactory: () => worker,
    });
    adapter.onEvent((e) => events.push(e));

    await adapter.startGame({
      mode: 'local',
      color: 'white',
      timeControl: { initialSeconds: 2, incrementSeconds: 0 },
    });

    // Clock stays parked at full initial time before Move 1
    await vi.advanceTimersByTimeAsync(5000);
    expect(adapter.getClock()?.wtimeMs).toBe(2000);
    expect(adapter.getClock()?.btimeMs).toBe(2000);

    // Player plays 1. e2e4 -> Maia replies immediately (0ms delay) -> White's clock starts ticking
    await adapter.submitMove('e2e4');
    await flushMicrotasks();
    await vi.advanceTimersByTimeAsync(50);

    await vi.advanceTimersByTimeAsync(1000);
    expect(adapter.getClock()?.wtimeMs).toBeLessThanOrEqual(1050);

    await vi.advanceTimersByTimeAsync(1250);
    const overEvt = events.find((e) => e.type === 'gameOver');
    expect(overEvt).toBeDefined();
    if (overEvt?.type === 'gameOver') {
      expect(overEvt.status).toBe('outoftime');
      expect(overEvt.winner).toBe('b');
    }

    await adapter.disconnect();
  });

  it('handles checkmate, resign, abort, and draw offers cleanly', async () => {
    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 0,
      predictor: async ({ fen }) => selectHeuristicFallbackMove(fen, 1500, { rng: () => 0.5 }),
    });
    const events: PlatformEvent[] = [];
    adapter.onEvent((e) => events.push(e));

    // White mate in 1 (Scholar's mate position: Qxf7#)
    const mateInOneFen = 'r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4';
    await adapter.startGame({ mode: 'local', color: 'white', initialFen: mateInOneFen });
    await adapter.submitMove('h5f7');

    const mateOver = events.filter((e) => e.type === 'gameOver').at(-1);
    expect(mateOver?.type === 'gameOver' && mateOver.status).toBe('mate');
    expect(mateOver?.type === 'gameOver' && mateOver.winner).toBe('w');

    // Resign
    await adapter.startGame({ mode: 'local', color: 'white' });
    await adapter.resign();
    const resignOver = events.filter((e) => e.type === 'gameOver').at(-1);
    expect(resignOver?.type === 'gameOver' && resignOver.status).toBe('resign');
    expect(resignOver?.type === 'gameOver' && resignOver.winner).toBe('b');

    // Abort
    await adapter.startGame({ mode: 'local', color: 'white' });
    await adapter.abort();
    const abortOver = events.filter((e) => e.type === 'gameOver').at(-1);
    expect(abortOver?.type === 'gameOver' && abortOver.status).toBe('aborted');

    // Draw offer (neutral eval -> accepted)
    await adapter.startGame({ mode: 'local', color: 'white' });
    await adapter.offerDraw();
    const drawOver = events.filter((e) => e.type === 'gameOver').at(-1);
    expect(drawOver?.type === 'gameOver' && drawOver.status).toBe('draw');

    await adapter.disconnect();
  });

  it('surfaces clear error on load failure and supports optional offline heuristic fallback', async () => {
    const failingWorkerFactory = () =>
      new MockMaia3Worker({
        onInit: (req, emit) => {
          emit({
            type: 'error',
            requestId: req.requestId,
            message: 'Network offline (simulated)',
            code: 'MAIA3_INIT_FAILED',
          });
        },
      });

    // 1. Default strict mode: emits clear error and rejects connect()
    const strictEvents: PlatformEvent[] = [];
    const strictAdapter = new Maia3PlatformAdapter({
      workerFactory: failingWorkerFactory,
      allowHeuristicFallback: false,
    });
    strictAdapter.onEvent((e) => strictEvents.push(e));

    await expect(strictAdapter.connect()).rejects.toThrow(/Network offline/);
    expect(strictAdapter.getLoadProgress().status).toBe('error');
    expect(strictEvents.some((e) => e.type === 'error' && e.code === 'MAIA3_LOAD_FAILED')).toBe(
      true
    );

    // 2. Heuristic fallback enabled: still surfaces error event, never crashes, plays legal moves!
    const fallbackEvents: PlatformEvent[] = [];
    const fallbackAdapter = new Maia3PlatformAdapter({
      workerFactory: failingWorkerFactory,
      allowHeuristicFallback: true,
      thinkingDelayMs: 0,
      rng: () => 0.5,
    });
    fallbackAdapter.onEvent((e) => fallbackEvents.push(e));

    await fallbackAdapter.connect();
    expect(fallbackAdapter.isUsingFallback()).toBe(true);
    expect(fallbackAdapter.getLoadProgress().status).toBe('fallback');
    expect(
      fallbackEvents.some((e) => e.type === 'error' && e.code === 'MAIA3_LOAD_FAILED')
    ).toBe(true);

    await fallbackAdapter.startGame({ mode: 'local', color: 'white' });
    await fallbackAdapter.submitMove('e2e4');
    await flushMicrotasks();

    const lastState = fallbackEvents.filter((e) => e.type === 'gameState').at(-1);
    expect(lastState?.type === 'gameState' && lastState.moves.length).toBe(2);
    if (lastState?.type === 'gameState') {
      const verify = new Chess();
      for (const uci of lastState.moves) {
        expect(
          verify.move({
            from: uci.slice(0, 2),
            to: uci.slice(2, 4),
            promotion: uci[4],
          })
        ).not.toBeNull();
      }
    }

    await fallbackAdapter.disconnect();
  });

  it('integrates cleanly with GameSyncStateMachine via PlatformEvent stream', async () => {
    vi.useFakeTimers();
    const worker = new MockMaia3Worker();
    const adapter = new Maia3PlatformAdapter({
      temperature: 0,
      thinkingDelayMs: 600,
      workerFactory: () => worker,
    });
    const sync = new GameSyncStateMachine();

    adapter.onEvent((evt) => {
      sync.onPlatformEvent(evt, Date.now());
    });

    await adapter.startGame({ mode: 'local', color: 'white' });
    expect(sync.getSnapshot().phase).toBe('YOUR_TURN');

    await adapter.submitMove('e2e4');
    expect(sync.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');

    await vi.advanceTimersByTimeAsync(650);
    const snap = sync.getSnapshot();
    expect(snap.phase).toBe('AWAITING_OPPONENT_EXECUTION');
    expect(snap.pendingOpponent?.move.uci).toBe('e7e5');

    await adapter.disconnect();
  });

  it('supports switching model tiers (5m -> 23m) and direct evaluatePosition()', async () => {
    const worker = new MockMaia3Worker();
    const adapter = new Maia3PlatformAdapter({
      maiaElo: 1800,
      playerElo: 1750,
      modelTier: '5m',
      workerFactory: () => worker,
    });

    await adapter.preloadModel('23m');
    expect(adapter.getLoadProgress().modelTier).toBe('23m');
    expect(adapter.getLoadProgress().status).toBe('ready');

    const initMsg = worker.sentMessages.find((m) => m.type === 'init');
    expect(initMsg?.type === 'init' && initMsg.modelTier).toBe('23m');

    const result = await adapter.evaluatePosition(START_FEN, {
      eloSelf: 2100,
      eloOppo: 2000,
      temperature: 0,
    });
    expect(result.move?.uci).toBe('e2e4');
    expect(adapter.getEval()?.whiteWinProb).toBeCloseTo(result.value.whiteWinProb, 6);
    expect(adapter.getTopMoves(5).length).toBe(5);

    const predictMsg = worker.sentMessages.find((m) => m.type === 'predict');
    expect(predictMsg?.type === 'predict' && predictMsg.eloSelf).toBe(2100);
    expect(predictMsg?.type === 'predict' && predictMsg.eloOppo).toBe(2000);
    expect(predictMsg?.type === 'predict' && predictMsg.temperature).toBe(0);

    await adapter.disconnect();
  });

  it('stopGame() halts clock ticks and pending bot moves silently so Return to Home never snaps back to the board', async () => {
    vi.useFakeTimers();
    const worker = new MockMaia3Worker();
    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 600,
      clockTickIntervalMs: 250,
      workerFactory: () => worker,
    });
    const sync = new GameSyncStateMachine();
    const eventsAfterStop: PlatformEvent[] = [];
    let stopped = false;

    adapter.onEvent((evt) => {
      if (stopped) eventsAfterStop.push(evt);
      sync.onPlatformEvent(evt, Date.now());
    });

    await adapter.startGame({
      mode: 'local',
      color: 'white',
      timeControl: { initialSeconds: 600, incrementSeconds: 5 },
    });
    await adapter.submitMove('e2e4');
    // Bot is currently thinking AND clock ticker is running
    expect(sync.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');

    // User clicks "Return to Home"
    stopped = true;
    adapter.stopGame();
    sync.reset();

    // Advance well past thinking delay and several clock ticks
    await vi.advanceTimersByTimeAsync(2500);

    expect(eventsAfterStop).toEqual([]);
    expect(adapter.getActiveGameId()).toBeNull();
    expect(sync.getSnapshot().phase).toBe('IDLE');
    expect(sync.getSnapshot().pendingOpponent).toBeNull();

    // Starting a brand new game afterwards still works immediately without re-downloading model
    stopped = false;
    await adapter.startGame({ mode: 'local', color: 'white' });
    expect(sync.getSnapshot().phase).toBe('YOUR_TURN');

    await adapter.disconnect();
  });

  it('defaults to Maia-3 23M model tier with heuristic fallback disabled and calibrated sampling (temperature=1.0, topP=1.0 full distribution)', async () => {
    const worker = new MockMaia3Worker();
    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 0,
      workerFactory: () => worker,
    });
    expect(adapter.getLoadProgress().modelTier).toBe('23m');
    expect(adapter.getLoadProgress().totalBytes).toBe(MAIA3_MODELS['23m'].approxBytes);
    expect(adapter.isUsingFallback()).toBe(false);

    await adapter.evaluatePosition(START_FEN);
    const predictMsg = worker.sentMessages.find((m) => m.type === 'predict');
    expect(predictMsg?.type).toBe('predict');
    if (predictMsg?.type === 'predict') {
      expect(predictMsg.temperature).toBe(DEFAULT_MAIA3_TEMPERATURE);
      expect(predictMsg.temperature).toBe(1.0);
      expect(predictMsg.topP).toBe(DEFAULT_MAIA3_TOP_P);
      // Elo calibration relies on sampling the full policy distribution (no tail trimming).
      expect(DEFAULT_MAIA3_TOP_P).toBe(1);
    }

    // Non-finite or invalid sampling overrides fall back safely instead of producing NaN logits
    adapter.configure({ temperature: Number.NaN, topP: 0 });
    await adapter.evaluatePosition(START_FEN);
    const secondPredict = worker.sentMessages.filter((m) => m.type === 'predict').at(-1);
    expect(secondPredict?.type === 'predict' && secondPredict.temperature).toBe(1.0);
    expect(secondPredict?.type === 'predict' && secondPredict.topP).toBe(1);

    await adapter.disconnect();
  });
});

describe('iOS Safari WebAssembly.Memory clamp', () => {
  it('clamps descriptor.maximum to 4096 pages when shared: true without mutating non-shared memories', async () => {
    const originalMemory = globalThis.WebAssembly.Memory;
    const seenDescriptors: WebAssembly.MemoryDescriptor[] = [];

    class FakeWasmMemory {
      public readonly descriptor: WebAssembly.MemoryDescriptor;
      constructor(descriptor: WebAssembly.MemoryDescriptor) {
        seenDescriptors.push(descriptor);
        this.descriptor = descriptor;
      }
    }

    // Temporarily replace WebAssembly.Memory with spy constructor
    globalThis.WebAssembly.Memory = FakeWasmMemory as unknown as typeof WebAssembly.Memory;
    try {
      const { installIosSafariWasmMemoryFix } = await import('../maia3.worker.ts');
      installIosSafariWasmMemoryFix();

      // Shared memory requesting 65536 pages -> clamped to 4096
      new globalThis.WebAssembly.Memory({ initial: 16, maximum: 65536, shared: true });
      // Non-shared memory requesting 8192 pages -> untouched
      new globalThis.WebAssembly.Memory({ initial: 16, maximum: 8192, shared: false });
      // Shared memory requesting 2048 pages -> untouched
      new globalThis.WebAssembly.Memory({ initial: 16, maximum: 2048, shared: true });

      expect(seenDescriptors[0].maximum).toBe(4096);
      expect(seenDescriptors[0].shared).toBe(true);
      expect(seenDescriptors[1].maximum).toBe(8192);
      expect(seenDescriptors[2].maximum).toBe(2048);
    } finally {
      globalThis.WebAssembly.Memory = originalMemory;
    }
  });
});

/* ============================================================================
 * 6. Adversarial Review Fixes (C10, H12, M14, L9)
 * ========================================================================== */

describe('Maia3PlatformAdapter hardening & recovery', () => {
  it('H12: terminates worker on error/messageerror, sets loadProgress to error, and respawns + retries once in scheduleMaiaMove', async () => {
    const workers: MockMaia3Worker[] = [];
    let workerNum = 0;

    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 0,
      modelTier: '5m',
      workerFactory: () => {
        workerNum += 1;
        const myNum = workerNum;
        const w = new MockMaia3Worker({
          onPredict: (req, emit) => {
            if (myNum === 1) {
              // First worker crashes mid-predict via worker error event
              w.triggerError('WASM OOM crash');
              return;
            }
            // Second (respawned) worker succeeds cleanly
            const prepared = prepareMaia3Position(req.fen);
            const logitsMove = new Float32Array(MAIA3_VOCAB_SIZE);
            const preferred = prepared.legalMoves.find((m) => m.uci === 'e7e5') ?? prepared.legalMoves[0]!;
            logitsMove[preferred.index] = 6.0;
            const result = decodeMaia3Output(
              req.fen,
              logitsMove,
              new Float32Array([0, 0, 0]),
              { temperature: 0 },
              prepared
            );
            emit({
              type: 'prediction',
              requestId: req.requestId,
              result,
              latencyMs: 8,
              provider: 'wasm',
            });
          },
        });
        workers.push(w);
        return w;
      },
    });

    const events: PlatformEvent[] = [];
    adapter.onEvent((e) => events.push(e));

    await adapter.connect();
    expect(workers).toHaveLength(1);

    await adapter.startGame({ mode: 'local', color: 'white' });
    await adapter.submitMove('e2e4');

    // Wait for crash -> respawn -> reload -> retry -> move
    await new Promise((r) => setTimeout(r, 30));

    expect(workers).toHaveLength(2);
    expect(workers[0]!.terminated).toBe(true);
    expect(workers[1]!.terminated).toBe(false);
    // Should NOT have emitted MAIA3_INFERENCE_FAILED because retry succeeded!
    expect(events.some((e) => e.type === 'error' && e.code === 'MAIA3_INFERENCE_FAILED')).toBe(false);
    const lastState = events.filter((e) => e.type === 'gameState').at(-1);
    expect(lastState?.type === 'gameState' && lastState.moves).toEqual(['e2e4', 'e7e5']);

    // Verify messageerror also terminates the worker and marks loadProgress status='error'
    workers[1]!.triggerMessageError('Structured clone failure');
    expect(workers[1]!.terminated).toBe(true);
    expect(adapter.getLoadProgress().status).toBe('error');

    await adapter.disconnect();
  });

  it('H12: times out wedged worker requests and terminates the stuck worker', async () => {
    vi.useFakeTimers();
    const workers: MockMaia3Worker[] = [];

    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 0,
      initTimeoutMs: 500,
      predictTimeoutMs: 100,
      workerFactory: () => {
        const w = new MockMaia3Worker({
          onPredict: () => {
            // Never responds (wedged worker)
          },
        });
        workers.push(w);
        return w;
      },
    });

    await adapter.connect();
    const evalPromise = adapter.evaluatePosition(START_FEN);
    // Attach rejection handler before advancing timers to avoid unhandled rejection warning
    const settled = expect(evalPromise).rejects.toThrow(/timed out after 100ms/);

    await vi.advanceTimersByTimeAsync(150);
    await settled;
    expect(workers[0]!.terminated).toBe(true);
    expect(adapter.getLoadProgress().status).toBe('error');

    await adapter.disconnect();
  });

  it('M14 & C10: disconnect() resets loadProgress to idle, configure() tier/URL swap triggers reload, and preloadPromise finally guard is safe', async () => {
    const worker = new MockMaia3Worker();
    const adapter = new Maia3PlatformAdapter({
      modelTier: '5m',
      modelUrl: 'https://cdn.example/model-a.onnx',
      thinkingDelayMs: 0,
      workerFactory: () => worker,
    });

    await adapter.connect();
    expect(adapter.getLoadProgress().status).toBe('ready');

    // Change modelUrl while staying on same tier '5m' -> startGame() MUST reload!
    adapter.configure({ modelUrl: 'https://cdn.example/model-b.onnx' });
    await adapter.startGame({ mode: 'local', color: 'white' });

    const initUrls = worker.sentMessages
      .filter((m): m is Extract<Maia3WorkerRequest, { type: 'init' }> => m.type === 'init')
      .map((m) => m.modelUrl);
    expect(initUrls).toEqual([
      'https://cdn.example/model-a.onnx',
      'https://cdn.example/model-b.onnx',
    ]);

    // Change modelTier via configure() -> evaluatePosition()/runInference() MUST reload!
    adapter.configure({ modelTier: '23m', modelUrl: undefined });
    await adapter.evaluatePosition(START_FEN);

    const initTiers = worker.sentMessages
      .filter((m): m is Extract<Maia3WorkerRequest, { type: 'init' }> => m.type === 'init')
      .map((m) => m.modelTier);
    expect(initTiers).toEqual(['5m', '5m', '23m']);

    // disconnect() resets loadProgress to 'idle'
    await adapter.disconnect();
    expect(adapter.getLoadProgress().status).toBe('idle');
    expect(adapter.getLoadProgress().percent).toBe(0);
    expect(adapter.getLoadProgress().provider).toBeNull();
  });

  it('C10: preloadModel finally guard does not clobber a newer overlapping preloadPromise', async () => {
    const initResolvers: Array<() => void> = [];
    const worker = new MockMaia3Worker({
      onInit: (req, emit) => {
        initResolvers.push(() => {
          emit({
            type: 'ready',
            requestId: req.requestId,
            modelTier: req.modelTier,
            provider: 'wasm',
            fromCache: false,
          });
        });
      },
    });

    const adapter = new Maia3PlatformAdapter({
      modelTier: '5m',
      workerFactory: () => worker,
    });

    // Start preload for 5m (in-flight), then immediately switch to 23m
    const p1 = adapter.preloadModel('5m');
    await flushMicrotasks();
    const p2 = adapter.preloadModel('23m');
    await flushMicrotasks();
    // Third call for 23m while 23m is still pending should deduplicate with p2 even after p1 finishes
    initResolvers[0]!();
    await p1;

    const p3 = adapter.preloadModel('23m');
    await flushMicrotasks();
    // Deduplicated: still only 2 init messages sent (5m + 23m), NOT 3!
    expect(worker.sentMessages.filter((m) => m.type === 'init')).toHaveLength(2);

    initResolvers[1]!();
    await Promise.all([p2, p3]);

    expect(adapter.getLoadProgress().modelTier).toBe('23m');
    await adapter.disconnect();
  });

  it('L9: scheduleMaiaMove catches chess.js v1.x thrown error on illegal output and emits MAIA3_ILLEGAL_OUTPUT', async () => {
    const events: PlatformEvent[] = [];
    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 0,
      predictor: async () => ({
        move: {
          uci: 'e1e8', // Illegal king teleport; chess.js v1.x throws on chess.move()
          san: 'Ke8',
          mirroredUci: 'e1e8',
          index: 0,
          logit: 10,
          probability: 1,
        },
        topMoves: [],
        value: {
          lossProb: 0.3,
          drawProb: 0.4,
          winProb: 0.3,
          expectedScore: 0.5,
          whiteWinProb: 0.5,
          turn: 'b',
        },
      }),
    });
    adapter.onEvent((e) => events.push(e));

    await adapter.startGame({ mode: 'local', color: 'white' });
    await adapter.submitMove('e2e4');
    await flushMicrotasks(10);

    expect(events.some((e) => e.type === 'error' && e.code === 'MAIA3_ILLEGAL_OUTPUT')).toBe(true);
    await adapter.disconnect();
  });

  it('defaults maiaElo and playerElo to 1000 when unspecified', async () => {
    const observedParams: Array<{ eloSelf: number; eloOppo: number }> = [];
    const adapter = new Maia3PlatformAdapter({
      thinkingDelayMs: 0,
      predictor: async (params) => {
        observedParams.push({ eloSelf: params.eloSelf, eloOppo: params.eloOppo });
        return selectHeuristicFallbackMove(params.fen, params.eloSelf, { rng: () => 0.5 });
      },
    });
    const events: PlatformEvent[] = [];
    adapter.onEvent((e) => events.push(e));

    await adapter.startGame({ mode: 'local', color: 'white' });
    const startEv = events.find((e) => e.type === 'gameStart');
    expect(startEv?.type === 'gameStart' ? startEv.opponentRating : null).toBe(1000);

    await adapter.submitMove('e2e4');
    await flushMicrotasks(10);
    expect(observedParams[0]).toEqual({ eloSelf: 1000, eloOppo: 1000 });
    await adapter.disconnect();
  });
});



describe('Maia3PlatformAdapter — slow downloads, double starts and stuck turns', () => {
  const heuristic = async ({ fen }: { fen: string }) =>
    selectHeuristicFallbackMove(fen, 1500, { rng: () => 0.5 });

  it('does not time out while the model download keeps making progress', async () => {
    vi.useFakeTimers();
    try {
      const spec = MAIA3_MODELS['23m'];
      const worker = new MockMaia3Worker({
        onInit: (req, emit) => {
          let n = 0;
          const timer = setInterval(() => {
            n += 1;
            if (n < 10) {
              emit({
                type: 'progress',
                progress: {
                  status: 'downloading',
                  percent: n * 10,
                  loadedBytes: n,
                  totalBytes: spec.approxBytes,
                  fromCache: false,
                  modelTier: req.modelTier,
                  provider: null,
                },
              });
              return;
            }
            clearInterval(timer);
            emit({
              type: 'ready',
              requestId: req.requestId,
              modelTier: req.modelTier,
              provider: 'wasm',
              fromCache: false,
            });
          }, 80);
        },
      });
      const adapter = new Maia3PlatformAdapter({ workerFactory: () => worker, initTimeoutMs: 100 });
      const load = adapter.preloadModel('23m');
      await vi.advanceTimersByTimeAsync(1000);
      await load;
      expect(adapter.getLoadProgress().status).toBe('ready');
    } finally {
      vi.useRealTimers();
    }
  });

  it('starts one game when Start is tapped twice while the model loads', async () => {
    let finishLoad = () => {};
    const worker = new MockMaia3Worker({
      onInit: (req, emit) => {
        finishLoad = () =>
          emit({
            type: 'ready',
            requestId: req.requestId,
            modelTier: req.modelTier,
            provider: 'wasm',
            fromCache: true,
          });
      },
    });
    const adapter = new Maia3PlatformAdapter({ workerFactory: () => worker });
    const starts: PlatformEvent[] = [];
    adapter.onEvent((e) => {
      if (e.type === 'gameStart') starts.push(e);
    });
    const first = adapter.startGame({ mode: 'ai', color: 'white' }).catch((e: unknown) => e);
    const second = adapter.startGame({ mode: 'ai', color: 'white' });
    await Promise.resolve();
    finishLoad();
    expect(await first).toMatchObject({ code: 'SUPERSEDED' });
    await second;
    expect(starts).toHaveLength(1);
    await adapter.disconnect();
  });

  it('can retry its move after a failed inference', async () => {
    let fail = true;
    const adapter = new Maia3PlatformAdapter({
      predictor: async (params) => {
        if (fail) throw new Error('boom');
        return heuristic(params);
      },
      thinkingDelayMs: 0,
    });
    const events: PlatformEvent[] = [];
    adapter.onEvent((e) => events.push(e));
    await adapter.startGame({ mode: 'ai', color: 'black' });
    await vi.waitFor(() =>
      expect(events.some((e) => e.type === 'error' && e.code === 'MAIA3_INFERENCE_FAILED')).toBe(true)
    );
    expect(adapter.getMoves()).toEqual([]);
    fail = false;
    adapter.retryTurn();
    await vi.waitFor(() => expect(adapter.getMoves()).toHaveLength(1));
    // Now it is the player's turn: retrying must not make Maia move for them
    adapter.retryTurn();
    await new Promise((r) => setTimeout(r, 10));
    expect(adapter.getMoves()).toHaveLength(1);
    await adapter.disconnect();
  });

  it('tells the caller whether a draw offer was accepted', async () => {
    const adapter = new Maia3PlatformAdapter({ predictor: heuristic, thinkingDelayMs: 0 });
    await adapter.startGame({ mode: 'ai', color: 'white' });
    expect(await adapter.offerDraw()).toBe(true);
    expect(await adapter.offerDraw()).toBe(false);
    await adapter.disconnect();
  });
});
