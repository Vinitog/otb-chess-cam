import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Flag,
  Hand,
  Handshake,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Undo2,
  Volume2,
  X,
  Zap,
} from 'lucide-react';
import { Chess } from 'chess.js';
import type { BoardArrow } from './ChessBoard2D.tsx';
import { ChessBoard2D } from './ChessBoard2D.tsx';
import { SetupPanel } from './SetupPanel.tsx';
import { buildPgnFromHistory, formatClockMs } from './cameraUtils.ts';
import type { OtbGameController } from './useOtbGameController.ts';

interface PlayViewProps {
  controller: OtbGameController;
  onGoToCalibrate: () => void;
}

export function PlayView({ controller, onGoToCalibrate }: PlayViewProps) {
  const { snapshot } = controller;
  const [selectedSimUci, setSelectedSimUci] = useState<string>('');
  const [copiedPgn, setCopiedPgn] = useState<boolean>(false);

  const isSimulated = controller.engineId === 'simulated';
  const isGameActive =
    snapshot.phase !== 'IDLE' && snapshot.phase !== 'GAME_OVER';

  const currentTurn = useMemo(() => {
    try {
      return new Chess(snapshot.currentFen).turn();
    } catch {
      return 'w';
    }
  }, [snapshot.currentFen]);

  const playerIsWhite = snapshot.playerColor === 'w';
  const boardOrientation = playerIsWhite ? 'white' : 'black';

  // Determine 2D board interactivity:
  // - TIME_SCRAMBLE: taps submit directly to platform
  // - Simulated engine on YOUR_TURN / PENDING_SEND: taps inject physical moves into SimulatedCameraEngine!
  const canTapBoard =
    (snapshot.phase === 'TIME_SCRAMBLE' && currentTurn === snapshot.playerColor) ||
    (isSimulated && snapshot.phase === 'YOUR_TURN' && currentTurn === snapshot.playerColor);

  const handleBoardMoveUci = (uci: string) => {
    if (snapshot.phase === 'TIME_SCRAMBLE') {
      controller.submitManualBoardMove(uci);
    } else if (isSimulated) {
      controller.simInjectPlayerMove(uci);
    }
  };

  // Board arrow & highlights
  const activeArrow: BoardArrow | null = useMemo(() => {
    if (snapshot.pendingOpponent) {
      return {
        from: snapshot.pendingOpponent.move.from,
        to: snapshot.pendingOpponent.move.to,
        color: snapshot.phase === 'MISMATCH_RECOVERY' ? 'rose' : 'amber',
      };
    }
    if (snapshot.pendingOutgoing) {
      return {
        from: snapshot.pendingOutgoing.move.from,
        to: snapshot.pendingOutgoing.move.to,
        color: 'cyan',
      };
    }
    if (snapshot.candidateMove) {
      return {
        from: snapshot.candidateMove.from,
        to: snapshot.candidateMove.to,
        color: 'emerald',
      };
    }
    return null;
  }, [snapshot.pendingOpponent, snapshot.pendingOutgoing, snapshot.candidateMove, snapshot.phase]);

  const lastMove = useMemo(() => {
    const last = snapshot.moveHistory[snapshot.moveHistory.length - 1];
    return last ? { from: last.from, to: last.to } : null;
  }, [snapshot.moveHistory]);

  const pendingMoveSquares = useMemo(() => {
    if (snapshot.pendingOpponent) {
      return {
        from: snapshot.pendingOpponent.move.from,
        to: snapshot.pendingOpponent.move.to,
      };
    }
    if (snapshot.pendingOutgoing) {
      return {
        from: snapshot.pendingOutgoing.move.from,
        to: snapshot.pendingOutgoing.move.to,
      };
    }
    return null;
  }, [snapshot.pendingOpponent, snapshot.pendingOutgoing]);

  const opponentClockMs = snapshot.clock
    ? playerIsWhite
      ? snapshot.clock.btimeMs
      : snapshot.clock.wtimeMs
    : null;
  const playerClockMs = snapshot.clock
    ? playerIsWhite
      ? snapshot.clock.wtimeMs
      : snapshot.clock.btimeMs
    : null;

  const opponentTurnActive =
    isGameActive &&
    (snapshot.phase === 'WAITING_OPPONENT_ONLINE' ||
      (snapshot.phase === 'TIME_SCRAMBLE' && currentTurn !== snapshot.playerColor));
  const playerTurnActive =
    isGameActive &&
    (snapshot.phase === 'YOUR_TURN' ||
      snapshot.phase === 'PENDING_SEND' ||
      snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' ||
      snapshot.phase === 'MISMATCH_RECOVERY' ||
      (snapshot.phase === 'TIME_SCRAMBLE' && currentTurn === snapshot.playerColor));

  // PGN export
  const pgnText = useMemo(() => {
    const resultStr =
      snapshot.phase === 'GAME_OVER'
        ? snapshot.winner === 'w'
          ? '1-0'
          : snapshot.winner === 'b'
            ? '0-1'
            : '1/2-1/2'
        : '*';
    const whiteName = playerIsWhite ? 'You' : snapshot.opponentName ?? 'Opponent';
    const blackName = playerIsWhite ? snapshot.opponentName ?? 'Opponent' : 'You';
    return buildPgnFromHistory(snapshot.moveHistory, {
      whiteName,
      blackName,
      result: resultStr,
    });
  }, [snapshot.moveHistory, snapshot.phase, snapshot.winner, snapshot.opponentName, playerIsWhite]);

  const handleCopyPgn = async () => {
    try {
      await navigator.clipboard.writeText(pgnText);
      setCopiedPgn(true);
      setTimeout(() => setCopiedPgn(false), 1800);
    } catch {
      // Clipboard may be unavailable in restricted contexts
    }
  };

  // Paired moves for compact two-column table
  const movePairs = useMemo(() => {
    const pairs: Array<{ num: number; white?: string; black?: string }> = [];
    for (let i = 0; i < snapshot.moveHistory.length; i += 2) {
      pairs.push({
        num: Math.floor(i / 2) + 1,
        white: snapshot.moveHistory[i]?.san,
        black: snapshot.moveHistory[i + 1]?.san,
      });
    }
    return pairs;
  }, [snapshot.moveHistory]);

  const undoPercent = snapshot.pendingOutgoing
    ? Math.max(0, Math.min(100, (snapshot.pendingOutgoing.remainingUndoMs / 1500) * 100))
    : 0;

  const isHandDetected = Boolean(snapshot.lastObservation?.isHandPresent);
  const effectiveSimUci =
    selectedSimUci && controller.legalMoves.some((m) => m.uci === selectedSimUci)
      ? selectedSimUci
      : controller.legalMoves[0]?.uci ?? '';

  return (
    <div className="play-layout">
      {/* ==================== LEFT / PRIMARY COLUMN ==================== */}
      <div className="play-primary-col">
        {/* Auto-offered Time Scramble prompt when player clock < 60s */}
        {controller.shouldOfferTimeScramble && (
          <div className="scramble-offer-banner" role="alert">
            <div className="scramble-offer-text">
              <Zap size={18} />
              <span>
                <strong>Under 60s left!</strong> Switch to 2D Time Scramble to tap moves directly?
              </span>
            </div>
            <div className="btn-row">
              <button
                type="button"
                className="btn btn-purple btn-sm"
                onClick={controller.enterTimeScramble}
              >
                Enable Scramble
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={controller.dismissTimeScrambleOffer}
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        {/* ==================== GLANCEABLE STATE BANNER ==================== */}
        {snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' && snapshot.pendingOpponent && (
          <div className="state-banner banner-amber" role="status" aria-live="polite">
            <div className="banner-eyebrow">
              <span>PLACE OPPONENT&apos;S PIECE ON YOUR BOARD</span>
              <span className="banner-timer">
                Repeat in {Math.ceil(controller.repeatCountdownMs / 1000)}s
              </span>
            </div>
            <div className="banner-headline">
              Opponent played:{' '}
              <span className="move-callout">
                {snapshot.pendingOpponent.move.from} → {snapshot.pendingOpponent.move.to}
              </span>{' '}
              <span className="san-callout">({snapshot.pendingOpponent.move.san})</span>
            </div>
            <div className="banner-sub">
              Outgoing moves are locked until the camera verifies{' '}
              <strong>{snapshot.pendingOpponent.move.san}</strong> on the board.
            </div>
            <div className="banner-actions">
              <button
                type="button"
                className="btn btn-amber-solid"
                onClick={controller.repeatOpponentAnnouncement}
              >
                <Volume2 size={16} /> Repeat
              </button>
              <button
                type="button"
                className="btn btn-outline-light"
                onClick={controller.confirmOpponentPlacedManually}
              >
                <CheckCircle2 size={16} /> I Placed It
              </button>
            </div>
          </div>
        )}

        {snapshot.phase === 'YOUR_TURN' && (
          <div className="state-banner banner-emerald" role="status" aria-live="polite">
            <div className="banner-eyebrow">
              <span>YOUR TURN</span>
              <span className={`stillness-badge ${isHandDetected ? 'hand' : 'still'}`}>
                {isHandDetected ? (
                  <>
                    <Hand size={13} /> Hand in Frame
                  </>
                ) : (
                  <>
                    <Check size={13} /> Board Still
                  </>
                )}
              </span>
            </div>
            <div className="banner-headline">
              {snapshot.candidateMove
                ? `Detecting ${snapshot.candidateMove.san} (${snapshot.candidateMove.from} → ${snapshot.candidateMove.to})...`
                : 'Your Turn — Make move on board'}
            </div>
            {snapshot.stabilityProgress > 0 && (
              <div className="banner-progress-wrap">
                <div className="progress-track">
                  <div
                    className="progress-fill fill-emerald"
                    style={{ width: `${Math.round(snapshot.stabilityProgress * 100)}%` }}
                  />
                </div>
              </div>
            )}
          </div>
        )}

        {snapshot.phase === 'PENDING_SEND' && snapshot.pendingOutgoing && (
          <div className="state-banner banner-cyan" role="status" aria-live="assertive">
            <div className="banner-eyebrow">
              <span>
                {snapshot.pendingOutgoing.pausedByHand
                  ? 'COUNTDOWN PAUSED — HAND DETECTED'
                  : 'PHYSICAL UNDO WINDOW'}
              </span>
              <span className="banner-timer">
                {(snapshot.pendingOutgoing.remainingUndoMs / 1000).toFixed(1)}s
              </span>
            </div>
            <div className="banner-headline">
              Sending <span className="move-callout">{snapshot.pendingOutgoing.move.san}</span>...
              move piece back to cancel
            </div>
            <div className="banner-progress-wrap">
              <div className="progress-track">
                <div
                  className="progress-fill fill-amber"
                  style={{ width: `${undoPercent}%` }}
                />
              </div>
            </div>
            <div className="banner-actions">
              <button
                type="button"
                className="btn btn-rose"
                onClick={controller.cancelPendingSend}
              >
                <Undo2 size={16} /> Cancel Send
              </button>
            </div>
          </div>
        )}

        {snapshot.phase === 'MISMATCH_RECOVERY' && (
          <div className="state-banner banner-rose" role="alert" aria-live="assertive">
            <div className="banner-eyebrow">
              <span>
                <AlertTriangle size={14} /> BOARD MISMATCH — OUTGOING LOCKED
              </span>
              {snapshot.mismatch?.isPartialCastle && (
                <span className="pill pill-amber">Finish Castling</span>
              )}
            </div>
            <div className="banner-headline">
              {snapshot.mismatch?.hint ?? 'Board does not match expected position'}
            </div>
            {snapshot.pendingOpponent && (
              <div className="banner-sub">
                Expected:{' '}
                <strong>
                  {snapshot.pendingOpponent.move.from} → {snapshot.pendingOpponent.move.to} (
                  {snapshot.pendingOpponent.move.san})
                </strong>
                {snapshot.mismatch?.wrongSquares.length ? (
                  <> · Check: {snapshot.mismatch.wrongSquares.join(', ')}</>
                ) : null}
              </div>
            )}
            <div className="banner-actions">
              {controller.cameraActive && !isSimulated && (
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={controller.aiVisionBusy !== null}
                  onClick={() => void controller.aiResyncBoard({ alsoRecalibrate: true })}
                >
                  <Sparkles size={16} />{' '}
                  {controller.aiVisionBusy ? 'AI Checking...' : 'AI Re-sync Board'}
                </button>
              )}
              <button
                type="button"
                className="btn btn-outline-light"
                onClick={controller.confirmOpponentPlacedManually}
              >
                <CheckCircle2 size={16} /> I Fixed It / Resync
              </button>
              {snapshot.pendingOpponent && (
                <button
                  type="button"
                  className="btn btn-ghost-light"
                  onClick={controller.repeatOpponentAnnouncement}
                >
                  <Volume2 size={16} /> Repeat Move
                </button>
              )}
            </div>
          </div>
        )}

        {snapshot.phase === 'TIME_SCRAMBLE' && (
          <div className="state-banner banner-purple" role="status">
            <div className="banner-eyebrow">
              <span>
                <Zap size={14} /> TIME SCRAMBLE MODE
              </span>
              <span>CV LOCK BYPASSED</span>
            </div>
            <div className="banner-headline">
              {currentTurn === snapshot.playerColor
                ? 'Your Turn — Tap moves directly on the 2D board'
                : 'Waiting for opponent reply...'}
            </div>
            <div className="banner-actions">
              <button
                type="button"
                className="btn btn-outline-light"
                onClick={controller.exitTimeScramble}
              >
                <Camera size={15} /> Return to Camera Tracking
              </button>
            </div>
          </div>
        )}

        {snapshot.phase === 'WAITING_OPPONENT_ONLINE' && (
          <div className="state-banner banner-indigo" role="status">
            <div className="banner-eyebrow">
              <span>OPPONENT THINKING</span>
              <span>{controller.platformId === 'maia3' ? 'LOCAL MAIA-3' : 'LICHESS'}</span>
            </div>
            <div className="banner-headline">
              Waiting for {snapshot.opponentName ?? 'Opponent'}...
            </div>
          </div>
        )}

        {snapshot.phase === 'GAME_OVER' && (
          <div className="state-banner banner-neutral" role="status">
            <div className="banner-eyebrow">
              <span>GAME OVER</span>
              <span>{snapshot.status?.toUpperCase()}</span>
            </div>
            <div className="banner-headline">
              {snapshot.winner === snapshot.playerColor
                ? 'Victory!'
                : snapshot.winner
                  ? 'Opponent Won'
                  : 'Game Drawn / Ended'}
            </div>
            <div className="banner-actions">
              <button
                type="button"
                className="btn btn-primary"
                onClick={controller.resetGame}
              >
                <RotateCcw size={15} /> New Game
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void handleCopyPgn()}
              >
                <Copy size={15} /> {copiedPgn ? 'Copied PGN!' : 'Copy PGN'}
              </button>
            </div>
          </div>
        )}

        {snapshot.phase === 'IDLE' && (
          <div className="state-banner banner-neutral">
            <div className="banner-eyebrow">
              <span>HANDS-FREE OTB COMPANION</span>
              <span>{isSimulated ? 'SIMULATOR DRY-RUN READY' : 'CAMERA MODE'}</span>
            </div>
            <div className="banner-headline">
              Start a Maia-3 or Lichess game below to begin tracking
            </div>
            <div className="banner-sub">
              {isSimulated
                ? 'Simulated Camera is active — try the full voice callout, verification, mismatch, and 1.5s undo loop with zero hardware!'
                : 'Point your camera at the board and align the 4 corners in Camera & Calibrate.'}
            </div>
            {!isSimulated && (
              <div className="banner-actions">
                <button type="button" className="btn btn-secondary" onClick={onGoToCalibrate}>
                  <Camera size={15} /> Calibrate Camera
                </button>
              </div>
            )}
          </div>
        )}

        {/* ==================== CLOCKS & 2D BOARD ==================== */}
        <div className="board-stage">
          {/* Opponent Clock Strip */}
          <div className={`clock-strip ${opponentTurnActive ? 'is-active' : ''}`}>
            <div className="player-meta">
              <span className={`color-dot ${playerIsWhite ? 'dot-black' : 'dot-white'}`} />
              <div>
                <strong>{snapshot.opponentName ?? 'Opponent'}</strong>
                {snapshot.opponentRating && (
                  <span className="rating-tag">{snapshot.opponentRating}</span>
                )}
              </div>
            </div>
            <div
              className={`clock-readout ${
                opponentClockMs !== null && opponentClockMs < 60_000 ? 'low-time' : ''
              }`}
            >
              <Clock size={14} />
              <span>{formatClockMs(opponentClockMs)}</span>
            </div>
          </div>

          {/* Maia-3 Live Win-Probability Bar */}
          {controller.platformId === 'maia3' && controller.maiaEval && (
            <div className="maia-eval-card">
              <div className="maia-eval-header">
                <span className="maia-eval-title">
                  <Sparkles size={13} /> Maia-3 Win Probability
                </span>
                <span className="mono-sm">
                  W {Math.round(controller.maiaEval.whiteWinProb * 100)}% · D{' '}
                  {Math.round(controller.maiaEval.drawProb * 100)}%
                </span>
              </div>
              <div className="eval-bar-track" aria-label="Maia-3 win probability bar">
                <div
                  className="eval-bar-white"
                  style={{ width: `${Math.round(controller.maiaEval.whiteWinProb * 100)}%` }}
                />
              </div>
              {controller.maiaTopMoves.length > 0 && (
                <div className="maia-top-moves">
                  {controller.maiaTopMoves.slice(0, 3).map((m) => (
                    <span key={m.uci} className="pill-sm">
                      {m.san} {(m.probability * 100).toFixed(0)}%
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 2D Chessboard */}
          <ChessBoard2D
            fen={snapshot.currentFen}
            orientation={boardOrientation}
            interactive={canTapBoard}
            legalMoves={controller.legalMoves}
            onMoveUci={handleBoardMoveUci}
            arrow={activeArrow}
            lastMove={lastMove}
            pendingMove={pendingMoveSquares}
            mismatchSquares={snapshot.mismatch?.wrongSquares}
            interactionHint={
              snapshot.phase === 'TIME_SCRAMBLE'
                ? 'Time Scramble active: tap a piece and destination square to send immediately.'
                : isSimulated && canTapBoard
                  ? 'Simulator Dry-Run: tap board squares (or pick a move in the dock) to simulate moving a physical piece.'
                  : undefined
            }
          />

          {/* Local Player Clock Strip */}
          <div className={`clock-strip ${playerTurnActive ? 'is-active' : ''}`}>
            <div className="player-meta">
              <span className={`color-dot ${playerIsWhite ? 'dot-white' : 'dot-black'}`} />
              <div>
                <strong>You ({playerIsWhite ? 'White' : 'Black'})</strong>
                {snapshot.lastObservation && (
                  <span className="telemetry-tag">
                    {snapshot.lastObservation.latencyMs.toFixed(0)}ms ·{' '}
                    {Math.round(snapshot.lastObservation.confidence * 100)}% conf
                  </span>
                )}
              </div>
            </div>
            <div
              className={`clock-readout ${
                playerClockMs !== null && playerClockMs < 60_000 ? 'low-time' : ''
              }`}
            >
              <Clock size={14} />
              <span>{formatClockMs(playerClockMs)}</span>
            </div>
          </div>

          {/* Active Game Quick Actions */}
          {isGameActive && (
            <div className="game-action-bar">
              {controller.cameraActive && !isSimulated && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={controller.aiVisionBusy !== null}
                  onClick={() => void controller.aiResyncBoard({ alsoRecalibrate: true })}
                >
                  <Sparkles size={14} />{' '}
                  {controller.aiVisionBusy ? 'AI Syncing...' : 'AI Re-sync'}
                </button>
              )}
              {controller.aiVisionSettings.periodicIntervalSec > 0 &&
                controller.cameraActive &&
                !isSimulated && (
                  <span className="pill-sm">
                    Auto-Sync {controller.aiVisionSettings.periodicIntervalSec}s ·{' '}
                    {controller.aiVisionCallCount}
                  </span>
                )}
              {snapshot.phase !== 'TIME_SCRAMBLE' ? (
                <button
                  type="button"
                  className="btn btn-purple-outline btn-sm"
                  onClick={controller.enterTimeScramble}
                >
                  <Zap size={14} /> Time Scramble
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={controller.exitTimeScramble}
                >
                  <Camera size={14} /> Resume Cam
                </button>
              )}
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => void controller.offerDraw()}
              >
                <Handshake size={14} /> Draw
              </button>
              {snapshot.moveHistory.length < 2 ? (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => void controller.abortGame()}
                >
                  <RotateCcw size={14} /> Abort
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn-rose-outline btn-sm"
                  onClick={() => void controller.resignGame()}
                >
                  <Flag size={14} /> Resign
                </button>
              )}
            </div>
          )}

          {/* AI Vision Sync Feedback Strip */}
          {controller.aiVisionError && (
            <div className="inline-alert alert-rose">
              <span>{controller.aiVisionError}</span>
              <button
                type="button"
                className="icon-btn"
                onClick={controller.clearAiVisionError}
                aria-label="Dismiss AI vision error"
              >
                <X size={14} />
              </button>
            </div>
          )}

          {controller.aiVisionLastResult &&
            controller.aiVisionLastResult.mode !== 'calibrate' &&
            controller.aiVisionLastResult.hint && (
              <div
                className={`inline-alert ${
                  controller.aiVisionLastResult.syncKind === 'mismatch'
                    ? 'alert-amber'
                    : 'alert-emerald'
                }`}
              >
                <div>
                  <strong>
                    AI Sync ({Math.round(controller.aiVisionLastResult.confidence * 100)}% ·{' '}
                    {controller.aiVisionLastResult.latencyMs}ms):
                  </strong>{' '}
                  {controller.aiVisionLastResult.hint}
                </div>
                {controller.aiVisionLastResult.syncKind === 'matched_legal_move' &&
                  controller.aiVisionLastResult.matchedLegalMove &&
                  snapshot.phase === 'YOUR_TURN' && (
                    <button
                      type="button"
                      className="btn btn-emerald btn-sm"
                      onClick={() =>
                        controller.submitManualBoardMove(
                          controller.aiVisionLastResult!.matchedLegalMove!.uci
                        )
                      }
                    >
                      Apply {controller.aiVisionLastResult.matchedLegalMove.san}
                    </button>
                  )}
              </div>
            )}
        </div>

        {/* ==================== SIMULATED CAMERA DRY-RUN DOCK ==================== */}
        {isSimulated && (
          <section className="panel sim-dock">
            <div className="panel-header">
              <div className="panel-title-row">
                <Sparkles size={16} className="text-cyan" />
                <h3>Simulated Camera Dry-Run Dock</h3>
              </div>
              <span className="pill pill-cyan">Zero Hardware</span>
            </div>

            <p className="muted-sm">
              Inject synthetic physical board states to test the full ~1s settle → 1.5s undo →
              opponent voice callout → placement verification → mismatch recovery loop.
            </p>

            {/* Legal Move Picker */}
            <div className="input-row">
              <select
                className="select-input"
                aria-label="Choose a legal move to simulate"
                value={effectiveSimUci}
                onChange={(e) => setSelectedSimUci(e.target.value)}
                disabled={controller.legalMoves.length === 0 || !isGameActive}
              >
                {controller.legalMoves.length === 0 ? (
                  <option value="">No legal moves</option>
                ) : (
                  controller.legalMoves.map((m) => (
                    <option key={m.uci} value={m.uci}>
                      {m.san} ({m.from} → {m.to})
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                className="btn btn-emerald"
                disabled={
                  !isGameActive ||
                  !effectiveSimUci ||
                  snapshot.phase !== 'YOUR_TURN'
                }
                onClick={() => controller.simInjectPlayerMove(effectiveSimUci)}
              >
                Make Physical Move
              </button>
            </div>

            <div className="sim-btn-grid">
              <button
                type="button"
                className="btn btn-emerald-outline btn-sm"
                disabled={!snapshot.pendingOpponent}
                onClick={controller.simPlaceOpponentCorrectly}
              >
                <CheckCircle2 size={14} /> Place Opponent Move Correctly
              </button>

              <button
                type="button"
                className="btn btn-rose-outline btn-sm"
                disabled={!snapshot.pendingOpponent}
                onClick={controller.simPlaceOpponentWrongSquare}
              >
                <ShieldAlert size={14} /> Place Opponent on WRONG Square
              </button>

              <button
                type="button"
                className="btn btn-amber-outline btn-sm"
                disabled={!isGameActive}
                onClick={controller.simHalfCompleteCastling}
              >
                Half-Complete Castling
              </button>

              <button
                type="button"
                className={`btn btn-sm ${
                  controller.simHandPresent ? 'btn-amber-solid' : 'btn-secondary'
                }`}
                onClick={() => controller.simToggleHand(!controller.simHandPresent)}
              >
                <Hand size={14} />{' '}
                {controller.simHandPresent ? 'Remove Hand from Frame' : 'Hold Hand in Frame'}
              </button>

              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!isGameActive}
                onClick={controller.simUndoToReference}
              >
                <Undo2 size={14} /> Put Piece Back (Undo)
              </button>

              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={controller.simSyncPhysicalToLogical}
              >
                <RotateCcw size={14} /> Reset Sim Board
              </button>
            </div>

            <div className="sim-fen-strip">
              <span>
                Physical ≠ Logical:{' '}
                <strong>
                  {controller.simPhysicalFen.split(' ')[0] === snapshot.currentFen.split(' ')[0]
                    ? 'Synced'
                    : 'Changed (awaiting CV)'}
                </strong>
              </span>
              <span>Hand: {controller.simHandPresent ? 'Occluding' : 'Clear'}</span>
            </div>
          </section>
        )}
      </div>

      {/* ==================== RIGHT / SECONDARY COLUMN ==================== */}
      <div className="play-secondary-col">
        <SetupPanel controller={controller} defaultOpen={!isGameActive} />

        {/* Live Audio Caption Feed */}
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title-row">
              <Volume2 size={16} />
              <h3>Live Audio Captions</h3>
            </div>
            {controller.audioLog.length > 0 && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={controller.clearAudioLog}
              >
                Clear
              </button>
            )}
          </div>

          <div className="caption-feed" role="log" aria-live="polite">
            {controller.audioLog.length === 0 ? (
              <div className="empty-state">
                Voice callouts and chimes will appear here as live captions (even when muted).
              </div>
            ) : (
              [...controller.audioLog].reverse().slice(0, 12).map((entry) => (
                <div
                  key={entry.id}
                  className={`caption-item cue-${entry.priority}`}
                >
                  <div className="caption-top">
                    <span className="cue-type">{entry.cueType.replace(/_/g, ' ')}</span>
                    <span className="caption-time">
                      {new Date(entry.timestamp).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                        second: '2-digit',
                      })}
                    </span>
                  </div>
                  <div className="caption-text">{entry.text}</div>
                </div>
              ))
            )}
          </div>
        </section>

        {/* Move History & Copyable PGN */}
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title-row">
              <h3>Move History ({snapshot.moveHistory.length} ply)</h3>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              disabled={snapshot.moveHistory.length === 0}
              onClick={() => void handleCopyPgn()}
            >
              <Copy size={14} /> {copiedPgn ? 'Copied!' : 'Copy PGN'}
            </button>
          </div>

          {movePairs.length === 0 ? (
            <div className="empty-state">No moves played yet.</div>
          ) : (
            <div className="move-history-list">
              {movePairs.map((pair) => (
                <div key={pair.num} className="move-pair-row">
                  <span className="move-num">{pair.num}.</span>
                  <span className="move-san">{pair.white ?? ''}</span>
                  <span className="move-san">{pair.black ?? ''}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
