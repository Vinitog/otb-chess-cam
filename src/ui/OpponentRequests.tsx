import { useEffect, useState } from 'react';
import { CheckCircle2, Handshake, Undo2, UserX, X } from 'lucide-react';
import type { OtbGameController } from './useOtbGameController.ts';

/** Whole seconds until `targetMs`, re-rendered once a second. */
function useSecondsUntil(targetMs: number | null): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (targetMs === null) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [targetMs]);
  return targetMs === null ? null : Math.max(0, Math.ceil((targetMs - now) / 1000));
}

/** Everything an online opponent can ask of the player, plus the "they left" countdown. */
export function OpponentRequests({ controller }: { controller: OtbGameController }) {
  const { opponentStatus } = controller;
  const name = controller.snapshot.opponentName ?? 'Your opponent';
  const claimInSec = useSecondsUntil(opponentStatus.gone?.claimAtMs ?? null);

  return (
    <>
      {opponentStatus.offersDraw && (
        <div className="request-card banner-enter" role="alert">
          <span className="request-icon">
            <Handshake size={20} />
          </span>
          <strong className="request-text">{name} offers a draw</strong>
          <div className="request-actions">
            <button
              type="button"
              className="btn btn-emerald"
              onClick={() => void controller.respondToDraw(true)}
            >
              Accept Draw
            </button>
            <button
              type="button"
              className="btn btn-outline-light"
              onClick={() => void controller.respondToDraw(false)}
            >
              Play On
            </button>
          </div>
        </div>
      )}

      {opponentStatus.requestsTakeback && (
        <div className="request-card banner-enter" role="alert">
          <span className="request-icon">
            <Undo2 size={20} />
          </span>
          <strong className="request-text">{name} asks to take back a move</strong>
          <div className="request-actions">
            <button
              type="button"
              className="btn btn-emerald"
              onClick={() => void controller.respondToTakeback(true)}
            >
              Allow
            </button>
            <button
              type="button"
              className="btn btn-outline-light"
              onClick={() => void controller.respondToTakeback(false)}
            >
              Decline
            </button>
          </div>
        </div>
      )}

      {opponentStatus.gone && (
        <div className="request-card banner-enter">
          <span className="request-icon">
            <UserX size={20} />
          </span>
          <div className="request-text">
            <strong>{name} left the game</strong>
            <span className="muted-sm">
              {claimInSec === null
                ? 'They may still come back.'
                : claimInSec > 0
                  ? `You can claim the win in ${claimInSec}s if they stay away.`
                  : 'You can claim the win now.'}
            </span>
          </div>
          {claimInSec === 0 && (
            <div className="request-actions">
              <button
                type="button"
                className="btn btn-emerald"
                onClick={() => void controller.claimVictory()}
              >
                <CheckCircle2 size={16} /> Claim Victory
              </button>
            </div>
          )}
        </div>
      )}
    </>
  );
}

const NOTICE_MS = 4200;

/** Short feedback line at the bottom of the screen; leaves by itself. */
export function NoticeToast({ controller }: { controller: OtbGameController }) {
  const { gameNotice, clearGameNotice } = controller;
  const id = gameNotice?.id ?? null;
  useEffect(() => {
    if (id === null) return;
    const timer = setTimeout(clearGameNotice, NOTICE_MS);
    return () => clearTimeout(timer);
    // The controller recreates the callback on each render; only a new notice restarts the timer
  }, [id]);
  if (!gameNotice) return null;
  return (
    <div key={gameNotice.id} className="notice-toast" role="status">
      <span>{gameNotice.text}</span>
      <button type="button" className="icon-btn" onClick={clearGameNotice} aria-label="Dismiss">
        <X size={14} />
      </button>
    </div>
  );
}
