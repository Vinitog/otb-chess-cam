import { useEffect, useRef } from 'react';
import {
  BookOpen,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
} from 'lucide-react';
import type { MoveDetail } from '../types/index.ts';

export interface MovesPanelProps {
  moves: readonly MoveDetail[];
  openingName: string | null;
  /** Number of half-moves shown on the board; null = the live position. */
  reviewPly: number | null;
  onReview: (ply: number | null) => void;
  /** Keep the step buttons on screen (after the game) rather than only while reviewing. */
  showControls: boolean;
  autoPlaying: boolean;
  onToggleAutoPlay: () => void;
}

/** Score sheet under the board: tap any move to look at that position. */
export function MovesPanel({
  moves,
  openingName,
  reviewPly,
  onReview,
  showControls,
  autoPlaying,
  onToggleAutoPlay,
}: MovesPanelProps) {
  const stripRef = useRef<HTMLDivElement | null>(null);
  const shownPly = reviewPly ?? moves.length;

  // Keep the shown move in view. Scroll the strip itself, never the page.
  useEffect(() => {
    const strip = stripRef.current;
    const chip = strip?.querySelector<HTMLElement>('[aria-current="true"]');
    if (!strip) return;
    strip.scrollLeft = chip ? chip.offsetLeft - strip.clientWidth / 2 + chip.offsetWidth / 2 : 0;
  }, [shownPly, moves.length]);

  const go = (ply: number) => {
    const next = Math.max(0, Math.min(moves.length, ply));
    onReview(next === moves.length ? null : next);
  };

  // A game continued from a position can begin with Black
  const blackStarts = moves[0]?.color === 'b';

  return (
    <div className="moves-panel">
      <div className="moves-panel-head">
        <span className="opening-name">
          {openingName ? (
            <>
              <BookOpen size={13} aria-hidden="true" /> {openingName}
            </>
          ) : (
            'Moves'
          )}
        </span>
        {reviewPly !== null && !showControls ? (
          <button type="button" className="btn btn-xs btn-primary" onClick={() => onReview(null)}>
            Back to Live
          </button>
        ) : (
          <span className="moves-count">
            {moves.length === 0
              ? ''
              : reviewPly !== null
                ? `${reviewPly} / ${moves.length}`
                : `Move ${Math.ceil((moves.length + (blackStarts ? 1 : 0)) / 2)}`}
          </span>
        )}
      </div>

      {moves.length === 0 ? (
        <span className="muted-sm">Moves appear here as you play.</span>
      ) : (
        <div className="moves-strip" ref={stripRef} role="group" aria-label="Moves">
          {moves.map((move, i) => {
            const offset = i + (blackStarts ? 1 : 0);
            const number = Math.floor(offset / 2) + 1;
            const isWhite = offset % 2 === 0;
            return (
              <button
                key={i}
                type="button"
                className={`move-chip ${shownPly === i + 1 ? 'is-current' : ''}`}
                aria-current={shownPly === i + 1}
                aria-label={`${number}${isWhite ? '.' : '…'} ${move.san}`}
                onClick={() => go(i + 1)}
              >
                {(isWhite || i === 0) && (
                  <span className="move-chip-num">
                    {number}
                    {isWhite ? '.' : '…'}
                  </span>
                )}
                {move.san}
              </button>
            );
          })}
        </div>
      )}

      {showControls && moves.length > 0 && (
        <div className="replay-controls" role="group" aria-label="Replay the game">
          <button
            type="button"
            className="icon-btn"
            onClick={() => go(0)}
            disabled={shownPly === 0}
            aria-label="First position"
          >
            <ChevronFirst size={20} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => go(shownPly - 1)}
            disabled={shownPly === 0}
            aria-label="Previous move"
          >
            <ChevronLeft size={22} />
          </button>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onToggleAutoPlay}>
            {autoPlaying ? <Pause size={14} /> : <Play size={14} />}{' '}
            {autoPlaying ? 'Pause' : 'Replay'}
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => go(shownPly + 1)}
            disabled={shownPly === moves.length}
            aria-label="Next move"
          >
            <ChevronRight size={22} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => go(moves.length)}
            disabled={shownPly === moves.length}
            aria-label="Final position"
          >
            <ChevronLast size={20} />
          </button>
        </div>
      )}
    </div>
  );
}
