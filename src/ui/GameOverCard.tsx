import { useState, type ReactNode } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Copy,
  Crown,
  Download,
  ExternalLink,
  Flag,
  Handshake,
  Share2,
} from 'lucide-react';
import type { GameSyncSnapshot } from '../types/index.ts';
import { CHESS_COM_ANALYSIS_URL, type buildLichessOpenUrl } from './gameExport.ts';
import { describeGameResult } from './gameResult.ts';

export interface GameOverCardProps {
  snapshot: GameSyncSnapshot;
  openingName: string | null;
  lichessOpen: ReturnType<typeof buildLichessOpenUrl>;
  /** Which export action just finished ("pgn", "shared", …). */
  exportFlash: string | null;
  onShare: () => void;
  onCopyPgn: () => void;
  onDownloadPgn: () => void;
  onCopyGameId: () => void;
  /** Rematch / new setup buttons. */
  children: ReactNode;
}

const RESULT_ICONS = { win: Crown, loss: Flag, draw: Handshake, none: Flag } as const;

export function GameOverCard({
  snapshot,
  openingName,
  lichessOpen,
  exportFlash,
  onShare,
  onCopyPgn,
  onDownloadPgn,
  onCopyGameId,
  children,
}: GameOverCardProps) {
  const [showExport, setShowExport] = useState(false);
  const result = describeGameResult(snapshot);
  const Icon = RESULT_ICONS[result.outcome];
  const hasMoves = snapshot.moveHistory.length > 0;

  return (
    <div className={`game-over-card is-${result.outcome} banner-enter`}>
      <div className="game-over-hero">
        <span className="game-over-emblem" aria-hidden="true">
          <Icon size={30} strokeWidth={2.2} />
        </span>
        <div>
          <h2>{result.title}</h2>
          <p>{result.detail}</p>
        </div>
      </div>

      {hasMoves && (
        <ul className="game-over-facts">
          {openingName && <li className="is-opening">{openingName}</li>}
          {result.facts.map((fact) => (
            <li key={fact}>{fact}</li>
          ))}
        </ul>
      )}

      <div className="game-over-actions">{children}</div>

      {hasMoves && (
        <>
          <div className="game-over-secondary">
            <button type="button" className="btn btn-ghost btn-sm" onClick={onShare}>
              <Share2 size={14} />{' '}
              {exportFlash === 'shared'
                ? 'Shared!'
                : exportFlash === 'copied'
                  ? 'Copied to share!'
                  : 'Share'}
            </button>
            <a
              href={lichessOpen.url}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-ghost btn-sm"
              onClick={lichessOpen.needsPaste ? onCopyPgn : undefined}
              title={
                lichessOpen.needsPaste ? 'Copies the PGN, then paste it on Lichess' : undefined
              }
            >
              <ExternalLink size={14} /> Analyze
            </a>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              aria-expanded={showExport}
              onClick={() => setShowExport((v) => !v)}
            >
              Export {showExport ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            </button>
          </div>

          {lichessOpen.needsPaste && exportFlash === 'pgn' && (
            <p className="muted-sm" role="status">
              PGN copied. Paste it into the analysis page.
            </p>
          )}

          {showExport && (
            <div className="game-over-export">
              <button type="button" className="btn btn-ghost btn-sm" onClick={onCopyPgn}>
                <Copy size={14} />{' '}
                {exportFlash === 'pgn'
                  ? 'Copied PGN!'
                  : exportFlash === 'copy-failed'
                    ? 'Copy failed'
                    : 'Copy PGN'}
              </button>
              <button type="button" className="btn btn-ghost btn-sm" onClick={onDownloadPgn}>
                <Download size={14} /> {exportFlash === 'download' ? 'Saved!' : 'Download PGN'}
              </button>
              <a
                href={CHESS_COM_ANALYSIS_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-ghost btn-sm"
                onClick={onCopyPgn}
                title="Copies the PGN, then paste it into Chess.com analysis"
              >
                <ExternalLink size={14} /> Chess.com
              </a>
              {snapshot.gameId && (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={onCopyGameId}
                  title={snapshot.gameId}
                >
                  <Copy size={14} /> {exportFlash === 'id' ? 'Copied ID!' : 'Copy Game ID'}
                </button>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

const CONFETTI_GLYPHS = ['♟', '♞', '♝', '♜', '♛', ''] as const;
const CONFETTI_COLORS = ['#fbbf24', '#34d399', '#38bdf8', '#f472b6', '#c4b5fd'] as const;

/** One burst of paper and tiny chess pieces, then it is over. */
export function VictoryConfetti() {
  return (
    <div className="victory-confetti" aria-hidden="true">
      {Array.from({ length: 36 }, (_, i) => {
        const glyph = CONFETTI_GLYPHS[i % CONFETTI_GLYPHS.length];
        const color = CONFETTI_COLORS[(i * 3) % CONFETTI_COLORS.length];
        return (
          <span
            key={i}
            className={`confetti-piece ${glyph ? 'is-glyph' : ''}`}
            style={{
              left: `${(i * 37) % 100}%`,
              color,
              backgroundColor: glyph ? undefined : color,
              animationDuration: `${2.6 + (i % 5) * 0.45}s`,
              animationDelay: `${(i % 9) * 0.13}s`,
            }}
          >
            {glyph}
          </span>
        );
      })}
    </div>
  );
}
