import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  Sliders,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { useOtbGameController } from './ui/useOtbGameController.ts';
import { PlayView } from './ui/PlayView.tsx';
import { CvLabView } from './ui/CvLabView.tsx';
import { SettingsModal } from './ui/SettingsModal.tsx';
import type { BoardTheme } from './ui/ChessBoard2D.tsx';
import { BackNavigationController, type BackLayer } from './ui/backNavigation.ts';

const BOARD_THEME_STORAGE_KEY = 'overboard_board_theme_v1';

function loadSavedBoardTheme(): BoardTheme {
  if (typeof window === 'undefined') return 'green';
  try {
    const raw = window.localStorage?.getItem(BOARD_THEME_STORAGE_KEY);
    if (raw === 'green' || raw === 'walnut' || raw === 'slate') {
      return raw;
    }
  } catch {
    // Ignore storage access errors
  }
  return 'green';
}

export function App() {
  const controller = useOtbGameController();
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [showCvLab, setShowCvLab] = useState<boolean>(false);
  const [showMaiaEval, setShowMaiaEval] = useState<boolean>(false);
  const [boardTheme, setBoardThemeState] = useState<BoardTheme>(() => loadSavedBoardTheme());

  const handleSelectBoardTheme = useCallback((next: BoardTheme) => {
    setBoardThemeState(next);
    if (typeof window === 'undefined') return;
    try {
      window.localStorage?.setItem(BOARD_THEME_STORAGE_KEY, next);
    } catch {
      // Ignore storage quota or private-mode errors
    }
  }, []);

  const backNavRef = useRef<BackNavigationController | null>(null);
  const playLayersRef = useRef<readonly BackLayer[]>([]);
  const showCvLabRef = useRef<boolean>(showCvLab);
  const settingsOpenRef = useRef<boolean>(settingsOpen);
  showCvLabRef.current = showCvLab;
  settingsOpenRef.current = settingsOpen;

  const syncAllBackLayers = useCallback(() => {
    const nav = backNavRef.current;
    if (!nav) return;
    // PlayView is unmounted while CV Lab is active, so avoid retaining stale closures beneath cv-lab
    const layers: BackLayer[] = showCvLabRef.current
      ? [{ id: 'cv-lab', onBack: () => setShowCvLab(false) }]
      : [...playLayersRef.current];
    if (settingsOpenRef.current) {
      layers.push({ id: 'settings', onBack: () => setSettingsOpen(false) });
    }
    nav.syncLayers(layers);
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.history) return;
    const nav = new BackNavigationController(window.history, window);
    nav.attach();
    backNavRef.current = nav;
    syncAllBackLayers();
    return () => {
      nav.detach();
      if (backNavRef.current === nav) {
        backNavRef.current = null;
      }
    };
  }, [syncAllBackLayers]);

  useEffect(() => {
    syncAllBackLayers();
  }, [showCvLab, settingsOpen, syncAllBackLayers]);

  const registerPlayBackLayers = useCallback(
    (layers: readonly BackLayer[]) => {
      playLayersRef.current = layers;
      syncAllBackLayers();
    },
    [syncAllBackLayers]
  );

  const handleAudioTopButton = () => {
    if (!controller.audioUnlocked) {
      void controller.unlockAudio();
    }
    controller.updateAudioSettings({ muted: !controller.audioSettings.muted });
  };

  const isInGame = controller.snapshot.phase !== 'IDLE';
  const statusSubtext = isInGame
    ? controller.snapshot.opponentName
      ? `vs ${controller.snapshot.opponentName}`
      : 'Live Match'
    : controller.engineId === 'simulated'
      ? 'Simulator Mode'
      : controller.isBoardCalibrated
        ? 'Board Locked'
        : controller.cameraActive
          ? 'Camera Ready'
          : 'Over-the-Board Chess';

  return (
    <div className={`app-shell app-shell-clean theme-${boardTheme}`}>
      {/* ==================== STREAMLINED TOP BAR ==================== */}
      <header className="top-bar">
        <div className="brand-group">
          <span className="brand-mark" aria-hidden="true">
            ♞
          </span>
          <div className="brand-copy">
            <h1>Overboard</h1>
            <span className="brand-sub">{statusSubtext}</span>
          </div>
        </div>

        <div className="top-controls">
          <button
            type="button"
            className={`top-pill-btn ${controller.audioSettings.muted ? 'is-muted' : 'is-on'}`}
            onClick={handleAudioTopButton}
            aria-label={controller.audioSettings.muted ? 'Unmute audio' : 'Mute audio'}
            aria-pressed={!controller.audioSettings.muted}
            title={controller.audioSettings.muted ? 'Unmute Audio' : 'Mute Audio'}
          >
            {controller.audioSettings.muted ? <VolumeX size={16} /> : <Volume2 size={16} />}
            <span className="hide-xs">
              {controller.audioSettings.muted ? 'Muted' : 'Voice'}
            </span>
          </button>

          <button
            type="button"
            className="top-pill-btn"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open settings"
            title="Settings"
          >
            <Sliders size={16} />
            <span className="hide-xs">Settings</span>
          </button>
        </div>
      </header>

      {/* ==================== SINGLE MAIN WORKSPACE ==================== */}
      <main className="main-container">
        {showCvLab ? (
          <div className="stack-md">
            <div className="row-between">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowCvLab(false)}
              >
                <ArrowLeft size={15} /> Back to Game
              </button>
              <span className="pill">Developer CV Lab</span>
            </div>
            <CvLabView controller={controller} />
          </div>
        ) : (
          <PlayView
            controller={controller}
            showMaiaEval={showMaiaEval}
            boardTheme={boardTheme}
            onBackLayersChange={registerPlayBackLayers}
          />
        )}
      </main>

      {/* ==================== SETTINGS DRAWER / MODAL ==================== */}
      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        controller={controller}
        boardTheme={boardTheme}
        onSelectBoardTheme={handleSelectBoardTheme}
        showMaiaEval={showMaiaEval}
        onToggleMaiaEval={setShowMaiaEval}
        onOpenCvLab={() => setShowCvLab(true)}
      />
    </div>
  );
}

export default App;
