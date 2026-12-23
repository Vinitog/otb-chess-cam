import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  HelpCircle,
  Sliders,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { useOtbGameController } from './ui/useOtbGameController.ts';
import { PlayView } from './ui/PlayView.tsx';
import { CvLabView } from './ui/CvLabView.tsx';
import { SettingsModal } from './ui/SettingsModal.tsx';
import {
  WelcomeModal,
  hasSeenWelcomeIntro,
  markWelcomeIntroSeen,
} from './ui/WelcomeModal.tsx';
import { DEFAULT_BOARD_THEME, isBoardTheme, type BoardTheme } from './ui/boardThemes.ts';
import { Breaker } from './ui/art/Breaker.tsx';
import { Ocean } from './ui/art/Ocean.tsx';
import { ArtDefs } from './ui/art/pieces.tsx';
import { Wordmark } from './ui/art/scenes.tsx';
import { MAIA3_ELO_MAX, MAIA3_ELO_MIN } from './platform/maia3.ts';
import { BackNavigationController, type BackLayer } from './ui/backNavigation.ts';

const BOARD_THEME_STORAGE_KEY = 'overboard_board_theme_v1';

/** Online games have no bot rating to set the depth; they are played in open water. */
const ONLINE_DEPTH = 0.36;

function loadSavedBoardTheme(): BoardTheme {
  if (typeof window === 'undefined') return DEFAULT_BOARD_THEME;
  try {
    const raw = window.localStorage?.getItem(BOARD_THEME_STORAGE_KEY);
    if (isBoardTheme(raw)) return raw;
  } catch {
    // Ignore storage access errors
  }
  return DEFAULT_BOARD_THEME;
}

export function App() {
  const controller = useOtbGameController();
  const [welcomeOpen, setWelcomeOpen] = useState<boolean>(() => !hasSeenWelcomeIntro());
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [showCvLab, setShowCvLab] = useState<boolean>(false);
  const [boardTheme, setBoardThemeState] = useState<BoardTheme>(() => loadSavedBoardTheme());

  const handleCloseWelcome = useCallback(() => {
    markWelcomeIntroSeen();
    setWelcomeOpen(false);
  }, []);

  const { audioUnlocked, unlockAudio } = controller;
  const handleWelcomeUserDismiss = useCallback(() => {
    markWelcomeIntroSeen();
    if (!audioUnlocked) {
      void unlockAudio();
    }
  }, [audioUnlocked, unlockAudio]);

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
  const welcomeOpenRef = useRef<boolean>(welcomeOpen);
  showCvLabRef.current = showCvLab;
  settingsOpenRef.current = settingsOpen;
  welcomeOpenRef.current = welcomeOpen;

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
    if (welcomeOpenRef.current) {
      layers.push({ id: 'welcome', onBack: handleCloseWelcome });
    }
    nav.syncLayers(layers);
  }, [handleCloseWelcome]);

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
  }, [showCvLab, settingsOpen, welcomeOpen, syncAllBackLayers]);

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
  const depth =
    controller.platformId === 'maia3'
      ? (controller.maiaSettings.maiaElo - MAIA3_ELO_MIN) / (MAIA3_ELO_MAX - MAIA3_ELO_MIN)
      : ONLINE_DEPTH;
  const statusSubtext = isInGame
    ? controller.snapshot.opponentName
      ? `vs ${controller.snapshot.opponentName}`
      : 'Live match'
    : controller.isBoardCalibrated
      ? 'Board locked'
      : controller.cameraActive
        ? 'Camera ready'
        : 'Online chess on your real board';

  return (
    <div className={`app-shell app-shell-clean theme-${boardTheme}`}>
      <ArtDefs />
      <Ocean depth={depth} still={isInGame || controller.cameraActive} />
      <Breaker active={isInGame} />

      {/* ==================== STREAMLINED TOP BAR ==================== */}
      <header className="top-bar">
        <div className="brand-group">
          <div className="brand-copy">
            <Wordmark as="h1" />
            <span className="brand-sub">{statusSubtext}</span>
          </div>
        </div>

        <div className="top-controls">
          <button
            type="button"
            className="top-pill-btn top-pill-icon"
            onClick={() => setWelcomeOpen(true)}
            aria-label="How Overboard works"
            title="How Overboard works"
          >
            <HelpCircle size={16} />
          </button>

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
        onOpenCvLab={() => setShowCvLab(true)}
      />

      {/* ==================== FIRST-OPEN WELCOME GUIDE ==================== */}
      <WelcomeModal
        open={welcomeOpen}
        onClose={handleCloseWelcome}
        onUserDismiss={handleWelcomeUserDismiss}
        ctaLabel={isInGame || controller.isBoardCalibrated ? 'Got it' : 'Set up my board'}
      />
    </div>
  );
}

export default App;
