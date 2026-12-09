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
import { getPhaseDisplay } from './ui/cameraUtils.ts';
import { BackNavigationController, type BackLayer } from './ui/backNavigation.ts';

export function App() {
  const controller = useOtbGameController();
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [showCvLab, setShowCvLab] = useState<boolean>(false);
  const [showMaiaEval, setShowMaiaEval] = useState<boolean>(false);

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

  const phaseInfo = getPhaseDisplay(controller.snapshot.phase);

  const handleAudioTopButton = () => {
    if (!controller.audioUnlocked) {
      void controller.unlockAudio();
      if (controller.audioSettings.muted) {
        controller.updateAudioSettings({ muted: false });
      }
      return;
    }
    controller.updateAudioSettings({ muted: !controller.audioSettings.muted });
  };

  const statusSubtext =
    controller.snapshot.phase !== 'IDLE'
      ? phaseInfo.label
      : controller.engineId === 'simulated'
        ? 'Simulator Mode'
        : controller.isBoardCalibrated
          ? 'Board Aligned'
          : controller.cameraActive
            ? 'Camera Ready'
            : 'Over-the-Board Companion';

  return (
    <div className="app-shell app-shell-clean">
      {/* ==================== STREAMLINED TOP BAR ==================== */}
      <header className="top-bar">
        <div className="brand-group">
          <span className="brand-mark" aria-hidden="true">
            ♞
          </span>
          <div className="brand-copy">
            <h1>OTB Chess Cam</h1>
            <span className="brand-sub">{statusSubtext}</span>
          </div>
        </div>

        <div className="top-controls">
          {controller.snapshot.phase !== 'IDLE' && (
            <span className={`phase-badge tone-${phaseInfo.tone}`} title={phaseInfo.label}>
              <span className="phase-dot" />
              {phaseInfo.shortLabel}
            </span>
          )}

          <button
            type="button"
            className={`top-pill-btn ${
              controller.audioSettings.muted
                ? 'is-muted'
                : controller.audioUnlocked
                  ? 'is-on'
                  : 'is-prompt'
            }`}
            onClick={handleAudioTopButton}
            title={
              !controller.audioUnlocked
                ? 'Enable Voice & Chimes'
                : controller.audioSettings.muted
                  ? 'Unmute Audio'
                  : 'Mute Audio'
            }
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
            onBackLayersChange={registerPlayBackLayers}
          />
        )}
      </main>

      {/* ==================== SETTINGS DRAWER / MODAL ==================== */}
      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        controller={controller}
        showMaiaEval={showMaiaEval}
        onToggleMaiaEval={setShowMaiaEval}
        onOpenCvLab={() => setShowCvLab(true)}
      />
    </div>
  );
}

export default App;
