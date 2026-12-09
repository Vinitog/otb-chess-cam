import { useState } from 'react';
import {
  Camera,
  FlaskConical,
  Play,
  Sun,
  SunDim,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { useOtbGameController } from './ui/useOtbGameController.ts';
import { PlayView } from './ui/PlayView.tsx';
import { CalibrateView } from './ui/CalibrateView.tsx';
import { CvLabView } from './ui/CvLabView.tsx';
import { getPhaseDisplay } from './ui/cameraUtils.ts';

type PrimaryTab = 'play' | 'calibrate' | 'cv-lab';

export function App() {
  const controller = useOtbGameController();
  const [activeTab, setActiveTab] = useState<PrimaryTab>('play');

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

  return (
    <div className="app-shell">
      {/* ==================== TOP BAR ==================== */}
      <header className="top-bar">
        <div className="brand-group">
          <span className="brand-mark" aria-hidden="true">
            ♞
          </span>
          <div className="brand-copy">
            <h1>OTB Chess Cam</h1>
            <span className="brand-sub">
              {controller.platformId === 'maia3' ? 'Maia-3 Local' : 'Lichess Board'} ·{' '}
              {controller.engineId}
            </span>
          </div>
        </div>

        {/* Desktop Inline Navigation */}
        <nav className="desktop-nav" aria-label="Primary sections">
          <button
            type="button"
            className={`nav-tab ${activeTab === 'play' ? 'active' : ''}`}
            onClick={() => setActiveTab('play')}
          >
            <Play size={15} /> Play
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'calibrate' ? 'active' : ''}`}
            onClick={() => setActiveTab('calibrate')}
          >
            <Camera size={15} /> Camera &amp; Calibrate
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'cv-lab' ? 'active' : ''}`}
            onClick={() => setActiveTab('cv-lab')}
          >
            <FlaskConical size={15} /> CV Lab
          </button>
        </nav>

        {/* Live Phase Badge + Audio Unlock/Mute + WakeLock */}
        <div className="top-controls">
          <span className={`phase-badge tone-${phaseInfo.tone}`} title={phaseInfo.label}>
            <span className="phase-dot" />
            {phaseInfo.shortLabel}
          </span>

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
                ? 'Tap to unlock Voice & Audio Chimes'
                : controller.audioSettings.muted
                  ? 'Unmute Audio'
                  : 'Mute Audio'
            }
          >
            {controller.audioSettings.muted ? <VolumeX size={16} /> : <Volume2 size={16} />}
            <span className="hide-xs">
              {!controller.audioUnlocked
                ? 'Unlock Audio'
                : controller.audioSettings.muted
                  ? 'Muted'
                  : 'Voice On'}
            </span>
          </button>

          <button
            type="button"
            className={`top-pill-btn ${controller.wakeLockActive ? 'is-on' : ''}`}
            onClick={() => void controller.toggleWakeLock()}
            disabled={!controller.wakeLockSupported}
            title={
              !controller.wakeLockSupported
                ? 'Screen Wake Lock not supported on this browser'
                : controller.wakeLockEnabled
                  ? 'Keep Screen Awake: Enabled'
                  : 'Keep Screen Awake: Off'
            }
          >
            {controller.wakeLockActive ? <Sun size={16} /> : <SunDim size={16} />}
            <span className="hide-xs">
              {controller.wakeLockActive ? 'Awake' : controller.wakeLockEnabled ? 'Wake' : 'Sleep'}
            </span>
          </button>
        </div>
      </header>

      {/* ==================== MAIN CONTENT ==================== */}
      <main className="main-container">
        {activeTab === 'play' && (
          <PlayView
            controller={controller}
            onGoToCalibrate={() => setActiveTab('calibrate')}
          />
        )}
        {activeTab === 'calibrate' && (
          <CalibrateView
            controller={controller}
            onDoneCalibrating={() => setActiveTab('play')}
          />
        )}
        {activeTab === 'cv-lab' && <CvLabView controller={controller} />}
      </main>

      {/* ==================== MOBILE BOTTOM TAB BAR ==================== */}
      <nav className="mobile-bottom-nav" aria-label="Mobile navigation">
        <button
          type="button"
          className={`mobile-nav-btn ${activeTab === 'play' ? 'active' : ''}`}
          onClick={() => setActiveTab('play')}
        >
          <Play size={18} />
          <span>Play</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-btn ${activeTab === 'calibrate' ? 'active' : ''}`}
          onClick={() => setActiveTab('calibrate')}
        >
          <Camera size={18} />
          <span>Calibrate</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-btn ${activeTab === 'cv-lab' ? 'active' : ''}`}
          onClick={() => setActiveTab('cv-lab')}
        >
          <FlaskConical size={18} />
          <span>CV Lab</span>
        </button>
      </nav>
    </div>
  );
}

export default App;
