import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Cpu,
  FlaskConical,
  Image as ImageIcon,
  Play,
  RefreshCw,
  Server,
  Sliders,
  Sparkles,
  Square,
  Upload,
} from 'lucide-react';
import type {
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  FrameEvaluation,
} from '../types/index.ts';
import { LegalMoveTracker, STARTING_FEN } from '../core/legalMoveTracker.ts';
import {
  ClassicalDiffEngine,
  NeuralWasmEngine,
  RemotePythonEngine,
  type NeuralDownloadProgress,
  type RemoteServerEngineId,
} from '../cv/index.ts';
import {
  DEFAULT_BOARD_CORNERS,
  SYNTHETIC_TEST_PRESETS,
  extractSquareHeatmap,
  renderSyntheticChessboardFrame,
  syncEngineOrientationAndCorners,
  type ExtractedHeatmap,
} from './cameraUtils.ts';
import type { OtbGameController } from './useOtbGameController.ts';

interface CvLabViewProps {
  controller: OtbGameController;
}

type LabInputMode = 'synthetic' | 'camera' | 'upload';
type BenchmarkEngineKey = 'classical' | 'neural' | 'remote';

interface EngineBenchmarkResult {
  key: BenchmarkEngineKey;
  title: string;
  running: boolean;
  error: string | null;
  observation: BoardObservation | null;
  heatmap: ExtractedHeatmap | null;
  evaluation: FrameEvaluation | null;
  womSkipPercent: number | null;
  neuralProgress?: NeuralDownloadProgress | null;
}

export function CvLabView({ controller }: CvLabViewProps) {
  const [inputMode, setInputMode] = useState<LabInputMode>('synthetic');
  const [presetId, setPresetId] = useState<string>('e2e4');
  const [tilt, setTilt] = useState<number>(0.06);
  const [brightnessShift, setBrightnessShift] = useState<number>(0);
  const [simHand, setSimHand] = useState<boolean>(false);

  const [enabledEngines, setEnabledEngines] = useState<Record<BenchmarkEngineKey, boolean>>({
    classical: true,
    neural: false,
    remote: false,
  });
  const [remoteWsUrl, setRemoteWsUrl] = useState<string>(controller.remoteSettings.wsUrl);
  const [remoteSubEngine, setRemoteSubEngine] = useState<RemoteServerEngineId>(
    controller.remoteSettings.serverEngine
  );
  // Keep latest controller in a ref so 85-150ms controller re-renders never starve Auto-Run interval
  const controllerRef = useRef<OtbGameController>(controller);
  controllerRef.current = controller;

  const [autoBenchmark, setAutoBenchmark] = useState<boolean>(false);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const inFlightBenchmarkRef = useRef<boolean>(false);

  // Uploaded media state (stored as state URL so <video src={...}> binds reliably on first upload)
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [uploadedIsVideo, setUploadedIsVideo] = useState<boolean>(false);
  const [uploadedMediaUrl, setUploadedMediaUrl] = useState<string | null>(null);
  const uploadedMediaUrlRef = useRef<string | null>(null);
  const uploadedImgRef = useRef<HTMLImageElement | null>(null);
  const uploadedVideoRef = useRef<HTMLVideoElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cameraRefImageDataRef = useRef<ImageData | null>(null);
  const uploadedRefImageDataRef = useRef<ImageData | null>(null);

  // Persistent dedicated lab engine instances so benchmarking does not disturb Play mode
  const classicalRef = useRef<ClassicalDiffEngine | null>(null);
  const neuralRef = useRef<NeuralWasmEngine | null>(null);
  const remoteRef = useRef<RemotePythonEngine | null>(null);

  const [results, setResults] = useState<Record<BenchmarkEngineKey, EngineBenchmarkResult>>({
    classical: {
      key: 'classical',
      title: 'Classical Diff (0 MB)',
      running: false,
      error: null,
      observation: null,
      heatmap: null,
      evaluation: null,
      womSkipPercent: null,
    },
    neural: {
      key: 'neural',
      title: 'Neural WASM (MobileNetV4)',
      running: false,
      error: null,
      observation: null,
      heatmap: null,
      evaluation: null,
      womSkipPercent: null,
      neuralProgress: null,
    },
    remote: {
      key: 'remote',
      title: 'Remote Python Server',
      running: false,
      error: null,
      observation: null,
      heatmap: null,
      evaluation: null,
      womSkipPercent: null,
    },
  });

  const activePreset =
    SYNTHETIC_TEST_PRESETS.find((p) => p.id === presetId) ?? SYNTHETIC_TEST_PRESETS[1];

  // Clean up dedicated lab engines and blob URLs on unmount (safe across React StrictMode remounts)
  useEffect(() => {
    return () => {
      classicalRef.current?.dispose();
      classicalRef.current = null;
      void neuralRef.current?.dispose();
      neuralRef.current = null;
      remoteRef.current?.dispose();
      remoteRef.current = null;
      if (uploadedMediaUrlRef.current) {
        URL.revokeObjectURL(uploadedMediaUrlRef.current);
        uploadedMediaUrlRef.current = null;
      }
    };
  }, []);

  // Render preview canvas whenever synthetic settings change
  useEffect(() => {
    if (inputMode !== 'synthetic') return;
    const canvas = previewCanvasRef.current;
    if (!canvas) return;
    const { imageData } = renderSyntheticChessboardFrame(activePreset.testFen, {
      width: 320,
      height: 320,
      tilt,
      brightnessShift,
      withHand: simHand,
    });
    canvas.width = imageData.width;
    canvas.height = imageData.height;
    const ctx = canvas.getContext('2d');
    ctx?.putImageData(imageData, 0, 0);
  }, [inputMode, activePreset, tilt, brightnessShift, simHand]);

  // Grab active frame + reference frame + corners + orientation + reference FEN for the selected input mode
  const resolveLabInput = useCallback((): {
    testFrame: ImageData;
    refFrame: ImageData | null;
    corners: BoardCorners;
    orientation: BoardOrientation;
    refFen: string;
  } | null => {
    if (inputMode === 'synthetic') {
      const refRes = renderSyntheticChessboardFrame(activePreset.referenceFen, {
        width: 320,
        height: 320,
        tilt,
        brightnessShift: 0,
        withHand: false,
      });
      const testRes = renderSyntheticChessboardFrame(activePreset.testFen, {
        width: 320,
        height: 320,
        tilt,
        brightnessShift,
        withHand: simHand,
      });
      return {
        testFrame: testRes.imageData,
        refFrame: refRes.imageData,
        corners: testRes.corners,
        orientation: 'white',
        refFen: activePreset.referenceFen,
      };
    }

    if (inputMode === 'camera') {
      const ctrl = controllerRef.current;
      const img = ctrl.captureCurrentFrameImageData();
      if (!img) return null;
      const canvas = previewCanvasRef.current;
      if (canvas) {
        canvas.width = img.width;
        canvas.height = img.height;
        canvas.getContext('2d')?.putImageData(img, 0, 0);
      }
      return {
        testFrame: img,
        refFrame: cameraRefImageDataRef.current,
        corners: ctrl.corners,
        orientation: ctrl.boardOrientation,
        refFen: ctrl.snapshot.currentFen || STARTING_FEN,
      };
    }

    // Uploaded image or video frame
    const canvas = previewCanvasRef.current;
    if (!canvas) return null;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;

    if (uploadedIsVideo && uploadedVideoRef.current && uploadedVideoRef.current.readyState >= 2) {
      const vid = uploadedVideoRef.current;
      const scale = Math.min(1, 640 / Math.max(vid.videoWidth, vid.videoHeight));
      canvas.width = Math.max(1, Math.round(vid.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(vid.videoHeight * scale));
      ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
    } else if (!uploadedIsVideo && uploadedImgRef.current) {
      const img = uploadedImgRef.current;
      const scale = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
      canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    }

    if (canvas.width <= 0 || canvas.height <= 0) return null;
    const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    return {
      testFrame: frame,
      refFrame: uploadedRefImageDataRef.current,
      corners: controllerRef.current.corners ?? DEFAULT_BOARD_CORNERS,
      orientation: 'white',
      refFen: STARTING_FEN,
    };
  }, [inputMode, activePreset, tilt, brightnessShift, simHand, uploadedIsVideo]);

  const runBenchmarkOnce = useCallback(async () => {
    if (inFlightBenchmarkRef.current) return;
    const input = resolveLabInput();
    if (!input) return;

    inFlightBenchmarkRef.current = true;
    setIsRunning(true);
    const activeKeys = (['classical', 'neural', 'remote'] as const).filter(
      (k) => enabledEngines[k]
    );

    const tasks = activeKeys.map(async (key) => {
      setResults((prev) => ({
        ...prev,
        [key]: { ...prev[key], running: true, error: null },
      }));

      try {
        let obs: BoardObservation;
        let womSkipPercent: number | null = null;
        let neuralProg: NeuralDownloadProgress | null = null;

        const now = Date.now();
        const frameCtx = {
          timestamp: now,
          fen: input.refFen,
          playerColor: (input.orientation === 'black' ? 'b' : 'w') as 'w' | 'b',
          corners: input.corners,
          captureReference: false,
        };

        if (key === 'classical') {
          if (!classicalRef.current) {
            classicalRef.current = new ClassicalDiffEngine({
              corners: input.corners,
              orientation: input.orientation,
            });
            await classicalRef.current.init();
          }
          const eng = classicalRef.current;
          syncEngineOrientationAndCorners(eng, input.corners, input.orientation);
          if (input.refFrame) {
            eng.setReferenceFrame(input.refFrame, input.refFen);
          } else if (!eng.hasReferenceFrame()) {
            eng.setReferenceFrame(input.testFrame, input.refFen);
          }
          obs = await eng.processFrame(input.testFrame, frameCtx);
          womSkipPercent = eng.getWakeOnMotionStats().skipPercent;
        } else if (key === 'neural') {
          if (!neuralRef.current) {
            neuralRef.current = new NeuralWasmEngine({
              orientation: input.orientation,
              corners: input.corners,
              onProgress: (p) => {
                setResults((prev) => ({
                  ...prev,
                  neural: { ...prev.neural, neuralProgress: p },
                }));
              },
            });
          }
          const eng = neuralRef.current;
          syncEngineOrientationAndCorners(eng, input.corners, input.orientation);
          if (!eng.isReady()) {
            await eng.init();
          }
          obs = await eng.processFrame(input.testFrame, frameCtx);
          const tel = eng.getTelemetry();
          womSkipPercent = tel.wakeOnMotion.skipPercent;
          neuralProg = tel.loadProgress;
        } else {
          if (!remoteRef.current) {
            remoteRef.current = new RemotePythonEngine({
              wsUrl: remoteWsUrl,
              serverEngine: remoteSubEngine,
              orientation: 'white',
              corners: input.corners,
              includeDebugOverlay: true,
            });
          }
          const eng = remoteRef.current;
          eng.setServerEngine(remoteSubEngine);
          syncEngineOrientationAndCorners(eng, input.corners, input.orientation);
          eng.setIncludeDebugOverlay(true);
          if (!eng.isReady()) {
            await eng.init();
          }
          if (input.refFrame) {
            eng.setReferenceFrame(input.refFrame, input.refFen);
          }
          obs = await eng.processFrame(input.testFrame, frameCtx);
        }

        // Score top legal move candidates via LegalMoveTracker
        const tracker = new LegalMoveTracker(input.refFen);
        const evaluation = tracker.evaluateFrame(obs);
        const heatmap = extractSquareHeatmap(obs);

        setResults((prev) => ({
          ...prev,
          [key]: {
            ...prev[key],
            running: false,
            error: null,
            observation: obs,
            heatmap,
            evaluation,
            womSkipPercent,
            neuralProgress: neuralProg ?? prev[key].neuralProgress,
          },
        }));
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setResults((prev) => ({
          ...prev,
          [key]: {
            ...prev[key],
            running: false,
            error: msg,
          },
        }));
      }
    });

    try {
      await Promise.allSettled(tasks);
    } finally {
      inFlightBenchmarkRef.current = false;
      setIsRunning(false);
    }
  }, [resolveLabInput, enabledEngines, remoteWsUrl, remoteSubEngine]);

  const runBenchmarkRef = useRef(runBenchmarkOnce);
  runBenchmarkRef.current = runBenchmarkOnce;

  // Auto-run benchmark interval (depends solely on autoBenchmark so controller ticks never reset it)
  useEffect(() => {
    if (!autoBenchmark) return;
    const id = window.setInterval(() => {
      if (!inFlightBenchmarkRef.current) {
        void runBenchmarkRef.current();
      }
    }, 650);
    return () => window.clearInterval(id);
  }, [autoBenchmark]);

  // Auto-play newly uploaded video once the <video> element mounts with its blob URL
  useEffect(() => {
    if (!uploadedIsVideo || !uploadedMediaUrl) return;
    const vid = uploadedVideoRef.current;
    if (!vid) return;
    void vid.play().catch(() => {
      // Autoplay may require user interaction via native video controls
    });
  }, [uploadedIsVideo, uploadedMediaUrl]);

  const handleFileUpload = (file: File | null) => {
    if (!file) return;
    if (uploadedMediaUrlRef.current) {
      URL.revokeObjectURL(uploadedMediaUrlRef.current);
      uploadedMediaUrlRef.current = null;
    }

    setUploadedFileName(file.name);
    const url = URL.createObjectURL(file);
    uploadedMediaUrlRef.current = url;
    setUploadedMediaUrl(url);

    if (file.type.startsWith('video/')) {
      uploadedImgRef.current = null;
      setUploadedIsVideo(true);
    } else {
      setUploadedIsVideo(false);
      const img = new Image();
      img.onload = () => {
        uploadedImgRef.current = img;
        const canvas = previewCanvasRef.current;
        if (canvas) {
          const scale = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
          canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
          canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
          canvas.getContext('2d')?.drawImage(img, 0, 0, canvas.width, canvas.height);
        }
      };
      img.src = url;
    }
  };

  const handleSetCurrentAsReference = () => {
    const input = resolveLabInput();
    if (!input) return;
    if (inputMode === 'camera') {
      cameraRefImageDataRef.current = input.testFrame;
    } else {
      uploadedRefImageDataRef.current = input.testFrame;
    }
    classicalRef.current?.setReferenceFrame(input.testFrame, input.refFen);
  };

  const toggleEngine = (key: BenchmarkEngineKey) => {
    setEnabledEngines((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const enabledList = (['classical', 'neural', 'remote'] as const).filter(
    (k) => enabledEngines[k]
  );

  return (
    <div className="cvlab-layout">
      {/* ==================== INPUT & CONTROLS ==================== */}
      <section className="panel stack-md">
        <div className="panel-header">
          <div className="panel-title-row">
            <FlaskConical size={16} className="text-purple" />
            <h3>CV Lab — Side-by-Side Engine Workbench</h3>
          </div>
          <div className="btn-row">
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={isRunning || enabledList.length === 0}
              onClick={() => void runBenchmarkOnce()}
            >
              <Play size={14} /> {isRunning ? 'Running...' : 'Run Benchmark'}
            </button>
            <button
              type="button"
              className={`btn btn-sm ${autoBenchmark ? 'btn-amber-solid' : 'btn-secondary'}`}
              disabled={enabledList.length === 0}
              onClick={() => setAutoBenchmark((v) => !v)}
            >
              {autoBenchmark ? <Square size={13} /> : <RefreshCw size={13} />}
              {autoBenchmark ? 'Stop Live' : 'Auto-Run'}
            </button>
          </div>
        </div>

        {/* Input Source Tabs */}
        <div className="segmented-tabs">
          <button
            type="button"
            className={`seg-tab ${inputMode === 'synthetic' ? 'active' : ''}`}
            onClick={() => setInputMode('synthetic')}
          >
            <Sparkles size={14} /> Synthetic Generator
          </button>
          <button
            type="button"
            className={`seg-tab ${inputMode === 'camera' ? 'active' : ''}`}
            onClick={() => setInputMode('camera')}
          >
            <Camera size={14} /> Live Camera
          </button>
          <button
            type="button"
            className={`seg-tab ${inputMode === 'upload' ? 'active' : ''}`}
            onClick={() => setInputMode('upload')}
          >
            <Upload size={14} /> Photo / Video
          </button>
        </div>

        <div className="cvlab-source-grid">
          {/* Input Preview */}
          <div className="cvlab-preview-box">
            <canvas ref={previewCanvasRef} className="cvlab-preview-canvas" />
            {inputMode === 'upload' && uploadedIsVideo && uploadedMediaUrl && (
              <video
                ref={uploadedVideoRef}
                src={uploadedMediaUrl}
                className="cvlab-upload-video"
                controls
                muted
                playsInline
              />
            )}
            {inputMode === 'camera' && !controller.cameraActive && (
              <div className="cvlab-preview-empty">
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => void controller.startCamera()}
                >
                  <Camera size={14} /> Start Live Camera
                </button>
              </div>
            )}
          </div>

          {/* Source-Specific Controls */}
          <div className="stack-sm">
            {inputMode === 'synthetic' && (
              <>
                <div className="field-group">
                  <span className="field-label">Synthetic Board Scenario</span>
                  <div className="chip-row">
                    {SYNTHETIC_TEST_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className={`chip-btn ${presetId === p.id ? 'active' : ''}`}
                        onClick={() => setPresetId(p.id)}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                  <span className="muted-sm">{activePreset.description}</span>
                </div>

                <div className="slider-row">
                  <div className="slider-label-line">
                    <label htmlFor="lab-tilt">Perspective Keystone Tilt</label>
                    <span className="mono-badge">{Math.round(tilt * 100)}%</span>
                  </div>
                  <input
                    id="lab-tilt"
                    type="range"
                    min={0}
                    max={0.18}
                    step={0.01}
                    value={tilt}
                    onChange={(e) => setTilt(Number(e.target.value))}
                  />
                </div>

                <div className="slider-row">
                  <div className="slider-label-line">
                    <label htmlFor="lab-bright">Illumination / Brightness Shift</label>
                    <span className="mono-badge">
                      {brightnessShift > 0 ? `+${brightnessShift}` : brightnessShift}
                    </span>
                  </div>
                  <input
                    id="lab-bright"
                    type="range"
                    min={-45}
                    max={45}
                    step={5}
                    value={brightnessShift}
                    onChange={(e) => setBrightnessShift(Number(e.target.value))}
                  />
                </div>

                <label className="toggle-row">
                  <span>
                    <strong>Inject Hand Occlusion</strong>
                    <small>Tests Wake-on-Motion hand rejection</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={simHand}
                    onChange={(e) => setSimHand(e.target.checked)}
                  />
                </label>
              </>
            )}

            {inputMode === 'camera' && (
              <div className="stack-sm">
                <p className="muted-sm">
                  Captures live 720p frames using your calibrated corners from Camera &amp;
                  Calibrate. Set a clean board reference before moving a piece to compare engines.
                </p>
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleSetCurrentAsReference}
                    disabled={!controller.cameraActive}
                  >
                    Snapshot Reference Frame
                  </button>
                </div>
              </div>
            )}

            {inputMode === 'upload' && (
              <div className="stack-sm">
                <label className="upload-dropzone">
                  <ImageIcon size={18} />
                  <span>{uploadedFileName ?? 'Select a chessboard photo or video file'}</span>
                  <input
                    type="file"
                    accept="image/*,video/*"
                    onChange={(e) => handleFileUpload(e.target.files?.[0] ?? null)}
                  />
                </label>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleSetCurrentAsReference}
                >
                  Use Current Frame as Diff Reference
                </button>
              </div>
            )}

            {/* Engines to Benchmark Simultaneously */}
            <div className="subcard stack-xs">
              <div className="subcard-title">
                <Sliders size={14} /> Engines to Benchmark Simultaneously
              </div>
              <div className="chip-row">
                <button
                  type="button"
                  className={`chip-btn ${enabledEngines.classical ? 'active' : ''}`}
                  onClick={() => toggleEngine('classical')}
                >
                  <Cpu size={13} /> Classical Diff
                </button>
                <button
                  type="button"
                  className={`chip-btn ${enabledEngines.neural ? 'active' : ''}`}
                  onClick={() => toggleEngine('neural')}
                >
                  <Sparkles size={13} /> Neural WASM
                </button>
                <button
                  type="button"
                  className={`chip-btn ${enabledEngines.remote ? 'active' : ''}`}
                  onClick={() => toggleEngine('remote')}
                >
                  <Server size={13} /> Remote Python
                </button>
              </div>

              {enabledEngines.remote && (
                <div className="input-row">
                  <input
                    type="text"
                    className="text-input"
                    value={remoteWsUrl}
                    onChange={(e) => {
                      setRemoteWsUrl(e.target.value);
                      remoteRef.current?.dispose();
                      remoteRef.current = null;
                    }}
                    placeholder="ws://localhost:8765/ws/cv"
                  />
                  <select
                    className="select-input"
                    value={remoteSubEngine}
                    onChange={(e) =>
                      setRemoteSubEngine(e.target.value as RemoteServerEngineId)
                    }
                  >
                    <option value="classical_opencv">classical_opencv</option>
                    <option value="onnx_square_query">onnx_square_query</option>
                    <option value="yolo_stub">yolo_stub</option>
                  </select>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* ==================== SIDE-BY-SIDE TELEMETRY CARDS ==================== */}
      <div className="cvlab-cards-grid">
        {enabledList.map((key) => {
          const item = results[key];
          const obs = item.observation;
          const ev = item.evaluation;

          return (
            <section key={key} className="panel cvlab-card stack-sm">
              <div className="panel-header">
                <strong>{item.title}</strong>
                {item.running ? (
                  <span className="pill pill-cyan">Running...</span>
                ) : item.error ? (
                  <span className="pill pill-rose">Error</span>
                ) : obs ? (
                  <span className="pill pill-emerald">{obs.latencyMs.toFixed(1)} ms</span>
                ) : (
                  <span className="pill">Idle</span>
                )}
              </div>

              {item.error && <div className="inline-alert alert-rose">{item.error}</div>}

              {key === 'neural' && item.neuralProgress && item.neuralProgress.stage !== 'ready' && (
                <div className="stack-xs">
                  <div className="progress-meta-row">
                    <span className="muted-sm">{item.neuralProgress.message}</span>
                    <span className="mono-sm">{Math.round(item.neuralProgress.percent)}%</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill fill-cyan"
                      style={{ width: `${Math.min(100, item.neuralProgress.percent)}%` }}
                    />
                  </div>
                </div>
              )}

              {obs ? (
                <>
                  <div className="lab-kpi-grid">
                    <div className="metric-box">
                      <span className="metric-label">Latency</span>
                      <strong>{obs.latencyMs.toFixed(1)} ms</strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Confidence</span>
                      <strong>{Math.round(obs.confidence * 100)}%</strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Motion</span>
                      <strong>{obs.motionScore.toFixed(2)}</strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Hand / WoM Skip</span>
                      <strong>
                        {obs.isHandPresent
                          ? 'HAND'
                          : item.womSkipPercent !== null
                            ? `${item.womSkipPercent.toFixed(0)}%`
                            : 'Clear'}
                      </strong>
                    </div>
                  </div>

                  {/* Top Legal Move Candidates */}
                  <div className="subcard stack-xs">
                    <span className="field-label">
                      LegalMoveTracker Result ({ev?.kind ?? 'NO_DATA'})
                    </span>
                    {ev?.bestCandidate ? (
                      <div className="candidate-list">
                        <div className="candidate-row top">
                          <strong>
                            #1 {ev.bestCandidate.move.san} ({ev.bestCandidate.move.uci})
                          </strong>
                          <span className="mono-sm">
                            score {ev.bestCandidate.score.toFixed(2)} ·{' '}
                            {Math.round(ev.bestCandidate.confidence * 100)}%
                          </span>
                        </div>
                        {ev.secondBestCandidate && (
                          <div className="candidate-row">
                            <span>
                              #2 {ev.secondBestCandidate.move.san} (
                              {ev.secondBestCandidate.move.uci})
                            </span>
                            <span className="mono-sm">
                              score {ev.secondBestCandidate.score.toFixed(2)}
                            </span>
                          </div>
                        )}
                      </div>
                    ) : (
                      <span className="muted-sm">
                        {ev?.kind === 'STAY'
                          ? 'Board matches reference (no move detected).'
                          : ev?.kind === 'HAND_OCCLUDED'
                            ? 'Frame rejected due to hand occlusion.'
                            : 'No legal move candidate above threshold.'}
                      </span>
                    )}
                  </div>

                  {/* Mini 8x8 Heatmap */}
                  {item.heatmap && (
                    <div className="mini-heatmap-wrap">
                      <span className="field-label">
                        8×8 {item.heatmap.mode === 'diff' ? 'Diff' : 'Confidence'} Map
                      </span>
                      <div className="mini-heatmap-grid">
                        {item.heatmap.values.map((v, sq) => {
                          const bg =
                            item.heatmap?.mode === 'diff'
                              ? v >= 0.35
                                ? `rgba(245, 158, 11, ${0.35 + v * 0.65})`
                                : `rgba(16, 185, 129, ${0.08 + v * 0.2})`
                              : v >= 0.75
                                ? `rgba(16, 185, 129, ${0.3 + v * 0.45})`
                                : v >= 0.45
                                  ? `rgba(245, 158, 11, 0.55)`
                                  : `rgba(244, 63, 94, 0.7)`;
                          return <span key={sq} style={{ backgroundColor: bg }} />;
                        })}
                      </div>
                    </div>
                  )}

                  {/* Remote Python Server Debug Overlay Image */}
                  {obs.debugOverlayDataUrl && (
                    <div className="stack-xs">
                      <span className="field-label">Remote Python Debug Overlay</span>
                      <img
                        src={obs.debugOverlayDataUrl}
                        alt="Remote Python server debug overlay"
                        className="debug-overlay-img"
                      />
                    </div>
                  )}
                </>
              ) : (
                <div className="empty-state">
                  Click &quot;Run Benchmark&quot; to evaluate this engine on the active frame.
                </div>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
}
