/**
 * Hands-free Audio, TTS Voice Callout, and Web Audio Chime subsystem for OTB Chess Cam.
 */

export {
  SoundEffects,
  type GameEventSoundKind,
  type SoundEffectsOptions,
} from './soundEffects.ts';

export {
  expandPieceCodesInText,
  expandSquaresInText,
  formatCueAnnouncement,
  formatMismatchDiagnostics,
  formatMoveAnnouncement,
  formatSquareSpoken,
  inferGameEventSoundKind,
  type AnnouncementVerbosity,
  type FormatCueOptions,
} from './moveAnnouncer.ts';

export {
  AudioFeedbackManager,
  DEFAULT_AUDIO_SETTINGS,
  selectBestEnglishVoice,
  type AudioEventLogEntry,
  type AudioFeedbackManagerOptions,
  type AudioFeedbackSettings,
  type AudioLogListener,
  type SpeechDiagnostics,
  type SpeechErrorInfo,
  type SpeechSynthesisLike,
  type SpeechSynthesisUtteranceLike,
  type SpeechSynthesisVoiceLike,
  type UnlockResult,
} from './speechEngine.ts';
