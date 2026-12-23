import { useEffect, useId, useRef } from 'react';
import { BellRing, Camera, Volume2, X } from 'lucide-react';
import { RaftScene, Wordmark } from './art/scenes.tsx';

export const WELCOME_INTRO_STORAGE_KEY = 'overboard_intro_seen_v1';

export function hasSeenWelcomeIntro(storage?: Pick<Storage, 'getItem'> | null): boolean {
  const store = storage ?? (typeof window !== 'undefined' ? window.localStorage : null);
  if (!store) return false;
  try {
    return store.getItem(WELCOME_INTRO_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

export function markWelcomeIntroSeen(storage?: Pick<Storage, 'setItem'> | null): void {
  const store = storage ?? (typeof window !== 'undefined' ? window.localStorage : null);
  if (!store) return;
  try {
    store.setItem(WELCOME_INTRO_STORAGE_KEY, '1');
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export interface WelcomeModalProps {
  open: boolean;
  onClose: () => void;
  /** Optional hook called on explicit user dismissal (e.g. to unlock Web Audio on gesture). */
  onUserDismiss?: () => void;
  /** Label for the primary confirmation button. */
  ctaLabel?: string;
}

function isOutsideDialogRect(e: PointerEvent, dialog: HTMLDialogElement): boolean {
  const rect = dialog.getBoundingClientRect();
  return (
    e.clientX < rect.left ||
    e.clientX > rect.right ||
    e.clientY < rect.top ||
    e.clientY > rect.bottom
  );
}

export function WelcomeModal({
  open,
  onClose,
  onUserDismiss,
  ctaLabel = "Set up my board",
}: WelcomeModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closingProgrammaticallyRef = useRef<boolean>(false);
  const titleId = useId();
  const onCloseRef = useRef(onClose);
  const confirmRef = useRef<HTMLButtonElement | null>(null);
  const onUserDismissRef = useRef(onUserDismiss);
  onCloseRef.current = onClose;
  onUserDismissRef.current = onUserDismiss;

  // Sync controlled `open` prop with native top-layer showModal() / close()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      closingProgrammaticallyRef.current = false;
      if (!dialog.open && dialog.isConnected) {
        if (typeof dialog.showModal === 'function') {
          try {
            dialog.showModal();
            // showModal() focuses the first control, the close button; React drops `autofocus`
            confirmRef.current?.focus({ preventScroll: true });
          } catch {
            dialog.setAttribute('open', '');
          }
        } else {
          dialog.setAttribute('open', '');
        }
      }
    } else if (dialog.open) {
      if (typeof dialog.close === 'function') {
        closingProgrammaticallyRef.current = true;
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    }
  }, [open]);

  // Listen for native `close` events (Esc, back gesture, form submit, backdrop light-dismiss)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = '';
      if (closingProgrammaticallyRef.current) {
        closingProgrammaticallyRef.current = false;
        return;
      }
      onCloseRef.current();
    };

    dialog.addEventListener('close', handleClose);
    return () => {
      dialog.removeEventListener('close', handleClose);
    };
  }, []);

  // Light-dismiss fallback for browsers without native `<dialog closedby="any">` (e.g. Safari)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (
      typeof HTMLDialogElement !== 'undefined' &&
      'closedBy' in HTMLDialogElement.prototype
    ) {
      return;
    }

    let pressedOutside = false;
    const handlePointerDown = (e: PointerEvent) => {
      pressedOutside = isOutsideDialogRect(e, dialog);
    };
    const handlePointerCancel = () => {
      pressedOutside = false;
    };
    const handlePointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutsideDialogRect(e, dialog)) {
        pressedOutside = false;
        onUserDismissRef.current?.();
        if (typeof dialog.close === 'function') {
          dialog.close();
        } else {
          dialog.removeAttribute('open');
          onCloseRef.current();
        }
      } else {
        pressedOutside = false;
      }
    };

    dialog.addEventListener('pointerdown', handlePointerDown);
    dialog.addEventListener('pointercancel', handlePointerCancel);
    dialog.addEventListener('pointerup', handlePointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', handlePointerDown);
      dialog.removeEventListener('pointercancel', handlePointerCancel);
      dialog.removeEventListener('pointerup', handlePointerUp);
    };
  }, []);

  return (
    <dialog
      ref={dialogRef}
      className="welcome-dialog"
      aria-labelledby={titleId}
      {...({ closedby: 'any' } as Record<string, unknown>)}
    >
      <div className="welcome-dialog-inner">
        <div className="welcome-hero">
          <RaftScene />
          <form method="dialog">
            <button
              type="submit"
              value="close"
              className="icon-btn"
              aria-label="Close welcome guide"
              onClick={() => onUserDismissRef.current?.()}
            >
              <X size={20} />
            </button>
          </form>
        </div>

        <div className="welcome-title">
          <Wordmark as="h1" id={titleId} />
          <p>Play people on Lichess, or a human-like bot, on your real chessboard.</p>
        </div>

        <ol className="welcome-steps">
          <li className="welcome-step-item">
            <span className="welcome-step-icon is-buoy" aria-hidden="true">
              <Camera size={21} />
            </span>
            <div className="welcome-step-body">
              <strong>Frame all four corners</strong>
              <span>Prop your phone up facing the board, then turn on the camera.</span>
            </div>
          </li>

          <li className="welcome-step-item">
            <span className="welcome-step-icon is-emerald" aria-hidden="true">
              <Volume2 size={21} />
            </span>
            <div className="welcome-step-body">
              <strong>Play, and listen for the reply</strong>
              <span>
                Overboard sees your move and speaks your opponent&apos;s. Move their piece for them.
              </span>
            </div>
          </li>

          <li className="welcome-step-item">
            <span className="welcome-step-icon" aria-hidden="true">
              <BellRing size={21} />
            </span>
            <div className="welcome-step-body">
              <strong>Wait for the chime</strong>
              <span>
                After moving your opponent&apos;s piece, hold your own move until you hear
                the confirmation chime.
              </span>
            </div>
          </li>
        </ol>

        <p className="welcome-callout">
          <strong>Keep the phone and board still</strong> once locked. If either shifts, tap{' '}
          <strong>Camera</strong>, then <strong>Re-align board</strong> to recalibrate.
        </p>

        <form method="dialog" className="welcome-footer">
          <button
            type="submit"
            value="confirm"
            ref={confirmRef}
            className="btn btn-primary btn-lg full-width"
            onClick={() => onUserDismissRef.current?.()}
          >
            {ctaLabel}
          </button>
          <p className="welcome-footnote">
            Open this guide again from <strong>?</strong> at the top.
          </p>
        </form>
      </div>
    </dialog>
  );
}
