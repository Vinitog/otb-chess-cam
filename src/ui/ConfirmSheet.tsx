import type { ReactNode } from 'react';
import { AlertTriangle, X } from 'lucide-react';

export interface ConfirmSheetProps {
  title: string;
  children: ReactNode;
  confirmLabel: string;
  cancelLabel: string;
  onConfirm: () => void;
  onCancel: () => void;
}

/** Bottom sheet that guards an action which cannot be undone. The safe choice has focus. */
export function ConfirmSheet({
  title,
  children,
  confirmLabel,
  cancelLabel,
  onConfirm,
  onCancel,
}: ConfirmSheetProps) {
  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={(e) => {
        if (e.target === e.currentTarget) onCancel();
      }}
    >
      <div className="modal-sheet">
        <div className="modal-header">
          <div className="panel-title-row">
            <AlertTriangle size={16} className="text-amber" />
            <h3>{title}</h3>
          </div>
          <button type="button" className="icon-btn" onClick={onCancel} aria-label="Close">
            <X size={18} />
          </button>
        </div>
        <div className="modal-body stack-md">
          <p className="muted-sm">{children}</p>
          <div className="confirm-actions">
            <button type="button" className="btn btn-secondary btn-lg" autoFocus onClick={onCancel}>
              {cancelLabel}
            </button>
            <button type="button" className="btn btn-rose btn-lg" onClick={onConfirm}>
              {confirmLabel}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
