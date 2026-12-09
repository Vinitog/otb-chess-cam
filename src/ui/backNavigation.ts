import { useEffect, useRef } from 'react';

export interface BackLayer {
  /** Stable identifier for this UI overlay/view layer. */
  id: string;
  /** Invoked when the browser/device Back button dismisses this layer. */
  onBack: () => void;
}

export interface HistoryLike {
  readonly state: unknown;
  pushState(data: unknown, unused: string, url?: string | URL | null): void;
  replaceState(data: unknown, unused: string, url?: string | URL | null): void;
  go(delta?: number): void;
}

export interface PopStateEventLike {
  readonly state: unknown;
}

export interface WindowPopStateLike {
  addEventListener(type: 'popstate', listener: (ev: PopStateEventLike) => void): void;
  removeEventListener(type: 'popstate', listener: (ev: PopStateEventLike) => void): void;
}

const DEPTH_KEY = '__otbNavDepth';

function readNavDepth(state: unknown): number {
  if (state && typeof state === 'object') {
    const val = (state as Record<string, unknown>)[DEPTH_KEY];
    if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
      return Math.floor(val);
    }
  }
  return 0;
}

function buildStateWithDepth(base: unknown, depth: number): Record<string, unknown> {
  const existing =
    base && typeof base === 'object' && !Array.isArray(base)
      ? (base as Record<string, unknown>)
      : {};
  return {
    ...existing,
    [DEPTH_KEY]: depth,
  };
}

/**
 * Pure, testable History API stack controller that maps mobile/browser Back presses
 * to an ordered stack of in-app UI layers (modals, drawers, camera alignment, active game)
 * without trapping the user on the Home screen or leaking stale history entries.
 */
export class BackNavigationController {
  private readonly history: HistoryLike;
  private readonly win: WindowPopStateLike;
  private layers: BackLayer[] = [];
  private historyDepth = 0;
  private pendingProgrammaticBackTarget: number | null = null;
  private programmaticBackTimer: ReturnType<typeof setTimeout> | null = null;
  private attached = false;

  constructor(history: HistoryLike, win: WindowPopStateLike) {
    this.history = history;
    this.win = win;
  }

  public getDepth(): number {
    return this.historyDepth;
  }

  public attach(): void {
    if (this.attached) return;
    this.attached = true;
    try {
      this.history.replaceState(buildStateWithDepth(this.history.state, 0), '');
    } catch {
      // Ignore restricted history API errors (e.g. opaque sandboxed origins)
    }
    this.historyDepth = 0;
    this.win.addEventListener('popstate', this.handlePopState);
  }

  public detach(): void {
    if (!this.attached) return;
    this.attached = false;
    this.win.removeEventListener('popstate', this.handlePopState);
    this.clearProgrammaticTimer();
    this.layers = [];
    this.pendingProgrammaticBackTarget = null;
  }

  private clearProgrammaticTimer(): void {
    if (this.programmaticBackTimer !== null) {
      clearTimeout(this.programmaticBackTimer);
      this.programmaticBackTimer = null;
    }
  }

  /**
   * Reconcile browser history depth with the current ordered list of active UI layers.
   * Bottom-most layer is index 0; top-most (dismissed first on Back) is last.
   */
  public syncLayers(nextLayers: readonly BackLayer[]): void {
    this.layers = nextLayers.slice();
    if (!this.attached) return;

    // Wait for any in-flight programmatic history.go(-delta) popstate before pushing/popping again
    if (this.pendingProgrammaticBackTarget !== null) {
      return;
    }

    const desiredDepth = this.layers.length;
    if (desiredDepth > this.historyDepth) {
      for (let d = this.historyDepth + 1; d <= desiredDepth; d++) {
        try {
          this.history.pushState(buildStateWithDepth(null, d), '');
        } catch {
          break;
        }
      }
      this.historyDepth = desiredDepth;
    } else if (desiredDepth < this.historyDepth) {
      const delta = desiredDepth - this.historyDepth;
      this.pendingProgrammaticBackTarget = desiredDepth;
      this.historyDepth = desiredDepth;
      this.clearProgrammaticTimer();
      try {
        this.history.go(delta);
        // Safety fallback in case the browser clamped history and never fires popstate
        this.programmaticBackTimer = setTimeout(() => {
          this.programmaticBackTimer = null;
          if (!this.attached || this.pendingProgrammaticBackTarget === null) return;
          this.pendingProgrammaticBackTarget = null;
          this.historyDepth = readNavDepth(this.history.state);
          if (this.layers.length !== this.historyDepth) {
            this.syncLayers(this.layers);
          }
        }, 350);
      } catch {
        this.pendingProgrammaticBackTarget = null;
      }
    }
  }

  private readonly handlePopState = (ev: PopStateEventLike): void => {
    const stateDepth = readNavDepth(ev.state);

    if (this.pendingProgrammaticBackTarget !== null) {
      this.clearProgrammaticTimer();
      this.pendingProgrammaticBackTarget = null;
      this.historyDepth = stateDepth;
      // Reconcile if layers changed again while history.go was in flight
      if (this.layers.length !== this.historyDepth) {
        this.syncLayers(this.layers);
      }
      return;
    }

    this.historyDepth = stateDepth;

    if (stateDepth < this.layers.length) {
      const toDismiss = this.layers.slice(stateDepth).reverse();
      this.layers = this.layers.slice(0, stateDepth);
      for (const layer of toDismiss) {
        layer.onBack();
      }
    } else if (stateDepth > this.layers.length) {
      // User pressed Forward into a closed layer -> gently snap back to actual layer depth
      this.syncLayers(this.layers);
    }
  };
}

/**
 * React hook that keeps `window.history` synchronized with an ordered stack of active UI layers
 * so pressing the browser/phone Back button cleanly unwinds modals, camera alignment, and views.
 */
export function useBackNavigation(layers: readonly BackLayer[]): void {
  const controllerRef = useRef<BackNavigationController | null>(null);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.history) return;
    const ctrl = new BackNavigationController(window.history, window);
    ctrl.attach();
    controllerRef.current = ctrl;
    return () => {
      ctrl.detach();
      if (controllerRef.current === ctrl) {
        controllerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    controllerRef.current?.syncLayers(layers);
  }, [layers]);
}
