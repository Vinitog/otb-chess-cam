import type { VlmLocalSignals, VlmMode } from '../../cv/index.ts';

import type { ControllerCtx } from './context.ts';
import type { VisionAnswerDisposition, VisionInvocationLogEntry } from './types.ts';

/**
 * One log entry per cloud vision call, written once the app has DECIDED what to do with the answer.
 *
 * Set `disposition` at each decision and call `flush()` from `finally`, so early returns, stale
 * answers and failures are all logged, and always exactly once.
 */
export interface VisionCallLog {
  disposition: VisionAnswerDisposition;
  answered(answer: {
    latencyMs: number;
    outcome: VisionInvocationLogEntry['outcome'];
    model?: string;
    details?: string;
  }): void;
  /** Append why the answer was or was not used, e.g. `rejected=destination_empty_neural`. */
  note(text: string): void;
  /** Record an exception: an unanswered call becomes an error, an answered one keeps its outcome. */
  failed(err: unknown): void;
  flush(): void;
}

export function startVisionCallLog(
  ctx: Pick<ControllerCtx, 'recordVisionInvocation' | 'stateMachineRef'>,
  call: { mode: VlmMode; triggerReason: string; localSignals?: VlmLocalSignals }
): VisionCallLog {
  const startedAtMs = Date.now();
  const phaseNow = () => ctx.stateMachineRef.current?.getSnapshot().phase;
  const requestPhase = phaseNow();
  let answer: Partial<VisionInvocationLogEntry> | null = null;
  let errorDetails = 'proxy_error';
  let flushed = false;

  return {
    disposition: 'failed',
    answered(result) {
      this.disposition = 'no_action';
      answer = { ...result, timestamp: Date.now(), phase: phaseNow() };
    },
    note(text) {
      if (answer) answer.details = answer.details ? `${answer.details} ${text}` : text;
    },
    failed(err) {
      this.disposition = 'failed';
      if (err instanceof Error) errorDetails = err.message.slice(0, 80);
    },
    flush() {
      if (flushed) return;
      flushed = true;
      ctx.recordVisionInvocation({
        timestamp: Date.now(),
        source: 'cloud_vlm',
        ...call,
        latencyMs: Date.now() - startedAtMs,
        outcome: 'error',
        details: answer ? undefined : errorDetails,
        phase: phaseNow(),
        ...answer,
        requestPhase,
        disposition: this.disposition,
      });
    },
  };
}
