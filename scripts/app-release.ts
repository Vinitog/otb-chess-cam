/**
 * Works out the release id baked into the bundle, e.g. `0.1.0+69a6f8c1d2e3`, so client logs
 * can be matched to the commit that produced them.
 */
import { execFileSync } from 'node:child_process';

/** `clientLog` truncates `appVersion` to 32 characters, so the commit is shortened to fit. */
const SHORT_SHA_LENGTH = 12;

export interface CommitInfo {
  sha: string;
  dirty: boolean;
}

export function formatRelease(version: string, commit: CommitInfo | null): string {
  const sha = commit?.sha.trim().toLowerCase() ?? '';
  if (!/^[0-9a-f]{12,64}$/.test(sha)) return `${version}+local`;
  return `${version}+${sha.slice(0, SHORT_SHA_LENGTH)}${commit?.dirty ? '-dirty' : ''}`;
}

/** `APP_COMMIT_SHA` wins (set by CI); otherwise ask git. Null when neither is available. */
export function readCommit(
  cwd: string,
  env: Record<string, string | undefined> = process.env
): CommitInfo | null {
  const fromEnv = env.APP_COMMIT_SHA?.trim();
  if (fromEnv) return { sha: fromEnv, dirty: false };
  try {
    const git = (...args: string[]) =>
      execFileSync('git', args, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    return {
      sha: git('rev-parse', 'HEAD'),
      dirty: git('status', '--porcelain', '--untracked-files=no') !== '',
    };
  } catch {
    return null;
  }
}
