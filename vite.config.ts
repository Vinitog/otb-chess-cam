import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import { readFileSync } from 'node:fs';
import { formatRelease, readCommit } from './scripts/app-release.ts';

const devHost = process.env.VITE_HOST || '127.0.0.1';

const { version } = JSON.parse(readFileSync(new URL('./package.json', import.meta.url), 'utf8')) as {
  version: string;
};

export default defineConfig(({ command }) => ({
  define: {
    // Only a build is tied to a commit; the dev server and tests report `<version>+local`.
    __APP_RELEASE__: JSON.stringify(
      formatRelease(version, command === 'build' ? readCommit(process.cwd()) : null)
    ),
  },
  plugins: [react()],
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@litertjs/core'],
  },
  server: {
    host: devHost,
    port: 5173,
    headers: {
      // Enables SharedArrayBuffer for multi-threaded WASM (ONNX Runtime Web / Stockfish)
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
    proxy: {
      '/api/vision/debug': {
        target: 'http://127.0.0.1:5001/otb-chess-cam/us-central1/visionDebug',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/vision\/debug/, ''),
      },
      '/api/vision': {
        target: 'http://127.0.0.1:5001/otb-chess-cam/us-central1/visionProxy',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/vision/, ''),
      },
    },
  },
  preview: {
    host: devHost,
    port: 4173,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  test: {
    globals: true,
    environment: 'node',
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx'],
  },
}));
