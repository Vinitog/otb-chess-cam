import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

const devHost = process.env.VITE_HOST || '127.0.0.1';

export default defineConfig({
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
});
