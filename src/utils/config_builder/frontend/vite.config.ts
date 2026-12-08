import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';
import { fileURLToPath, URL } from 'node:url';

// Port 5176 — analysis viewer 5173, mapper 5174, scaled point viewer 5175. Running them together needs
// disjoint ports; the Tauri shell honors this via tauri.conf.json devUrl.
export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5176,
    strictPort: false,
  },
});
