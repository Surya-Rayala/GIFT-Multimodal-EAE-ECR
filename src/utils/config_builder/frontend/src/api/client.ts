// API client for the Python sidecar.
//
// Port resolution priority:
//   1. Tauri runtime  → invoke('get_sidecar_port')
//   2. window.__SIDECAR_PORT__ (Tauri eval injection)
//   3. import.meta.env.VITE_SIDECAR_PORT
//   4. 8765 default (matches manual sidecar smoke tests)

import type { OpenedConfig, Point, Preview, RoomFolderLookup, RoomPayload, Schema, VideoProbe } from '@/types/models';

let cachedPort: number | null = null;

function isTauri(): boolean {
  return (
    typeof window !== 'undefined' &&
    ('__TAURI_INTERNALS__' in window || '__TAURI__' in window)
  );
}

export async function initSidecarPort(): Promise<number> {
  if (cachedPort != null) return cachedPort;

  if (isTauri()) {
    try {
      const { invoke } = await import('@tauri-apps/api/core');
      const port = await invoke<number | null>('get_sidecar_port');
      if (typeof port === 'number' && port > 0) {
        cachedPort = port;
        return port;
      }
    } catch {
      // fall through
    }
  }

  if (typeof window !== 'undefined' && typeof window.__SIDECAR_PORT__ === 'number') {
    cachedPort = window.__SIDECAR_PORT__;
    return cachedPort;
  }

  const env = import.meta.env.VITE_SIDECAR_PORT;
  cachedPort = env ? Number(env) : 8765;
  return cachedPort;
}

export function sidecarBaseUrl(): string {
  const port = cachedPort ?? 8765;
  return `http://127.0.0.1:${port}`;
}

/** Error carrying the HTTP status and the sidecar's plain-text detail. */
export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, payload?: unknown): Promise<T> {
  const url = `${sidecarBaseUrl()}${path}`;
  const res = await fetch(url, payload === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = '';
    try {
      const body = await res.json();
      detail = typeof body?.detail === 'string' ? body.detail : JSON.stringify(body?.detail ?? body);
    } catch {
      detail = res.statusText;
    }
    throw new ApiError(res.status, detail || url);
  }
  return (await res.json()) as T;
}

export interface ConfigPayload {
  save_dir: string;
  filename: string;
  values: Record<string, unknown>;
  room: RoomPayload;
  kept: Record<string, unknown>;
  overwrite?: boolean;
}

export const getSchema = () => request<Schema>('/schema');
export const openConfig = (path: string) => request<OpenedConfig>('/open_config', { path });
export const previewConfig = (p: ConfigPayload) => request<Preview>('/preview_config', p);
export const saveConfig = (p: ConfigPayload) =>
  request<{ ok: boolean; path: string; room_files: string[] }>('/save_config', p);
export const roomFolder = (folder: string, name = '') => request<RoomFolderLookup>('/room_folder', { folder, name });
export const imageSize = (path: string) => request<{ path: string; width: number; height: number }>('/image_size', { path });
/** Markers drawn on a Map Markers image (*_markers.png); [] for other images. */
export const mapMarkers = (path: string) => request<{ path: string; points: Point[] }>('/map_markers', { path });
export const probeVideo = (path: string) => request<VideoProbe>(`/video_probe?path=${encodeURIComponent(path)}`);

export function imageUrl(absPath: string): string {
  return `${sidecarBaseUrl()}/image?path=${encodeURIComponent(absPath)}`;
}

export function videoFrameUrl(absPath: string, frame: number): string {
  const qs = new URLSearchParams({ path: absPath, frame: String(frame) });
  return `${sidecarBaseUrl()}/video_frame?${qs.toString()}`;
}

// ---- native pickers (Tauri dialog; plain browser falls back to a prompt) ----

export async function pickFile(name: string, extensions: string[]): Promise<string | null> {
  try {
    const dialog = await import('@tauri-apps/plugin-dialog');
    const picked = await dialog.open({ multiple: false, directory: false, filters: [{ name, extensions }] });
    return typeof picked === 'string' ? picked : null;
  } catch {
    return window.prompt(`${name} path:`) || null;
  }
}

export async function pickFolder(): Promise<string | null> {
  try {
    const dialog = await import('@tauri-apps/plugin-dialog');
    const picked = await dialog.open({ directory: true, multiple: false });
    return typeof picked === 'string' ? picked : null;
  } catch {
    return window.prompt('Folder path:') || null;
  }
}
