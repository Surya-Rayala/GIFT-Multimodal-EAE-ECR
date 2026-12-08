// API client for the Python sidecar.
//
// Port resolution priority:
//   1. Tauri runtime  -> invoke('get_sidecar_port')
//   2. window.__SIDECAR_PORT__ (Tauri eval injection)
//   3. import.meta.env.VITE_SIDECAR_PORT
//   4. 8765 default (matches manual sidecar smoke tests)

import type { FilePlan, MapLinesPayload, Opened, ProjectFile, Saved } from '@/types/models';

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

/** Error carrying the HTTP status and the sidecar's detail. */
export class ApiError extends Error {
  constructor(public status: number, message: string, public detail: unknown = null) {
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
    let detail: unknown = null;
    let text = res.statusText;
    try {
      const body = await res.json();
      detail = body?.detail ?? body;
      text = typeof detail === 'string' ? detail : (detail as { message?: string })?.message ?? JSON.stringify(detail);
    } catch {
      // keep statusText
    }
    throw new ApiError(res.status, text || url, detail);
  }
  return (await res.json()) as T;
}

export function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export const imageSize = (path: string) =>
  request<{ path: string; width: number; height: number }>('/image_size', { path });
export const mapLines = (path: string) => request<MapLinesPayload>(`/lines?path=${encodeURIComponent(path)}`);
export const openSet = (path: string) => request<Opened>('/open', { path });
export const planSet = (folder: string, name: string) => request<FilePlan>('/plan', { folder, name });
export const saveSet = (p: { folder: string; name: string; project: ProjectFile; numbered: boolean; overwrite: boolean }) =>
  request<Saved>('/save', p);

export function imageUrl(absPath: string): string {
  return `${sidecarBaseUrl()}/image?path=${encodeURIComponent(absPath)}`;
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
