// Connection to the local worker. In the desktop app the Tauri shell starts the worker and
// tells us its URL + token; in browser mode the worker serves this UI and passes #token=…

export type Json = Record<string, any>;

export interface Conn {
  base: string;
  token: string;
  tauri: boolean;
}

export const isTauri = () => typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

let conn: Conn | null = null;

export function setConn(c: Conn) {
  conn = c;
}
export function getConn(): Conn {
  if (!conn) throw new Error("not connected");
  return conn;
}

export function browserConn(): Conn | null {
  const m = /token=([^&]+)/.exec(window.location.hash);
  const token = m ? decodeURIComponent(m[1]) : sessionStorage.getItem("openlift-token");
  if (!token) return null;
  sessionStorage.setItem("openlift-token", token);
  const base = window.location.protocol.startsWith("http") ? window.location.origin : "http://127.0.0.1:8765";
  return { base, token, tauri: false };
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function api<T = any>(path: string, opts: { method?: string; body?: any } = {}): Promise<T> {
  const c = getConn();
  const res = await fetch(c.base + path, {
    method: opts.method || "GET",
    headers: { "X-OpenLift-Token": c.token, ...(opts.body !== undefined ? { "Content-Type": "application/json" } : {}) },
    body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export function fileUrl(path: string): string {
  const c = getConn();
  return `${c.base}/api/files?path=${encodeURIComponent(path)}&token=${encodeURIComponent(c.token)}`;
}

/** Server-sent events from the worker, with reconnection that does not rely on the browser alone:
 *  WebKit may close a stream for good after an error, or leave the first one stuck connecting,
 *  so a stream that is closed or has not opened within 5 s is replaced. */
export function subscribe(onEvent: (kind: string, data: any) => void, onState: (ok: boolean) => void): () => void {
  const c = getConn();
  const url = `${c.base}/api/events?token=${encodeURIComponent(c.token)}`;
  const trace: string[] = ((window as any).__openliftSse = []);
  const note = (s: string) => { trace.push(`${Math.round(performance.now())} ${s}`); if (trace.length > 50) trace.shift(); };
  let es: EventSource | null = null;
  let closed = false;
  let timer: number | undefined;
  const later = (fn: () => void, ms: number) => { window.clearTimeout(timer); timer = window.setTimeout(fn, ms); };
  const open = () => {
    if (closed) return;
    es?.close();
    let opened = false;
    const cur = new EventSource(url);
    es = cur;
    note("connect");
    cur.onopen = () => { opened = true; note("open"); onState(true); };
    cur.onerror = () => {
      note(`error rs=${cur.readyState}`);
      onState(false);
      if (cur.readyState === EventSource.CLOSED && es === cur) later(open, 2000);
    };
    cur.onmessage = (e) => {
      try {
        const msg = JSON.parse(e.data);
        onEvent(msg.kind, msg.data);
      } catch {
        /* ignore keep-alives */
      }
    };
    later(() => { if (!opened && es === cur) { note("watchdog"); open(); } }, 5000);
  };
  open();
  return () => {
    closed = true;
    window.clearTimeout(timer);
    es?.close();
  };
}

// ---------------------------------------------------------------- native helpers
export async function pickPaths(opts: { directory?: boolean; multiple?: boolean; extensions?: string[]; title?: string }): Promise<string[] | null> {
  if (!isTauri()) return null; // caller falls back to the in-app browser
  const { open } = await import("@tauri-apps/plugin-dialog");
  const res = await open({
    directory: !!opts.directory,
    multiple: !!opts.multiple,
    title: opts.title,
    filters: opts.extensions && !opts.directory ? [{ name: "Supported files", extensions: opts.extensions.map((e) => e.replace(/^\./, "")) }] : undefined,
  });
  if (res === null) return [];
  return Array.isArray(res) ? res : [res];
}

export async function reveal(path: string) {
  if (isTauri()) {
    try {
      const { revealItemInDir } = await import("@tauri-apps/plugin-opener");
      await revealItemInDir(path);
      return;
    } catch {
      /* fall through to the worker */
    }
  }
  await api("/api/fs/reveal", { method: "POST", body: { path } });
}

/** Open a file with the system's default program (an exhibit in the browser, a report, a package). */
export async function openPath(path: string) {
  if (isTauri()) {
    try {
      const { openPath: open } = await import("@tauri-apps/plugin-opener");
      await open(path);
      return;
    } catch { /* fall back to showing it in its folder */ }
  }
  await reveal(path);
}

export async function openExternal(url: string) {
  if (isTauri()) {
    const { openUrl } = await import("@tauri-apps/plugin-opener");
    await openUrl(url);
  } else {
    window.open(url, "_blank", "noopener");
  }
}

export const fmtBytes = (gb: number) => (gb >= 1 ? `${gb.toFixed(gb >= 10 ? 0 : 1)} GB` : `${Math.max(1, Math.round(gb * 1024))} MB`);
export const fmtTime = (t?: number | null) => (t ? new Date(t * 1000).toLocaleString() : "");
export const fmtDuration = (s: number) => {
  if (!isFinite(s) || s < 0) return "";
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`;
};
