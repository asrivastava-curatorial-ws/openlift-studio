import { useEffect, useState } from "preact/hooks";
import { api, Json } from "../api";
import { Icon } from "./Icon";

/** In-app file browser, used in browser mode (the desktop app uses native dialogs). */
export function FsBrowser({ multiple, directory, kinds, onDone }: {
  multiple?: boolean; directory?: boolean; kinds?: string[]; onDone: (paths: string[] | null) => void;
}) {
  const [listing, setListing] = useState<Json | null>(null);
  const [roots, setRoots] = useState<Json[]>([]);
  const [sel, setSel] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(null);

  const load = async (path?: string) => {
    try {
      setErr(null);
      setListing(await api(`/api/fs/list${path ? `?path=${encodeURIComponent(path)}` : ""}`));
    } catch (e: any) {
      setErr(e.message);
    }
  };
  useEffect(() => {
    load();
    api<Json[]>("/api/fs/roots").then(setRoots).catch(() => {});
  }, []);

  const selectable = (e: Json) => (directory ? e.is_dir : !e.is_dir && (!kinds || kinds.includes(e.kind)));
  const toggle = (p: string) =>
    setSel((s) => (s.includes(p) ? s.filter((x) => x !== p) : multiple ? [...s, p] : [p]));

  return (
    <div class="modal-bg" onClick={(e) => e.target === e.currentTarget && onDone(null)}>
      <div class="card modal">
        <div class="card-head">
          <Icon name="folder" />
          <h2>{directory ? "Choose a folder" : multiple ? "Choose files" : "Choose a file"}</h2>
          <button class="btn ghost small right" onClick={() => onDone(null)}><Icon name="x" /></button>
        </div>
        <div class="card-body col">
          <div class="row">
            {roots.map((r) => (
              <button key={r.path} class="btn small" onClick={() => load(r.path)}>{r.label}</button>
            ))}
          </div>
          <div class="row">
            <button class="btn small" disabled={!listing?.parent} onClick={() => load(listing?.parent)}>↑ Up</button>
            <code class="muted mono-wrap">{listing?.path}</code>
          </div>
          {err && <div class="callout err">{err}</div>}
          <div style={{ maxHeight: "48vh", overflow: "auto" }}>
            {listing?.entries.map((e: Json) => (
              <div key={e.path} class={`fs-row ${sel.includes(e.path) ? "sel" : ""}`}
                style={{ opacity: e.is_dir || selectable(e) ? 1 : 0.45 }}
                onClick={() => (selectable(e) ? toggle(e.path) : e.is_dir && load(e.path))}
                onDblClick={() => e.is_dir && load(e.path)}>
                <Icon name={e.is_dir ? "folder" : "file"} />
                <span>{e.name}</span>
                <span class="muted small" style={{ textAlign: "right" }}>
                  {e.is_dir ? "" : e.size > 1e6 ? `${(e.size / 1e6).toFixed(1)} MB` : `${Math.ceil(e.size / 1e3)} KB`}
                </span>
              </div>
            ))}
            {listing && listing.entries.length === 0 && <div class="empty">Empty folder</div>}
          </div>
          <div class="row">
            <span class="muted small">{directory ? "Click a folder to select it, double-click to open." : `${sel.length} selected`}</span>
            <button class="btn right" onClick={() => onDone(null)}>Cancel</button>
            {directory && listing && (
              <button class="btn" onClick={() => onDone([listing.path])}>Use this folder</button>
            )}
            <button class="btn primary" disabled={!sel.length} onClick={() => onDone(sel)}>Select</button>
          </div>
        </div>
      </div>
    </div>
  );
}
