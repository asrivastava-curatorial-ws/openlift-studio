// Batch digitisation: a watched folder, one subfolder per object → one job + archival package + report each.
import { useEffect, useState } from "preact/hooks";
import { api, Json, pickPaths, reveal } from "../api";
import { setState, go, toast, useStore } from "../store";
import { ago } from "./Workspace";
import { Empty } from "./common";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";

const STATUS: Record<string, [string, string]> = {
  waiting: ["info", "waiting for the copy to finish"], empty: ["", "no photos or video"], processing: ["info", "processing"],
  archiving: ["info", "archiving"], done: ["ok", "done"], failed: ["err", "failed"], changed: ["warn", "changed since"],
};
const META_FIELDS: [string, string][] = [["institution", "Institution"], ["creator", "Digitised by"], ["rights", "Rights statement"],
  ["licence", "Licence"], ["place", "Place"]];

export function BatchPage() {
  const pipelines = useStore((s) => s.pipelines);
  const [st, setSt] = useState<Json | null>(null);
  const [cfg, setCfg] = useState<Json | null>(null);
  const [busy, setBusy] = useState(false);
  const [browse, setBrowse] = useState<null | "folder" | "output" | "csv">(null);
  const load = () => api<Json>("/api/batch").then((r) => { setSt(r); setCfg((c: Json | null) => c ?? r.config); }).catch((e) => toast("err", e.message));
  useEffect(() => { load(); const t = setInterval(() => api<Json>("/api/batch").then(setSt).catch(() => {}), 4000); return () => clearInterval(t); }, []);
  if (!st || !cfg) return <div class="center"><span class="spin" /></div>;
  const capture = pipelines.filter((p) => (p.inputs || []).some((i: Json) => i.kinds.includes("folder")));
  const tool = pipelines.find((p) => p.id === cfg.pipeline);
  const set = (patch: Json) => setCfg({ ...cfg, ...patch });
  const setParam = (k: string, v: any) => setCfg({ ...cfg, params: { ...cfg.params, [k]: v } });
  const setMeta = (k: string, v: any) => setCfg({ ...cfg, archive_params: { ...cfg.archive_params, [k]: v } });
  const save = async (enabled?: boolean) => {
    setBusy(true);
    try {
      const r = await api<Json>("/api/batch/config", { method: "PUT", body: { ...cfg, ...(enabled === undefined ? {} : { enabled }) } });
      setSt(r);
      setCfg(r.config);
      toast("ok", r.config.enabled ? "Watching the folder" : "Saved (not watching)");
    } catch (e: any) { toast("err", e.message); } finally { setBusy(false); }
  };
  const scanNow = async () => {
    setBusy(true);
    try { setSt(await api<Json>("/api/batch/scan", { method: "POST", body: { now: true } })); toast("ok", "Folder checked"); }
    catch (e: any) { toast("err", e.message); } finally { setBusy(false); }
  };
  const act = async (name: string, how: "retry" | "forget") => {
    try {
      setSt(how === "retry" ? await api<Json>(`/api/batch/objects/${encodeURIComponent(name)}/retry`, { method: "POST" })
        : await api<Json>(`/api/batch/objects/${encodeURIComponent(name)}`, { method: "DELETE" }));
    } catch (e: any) { toast("err", e.message); }
  };
  const choose = async (which: "folder" | "output" | "csv") => {
    const r = await pickPaths({ directory: which !== "csv", extensions: which === "csv" ? [".csv"] : undefined,
      title: which === "csv" ? "Metadata CSV" : which === "folder" ? "Folder to watch" : "Where to put the results" });
    if (r === null) setBrowse(which);
    else if (r[0]) set({ [which === "csv" ? "metadata_csv" : which]: r[0] });
  };
  const paramDefs: Json[] = (tool?.params || []).filter((p: Json) => ["quality", "background", "extract_mesh", "export_cad"].includes(p.id));
  const objs: Json[] = st.objects || [];
  const counts = objs.reduce((a: Json, o: Json) => ({ ...a, [o.status]: (a[o.status] || 0) + 1 }), {});
  return (
    <>
      <div class="topbar">
        <h1><Icon name="layers" /> Batch digitisation</h1>
        <span class={`badge ${st.config.enabled ? "ok" : ""}`}>{st.config.enabled ? "watching" : "off"}</span>
        <span class="muted small">{st.last_scan ? `checked ${ago(st.last_scan)}` : ""}</span>
        <div class="row right">
          <button class="btn small" disabled={busy || !st.config.folder} onClick={scanNow}><Icon name="refresh" size={13} /> Check now</button>
        </div>
      </div>
      <div class="content batch-grid">
        <div class="card">
          <div class="card-head"><h2>Setup</h2></div>
          <div class="card-body col">
            <div class="help">Put each object's photos (or video) in its own subfolder of the watched folder, e.g.
              <code> Objects/VITM-0042/ </code>. When a subfolder stops changing, OpenLift processes it and makes its
              archival package and digitisation report.</div>
            <div class="field"><label>Folder to watch</label>
              <div class="row" style={{ flexWrap: "nowrap" }}><input type="text" value={cfg.folder} placeholder="/path/to/Objects" onInput={(e) => set({ folder: (e.target as HTMLInputElement).value })} />
                <button class="btn small" onClick={() => choose("folder")}>Choose…</button></div></div>
            <div class="field"><label>Tool</label>
              <select value={cfg.pipeline} onChange={(e) => set({ pipeline: (e.target as HTMLSelectElement).value })}>
                {capture.map((p) => <option key={p.id} value={p.id}>{p.title}</option>)}
              </select></div>
            {paramDefs.map((p) => (
              <div key={p.id} class="field"><label>{p.label}</label>
                {p.type === "choice" ? (
                  <select value={String(cfg.params?.[p.id] ?? p.default)} onChange={(e) => setParam(p.id, (e.target as HTMLSelectElement).value)}>
                    {p.choices.map((c: Json) => <option key={String(c.value)} value={String(c.value)}>{c.label}</option>)}
                  </select>
                ) : p.type === "bool" ? (
                  <label class="check small"><input type="checkbox" checked={!!(cfg.params?.[p.id] ?? p.default)} onChange={(e) => setParam(p.id, (e.target as HTMLInputElement).checked)} /> {p.help ? "" : ""}on</label>
                ) : null}
              </div>
            ))}
            <label class="check"><input type="checkbox" checked={!!cfg.archive} onChange={(e) => set({ archive: (e.target as HTMLInputElement).checked })} /> Archival package + digitisation report for each object</label>
            {cfg.archive && (
              <details open>
                <summary>Metadata for every object</summary>
                {META_FIELDS.map(([k, l]) => (
                  <div key={k} class="field"><label>{l}</label>
                    <input type="text" value={cfg.archive_params?.[k] || ""} onInput={(e) => setMeta(k, (e.target as HTMLInputElement).value)} /></div>
                ))}
                <div class="field"><label>Per-object metadata (CSV, optional)</label>
                  <div class="help">Columns: folder, title, identifier, description, subject, date… (folder = the subfolder's name).</div>
                  <div class="row" style={{ flexWrap: "nowrap" }}><input type="text" value={cfg.metadata_csv} onInput={(e) => set({ metadata_csv: (e.target as HTMLInputElement).value })} />
                    <button class="btn small" onClick={() => choose("csv")}>Choose…</button></div></div>
              </details>
            )}
            <details>
              <summary>More</summary>
              <div class="field"><label>Results folder</label>
                <div class="help">Empty = “OpenLift results” inside the watched folder.</div>
                <div class="row" style={{ flexWrap: "nowrap" }}><input type="text" value={cfg.output} onInput={(e) => set({ output: (e.target as HTMLInputElement).value })} />
                  <button class="btn small" onClick={() => choose("output")}>Choose…</button></div></div>
              <div class="field"><label>Wait until unchanged for</label>
                <input type="number" min={5} max={3600} value={cfg.stable_seconds} onInput={(e) => set({ stable_seconds: Number((e.target as HTMLInputElement).value) })} /> s</div>
            </details>
            <div class="row">
              <button class="btn" disabled={busy} onClick={() => save()}>Save</button>
              {st.config.enabled
                ? <button class="btn danger" disabled={busy} onClick={() => save(false)}><Icon name="stop" size={13} /> Stop watching</button>
                : <button class="btn primary" disabled={busy || !cfg.folder} onClick={() => save(true)}><Icon name="play" size={13} /> Start watching</button>}
            </div>
            {st.last_error && <div class="callout warn small">{st.last_error}</div>}
          </div>
        </div>
        <div class="card">
          <div class="card-head"><h2>Objects</h2>
            <span class="muted small">{Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(" · ")}</span></div>
          <div class="card-body">
            {!objs.length ? <Empty icon="folder" title="No objects yet">Subfolders of the watched folder appear here.</Empty> : (
              <div class="col" style={{ gap: 6 }}>
                {objs.map((o) => {
                  const [cls, label] = STATUS[o.status] || ["", o.status];
                  return (
                    <div key={o.name} class="batch-row">
                      <div class="col" style={{ gap: 2, minWidth: 0, flex: 1 }}>
                        <div class="row" style={{ flexWrap: "nowrap" }}><b class="ellipsis">{o.name}</b><span class={`badge ${cls}`}>{label}</span>
                          <span class="muted small">{o.media} file{o.media === 1 ? "" : "s"}</span></div>
                        {o.error && <div class="small muted">{o.error}</div>}
                      </div>
                      <div class="row" style={{ flexWrap: "nowrap" }}>
                        {(o.archive_job_id || o.job_id) && <button class="btn small" title="Open the job" onClick={() => { setState({ selectedJob: o.archive_job_id || o.job_id }); go("jobs"); }}><Icon name="list" size={12} /></button>}
                        {o.report && <button class="btn small" title="Show the digitisation report" onClick={() => reveal(o.report)}><Icon name="file" size={12} /> Report</button>}
                        {o.output && <button class="btn small" title="Show the results folder" onClick={() => reveal(o.output)}><Icon name="folder" size={12} /></button>}
                        {["failed", "changed", "done", "empty"].includes(o.status) && <button class="btn small" title="Process again" onClick={() => act(o.name, "retry")}><Icon name="refresh" size={12} /></button>}
                        <button class="btn small" title="Forget (it is found again as new)" onClick={() => act(o.name, "forget")}><Icon name="x" size={12} /></button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
      {browse && <FsBrowser directory={browse !== "csv"}
        onDone={(paths) => { if (paths && paths[0]) set({ [browse === "csv" ? "metadata_csv" : browse]: paths[0] }); setBrowse(null); }} />}
    </>
  );
}
