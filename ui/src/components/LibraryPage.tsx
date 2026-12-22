// Library: every result of every job plus files you added, with search, favourites, tags,
// where each file came from (provenance), and Send to… another tool.
import { useEffect, useMemo, useState } from "preact/hooks";
import { api, fileUrl, fmtDuration, fmtTime, Json, pickPaths, reveal } from "../api";
import { go, openInViewer, refreshAssets, setState, toast, useStore } from "../store";
import { AssetThumb, Empty, fmtSize, KIND_ICON, LicenceBadge, SendToMenu, VIEWABLE } from "./common";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";

const FILTERS: [string, string, string[]][] = [
  ["all", "All", []], ["image", "Images", ["image"]], ["video", "Videos", ["video"]],
  ["3d", "3D models", ["mesh", "pointcloud"]], ["splat", "Splats", ["splat", "splat4d"]], ["cad", "CAD", ["cad"]],
  ["audio", "Audio", ["audio"]], ["code", "Code", ["code"]], ["other", "Other", ["file"]],
];

export function LibraryPage() {
  const assets = useStore((s) => s.assets);
  const loaded = useStore((s) => s.assetsLoaded);
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState("all");
  const [fav, setFav] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  const [browsing, setBrowsing] = useState(false);
  useEffect(() => { refreshAssets().catch((e) => toast("err", e.message)); }, []);
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const kinds = FILTERS.find((f) => f[0] === filter)?.[2] || [];
  const shown = useMemo(() => assets.filter((a) =>
    (!kinds.length || kinds.includes(a.kind)) && (!fav || a.favourite) &&
    words.every((w) => `${a.label} ${a.name} ${a.source?.job_title || ""} ${(a.tags || []).join(" ")} ${a.note}`.toLowerCase().includes(w))),
    [assets, filter, fav, q]);
  const current = shown.find((a) => a.key === sel) || null;
  const counts = useMemo(() => Object.fromEntries(FILTERS.map(([id, , ks]) => [id, ks.length ? assets.filter((a) => ks.includes(a.kind)).length : assets.length])), [assets]);

  const addFiles = async (paths: string[] | null) => {
    if (!paths || !paths.length) return;
    try {
      const r = await api("/api/assets/add", { method: "POST", body: { paths } });
      toast("ok", `Added ${r.added.length} file${r.added.length === 1 ? "" : "s"} to the Library`);
      await refreshAssets();
    } catch (e: any) { toast("err", e.message); }
  };
  const chooseFiles = async () => {
    const r = await pickPaths({ multiple: true, title: "Add files to the Library" });
    if (r === null) setBrowsing(true);
    else addFiles(r);
  };

  return (
    <>
      <div class="topbar">
        <h1>Library</h1>
        <div class="search-box"><Icon name="search" size={14} />
          <input type="text" value={q} placeholder="Search names, jobs, tags…" onInput={(e) => setQ((e.target as HTMLInputElement).value)} /></div>
        <button class={`btn small ${fav ? "blue" : ""}`} title="Favourites only" onClick={() => setFav(!fav)}>
          <Icon name="star" size={13} fill={fav ? "currentColor" : undefined} /> Favourites</button>
        <button class="btn small right" onClick={chooseFiles}><Icon name="plus" size={13} /> Add files…</button>
      </div>
      <div class="subbar">
        <div class="seg small">
          {FILTERS.map(([id, label]) => (
            <div key={id} class={`seg-item ${filter === id ? "active" : ""}`} onClick={() => setFilter(id)}>
              {label} <span class="muted">{counts[id] || 0}</span></div>
          ))}
        </div>
        <span class="muted small right">{shown.length} shown · double-click to open</span>
      </div>
      {/* the details column is always there: if it appeared on the first click of a double-click, the grid would
          reflow and the second click would open whichever tile moved under the pointer */}
      <div class="library with-detail">
        <div class="lib-grid">
          {!loaded ? <div class="empty"><span class="spin" /></div> : shown.length === 0 ? (
            <Empty icon="grid" title={assets.length ? "Nothing matches" : "Your library is empty"}>
              {assets.length ? "Try another search or filter." : "Results of every job appear here. You can also add your own files."}
            </Empty>
          ) : (
            <div class="tiles">
              {shown.map((a) => (
                <div key={a.key} class={`tile ${sel === a.key ? "active" : ""}`} onClick={() => setSel(a.key)}
                  onDblClick={() => VIEWABLE.test(a.path) && openInViewer({ path: a.path, kind: a.kind, label: a.label, up: a.up })}>
                  <AssetThumb a={a} />
                  <button class={`star ${a.favourite ? "on" : ""}`} title={a.favourite ? "Remove from favourites" : "Add to favourites"}
                    onClick={(e) => { e.stopPropagation(); setMeta(a, { favourite: !a.favourite }); }}>
                    <Icon name="star" size={14} fill={a.favourite ? "currentColor" : undefined} /></button>
                  <div class="tile-text">
                    <div class="ellipsis" title={a.label}>{a.label}</div>
                    <div class="muted small ellipsis">{a.source?.type === "added" ? "added" : a.source?.job_title}</div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
        {current ? <Detail a={current} onClose={() => setSel(null)} /> : (
          <aside class="lib-detail panel">
            <Empty icon="grid" title="Nothing selected">
              Click a result to see where it came from, add tags or a note, or send it to another tool. Double-click
              opens it in the Viewer.
            </Empty>
          </aside>
        )}
      </div>
      {browsing && <FsBrowser multiple onDone={(p) => { setBrowsing(false); addFiles(p); }} />}
    </>
  );
}

async function setMeta(a: Json, patch: Json) {
  try {
    const r = await api("/api/assets/meta", { method: "PUT", body: { key: a.key, ...patch } });
    setState((s) => ({ assets: s.assets.map((x) => (x.key === a.key ? { ...x, ...r } : x)) }));
  } catch (e: any) { toast("err", e.message); }
}

function Detail({ a, onClose }: { a: Json; onClose: () => void }) {
  const jobs = useStore((s) => s.jobs);
  const pipelines = useStore((s) => s.pipelines);
  const [tags, setTags] = useState((a.tags || []).join(", "));
  const [note, setNote] = useState(a.note || "");
  useEffect(() => { setTags((a.tags || []).join(", ")); setNote(a.note || ""); }, [a.key]);
  const job = a.source?.type === "job" ? jobs[a.source.job_id] : null;
  const tool = job ? pipelines.find((p) => p.id === job.pipeline) : null;
  const pv = job?.provenance || {};
  const saveTags = () => setMeta(a, { tags: tags.split(",").map((t: string) => t.trim()).filter(Boolean) });
  const remove = async () => {
    if (!confirm(`Remove ${a.name} from the Library? The copy in the Library folder is deleted.`)) return;
    try {
      await api(`/api/assets/added/${encodeURIComponent(a.name)}`, { method: "DELETE" });
      onClose();
      await refreshAssets();
    } catch (e: any) { toast("err", e.message); }
  };
  return (
    <aside class="lib-detail panel">
      <div class="panel-title"><Icon name={KIND_ICON[a.kind] || "file"} size={14} /> <span class="ellipsis">{a.label}</span>
        <button class="btn ghost small right" onClick={onClose}><Icon name="x" size={13} /></button></div>
      <div class="panel-body">
        <div class="detail-preview">
          {a.kind === "video" && a.exists ? <video src={fileUrl(a.path)} controls muted preload="metadata" /> : <AssetThumb a={a} />}
        </div>
        <div class="row">
          {VIEWABLE.test(a.path) && a.exists && (
            <button class="btn small blue" onClick={() => openInViewer({ path: a.path, kind: a.kind, label: a.label, up: a.up })}>
              <Icon name="eye" size={13} /> Open</button>)}
          {a.exists && <SendToMenu path={a.path} kind={a.kind} label={a.label} up={a.up} />}
          <button class="btn small ghost" title="Show in folder" onClick={() => reveal(a.path)}><Icon name="folder" size={13} /></button>
          {a.source?.type === "added" && <button class="btn small ghost danger" title="Remove from the Library" onClick={remove}><Icon name="trash" size={13} /></button>}
        </div>
        <dl class="kv compact">
          <dt>File</dt><dd class="mono-wrap">{a.name}</dd>
          <dt>Size</dt><dd>{fmtSize(a.size)}</dd>
          <dt>Created</dt><dd>{fmtTime(a.created)}</dd>
          <dt>Folder</dt><dd class="mono-wrap muted small">{a.path.replace(/[\\/][^\\/]*$/, "")}</dd>
        </dl>
        <div class="field">
          <label><Icon name="tag" size={13} /> Tags</label>
          <input type="text" value={tags} placeholder="e.g. gallery 3, kiosk, draft" onInput={(e) => setTags((e.target as HTMLInputElement).value)}
            onBlur={saveTags} onKeyDown={(e) => { if (e.key === "Enter") saveTags(); }} />
        </div>
        <div class="field">
          <label>Note</label>
          <textarea rows={2} value={note} onInput={(e) => setNote((e.target as HTMLTextAreaElement).value)} onBlur={() => setMeta(a, { note })} />
        </div>
        <div class="section-title">How it was made</div>
        {a.source?.type === "added" ? <div class="muted small">Added from {a.source.original}</div> : job ? (
          <div class="col small">
            <div><a href="#" onClick={(e) => { e.preventDefault(); setState({ selectedJob: job.id }); go("jobs"); }}>{job.title}</a></div>
            <div class="muted">{tool?.title || job.pipeline} · {job.status}{pv.seconds ? ` · ${fmtDuration(pv.seconds)}` : ""}</div>
            {Object.entries(pv.engines || {}).map(([id, e]: [string, any]) => (
              <div key={id} class="prov">
                <div class="row"><b>{e.title}</b><LicenceBadge cls={e.licence} /></div>
                {Object.entries(e.sources || {}).map(([k, v]: [string, any]) => <div key={k} class="muted">source {k} @ {String(v).slice(0, 10)}</div>)}
                {Object.entries(e.models || {}).map(([k, v]: [string, any]) => (
                  <div key={k} class="muted">weights {v.repo || k}{v.commit ? ` @ ${String(v.commit).slice(0, 10)}` : ""}</div>))}
                {e.recipe && <div class="muted">recipe {e.recipe}</div>}
              </div>
            ))}
            {pv.hardware?.gpu && <div class="muted">on {pv.hardware.gpu} · {pv.hardware.os}</div>}
            {pv.peak?.gpu_mem_peak_mb != null && (
              <div class="muted">GPU memory peak {(pv.peak.gpu_mem_peak_mb / 1024).toFixed(1)} GB (whole card) · RAM peak {pv.peak.ram_peak_gb} GB</div>)}
            {!pv.engines && <div class="muted">Made before OpenLift 2.0: no engine details were recorded.</div>}
            {job.params && <details><summary>Settings used</summary>
              <pre class="log" style={{ height: "auto", maxHeight: 220 }}>{JSON.stringify(job.params, null, 1)}</pre></details>}
          </div>
        ) : <div class="muted small">The job that made this file was deleted.</div>}
      </div>
    </aside>
  );
}
