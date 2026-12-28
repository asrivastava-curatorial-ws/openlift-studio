import { useEffect, useRef, useState } from "preact/hooks";
import { api, openPath, fileUrl, fmtBytes, fmtDuration, fmtTime, Json, reveal } from "../api";
import { go, openInViewer, setState, toast, useStore, viewOf } from "../store";
import { KIND_ICON, LicenceBadge, SendToMenu } from "./common";
import { Icon } from "./Icon";

const STATUS_BADGE: Record<string, string> = {
  queued: "", running: "info", succeeded: "ok", failed: "err", cancelled: "warn", interrupted: "warn", skipped: "", pending: "",
};

export function StatusBadge({ s }: { s: string }) {
  return <span class={`badge ${STATUS_BADGE[s] ?? ""}`}>{s === "running" && <span class="dot busy" />}{s}</span>;
}

export function Progress({ value, status }: { value: number; status?: string }) {
  const cls = status === "failed" ? "err" : status === "succeeded" ? "ok" : status === "cancelled" ? "warn" : "";
  return <div class={`progress ${cls}`}><div style={{ width: `${Math.round((value || 0) * 100)}%` }} /></div>;
}

const UNSUCCESSFUL = ["failed", "cancelled", "interrupted"];
const FINISHED = ["succeeded", ...UNSUCCESSFUL];
const CLEANUPS: { label: string; hint: string; body: Json }[] = [
  { label: "Failed, cancelled and interrupted jobs", hint: "Their folders hold only partial results and logs",
    body: { statuses: UNSUCCESSFUL } },
  ...[7, 30, 90].map((d) => ({ label: `Finished jobs older than ${d} days`, hint: "Results included; House styles are kept",
    body: { statuses: FINISHED, older_than_days: d } })),
];

/** Jobs → Clean up: preview what a cleanup would delete, confirm, then delete in one go. */
function CleanupMenu() {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  const run = async (c: (typeof CLEANUPS)[number]) => {
    setOpen(false);
    setBusy(true);
    try {
      const p = await api("/api/jobs/cleanup", { method: "POST", body: { ...c.body, dry_run: true } });
      if (!p.count) {
        toast("info", `Nothing to clean up: no ${c.label.toLowerCase()}.` + (p.kept_styles ? " House style jobs are kept." : ""));
        return;
      }
      const size = fmtBytes(p.bytes / 2 ** 30);
      const results = c.body.statuses.includes("succeeded") ? ` ${p.count > 1 ? "Their" : "Its"} results are deleted too.` : "";
      const kept = p.kept_styles ? ` ${p.kept_styles} House style job(s) are kept: Text → Song uses their folders.` : "";
      const what = p.count > 1 ? `${p.count} jobs and their folders` : "1 job and its folder";
      if (!confirm(`Delete ${what} (${size})?${results}${kept}`)) return;
      const r = await api("/api/jobs/cleanup", { method: "POST", body: c.body });
      setState({ selectedJob: null });
      toast("ok", `Deleted ${r.count} job${r.count === 1 ? "" : "s"} · ${size} freed`);
    } catch (e: any) { toast("err", e.message); } finally { setBusy(false); }
  };
  return (
    <div class="menu-anchor" ref={ref}>
      <button class="btn small" title="Delete failed or old jobs and their folders" disabled={busy} onClick={() => setOpen(!open)}>
        {busy ? <span class="spin" /> : <Icon name="trash" size={13} />}<span class="lbl"> Clean up</span></button>
      {open && (
        <div class="menu">
          {CLEANUPS.map((c) => (
            <div key={c.label} class="menu-item" onClick={() => run(c)}>
              <Icon name="trash" size={14} /><div><div>{c.label}</div><div class="muted small">{c.hint}</div></div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function JobsPage() {
  const jobs = useStore((s) => s.jobs);
  const selected = useStore((s) => s.selectedJob);
  const list = Object.values(jobs).sort((a, b) => b.created - a.created);
  const [filter, setFilter] = useState<"all" | "pipeline" | "install" | "failed">("all");
  const shown = list.filter((j) => filter === "all" || (filter === "failed" ? UNSUCCESSFUL.includes(j.status) : j.kind === filter));
  const current = (selected && shown.find((j) => j.id === selected)) || shown[0];
  const nFailed = list.filter((j) => UNSUCCESSFUL.includes(j.status)).length;
  return (
    <>
      <div class="topbar">
        <h1>Jobs</h1>
        <div class="row">
          {(["all", "pipeline", "install", "failed"] as const).map((f) => (
            <button key={f} class={`btn small ${filter === f ? "blue" : ""}`} onClick={() => setFilter(f)}>
              {f === "all" ? "All" : f === "pipeline" ? "Pipelines" : f === "install" ? "Installs" : `Failed (${nFailed})`}
            </button>
          ))}
          <CleanupMenu />
        </div>
      </div>
      <div class="content">
        {shown.length === 0 ? <div class="empty">No jobs yet. <a href="#" onClick={(e) => { e.preventDefault(); go("home"); }}>Start one from Home.</a></div> : (
          <div class="jobs">
            <div class="job-list">
              {shown.map((j) => (
                <div key={j.id} class={`card job-item ${current?.id === j.id ? "active" : ""}`} onClick={() => setState({ selectedJob: j.id })}>
                  <div class="row" style={{ flexWrap: "nowrap" }}>
                    <span class="title" title={j.title}>{j.title}</span>
                    <span class="right"><StatusBadge s={j.status} /></span>
                  </div>
                  <Progress value={j.progress} status={j.status} />
                  <div class="row small muted" style={{ flexWrap: "nowrap" }}>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{j.message}</span>
                    <span class="right">{Math.round(j.progress * 100)}%</span>
                  </div>
                </div>
              ))}
            </div>
            {current && <JobDetail id={current.id} />}
          </div>
        )}
      </div>
    </>
  );
}

const PICTURE = /\.(png|jpe?g|webp|gif|bmp|svg)$/i;
const PLAYS = /\.(mp4|webm|m4v|mov)$/i;

/** Pictures and clips of a job at a size where they can be compared; the list below has every file. */
function Gallery({ items }: { items: Json[] }) {
  const pics = items.filter((a) => a.kind === "image" && PICTURE.test(a.path));
  const clips = items.filter((a) => a.kind === "video" && PLAYS.test(a.path));
  if (!pics.length && !clips.length) return null;
  return (
    <>
      {clips.slice(-1).map((a) => (
        <div key={a.path} class="gal-video"><video src={fileUrl(a.path)} controls loop playsInline preload="metadata" /></div>))}
      {pics.length > 0 && (
        <div class={`gallery ${pics.length === 1 ? "one" : ""}`}>
          {pics.slice(0, 24).map((a) => (
            <figure key={a.path} class={/cutout|mask/i.test(a.path) || /\.svg$/i.test(a.path) ? "checker" : ""} title="Open in the Viewer" onClick={() => openInViewer(viewOf(a))}>
              <img src={fileUrl(a.path)} alt={a.label} loading="lazy" />
              <figcaption class="small ellipsis" title={a.label}>{a.label}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </>
  );
}

export function JobDetail({ id }: { id: string }) {
  const job = useStore((s) => s.jobs[id]);
  const [log, setLog] = useState("");
  const [tab, setTab] = useState<"overview" | "log">("overview");
  const logRef = useRef<HTMLPreElement>(null);
  const [now, setNow] = useState(Date.now() / 1000);

  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const r = await api(`/api/jobs/${id}/log?tail=400`);
        if (alive) setLog(r.log);
      } catch { /* ignore */ }
    };
    tick();
    const t = setInterval(() => { setNow(Date.now() / 1000); if (job?.status === "running" || tab === "log") tick(); }, 1500);
    return () => { alive = false; clearInterval(t); };
  }, [id, job?.status, tab]);
  useEffect(() => { logRef.current?.scrollTo(0, logRef.current.scrollHeight); }, [log, tab]);
  if (!job) return null;

  const elapsed = (job.ended || now) - (job.started || job.created);
  const eta = job.status === "running" && job.progress > 0.03 ? elapsed * (1 - job.progress) / job.progress : null;
  const act = async (path: string, method = "POST", msg?: string) => {
    try {
      const r = await api(path, { method });
      if (msg) toast("ok", msg);
      if (r?.id && r.id !== id) setState({ selectedJob: r.id });
    } catch (e: any) { toast("err", e.message); }
  };
  const mainArtifacts = job.artifacts.filter((a: Json) => !a.preview);
  const preview = job.status === "running" ? [...job.artifacts].reverse().find((a: Json) => a.preview) : undefined;
  return (
    <div class="card" style={{ overflow: "auto" }}>
      <div class="card-head">
        <h2 style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{job.title}</h2>
        <StatusBadge s={job.status} />
        <div class="row right">
          {preview && <button class="btn small blue" title={preview.label}
            onClick={() => openInViewer({ path: preview.path, kind: preview.kind, label: preview.label, up: preview.up })}>
            <Icon name="eye" size={13} /><span class="lbl"> Live preview</span></button>}
          {(job.status === "running" || job.status === "queued") &&
            <button class="btn small danger" onClick={() => act(`/api/jobs/${id}/cancel`, "POST", "Cancelling…")}><Icon name="stop" size={13} /><span class="lbl"> Cancel</span></button>}
          {["failed", "cancelled", "interrupted", "succeeded"].includes(job.status) && job.kind !== "maintenance" &&
            <button class="btn small" title="Run again" onClick={() => act(`/api/jobs/${id}/rerun`, "POST", "Started again")}><Icon name="refresh" size={13} /><span class="lbl"> Run again</span></button>}
          <button class="btn small" title="Open the job folder" onClick={() => reveal(job.job_dir)}><Icon name="folder" size={13} /><span class="lbl"> Folder</span></button>
          {!["running", "queued"].includes(job.status) &&
            <button class="btn small danger" onClick={() => confirm("Delete this job and its files?") && act(`/api/jobs/${id}`, "DELETE", "Deleted")}><Icon name="trash" size={13} /></button>}
        </div>
      </div>
      <div class="card-body">
        <div class="row muted small" style={{ marginBottom: 10 }}>
          <span>Started {fmtTime(job.started || job.created)}</span>
          <span>· {fmtDuration(elapsed)}</span>
          {eta !== null && <span>· about {fmtDuration(eta)} left</span>}
        </div>
        <Progress value={job.progress} status={job.status} />
        {job.error && <div class="callout err" style={{ marginTop: 12, whiteSpace: "pre-wrap" }}>{job.error}</div>}
        {job.warnings?.map((w: string, i: number) => <div key={i} class="callout warn" style={{ marginTop: 8 }}>{w}</div>)}
        <div class="tabs" style={{ marginTop: 14 }}>
          <div class={`tab ${tab === "overview" ? "active" : ""}`} onClick={() => setTab("overview")}>Overview</div>
          <div class={`tab ${tab === "log" ? "active" : ""}`} onClick={() => setTab("log")}>Log</div>
        </div>
        {tab === "log" ? <pre class="log" ref={logRef} style={{ height: "60vh" }}>{log || "…"}</pre> : (
          <>
            <div class="steps">
              {job.steps.map((s: Json) => (
                <div key={s.id} class="step">
                  <span>{s.status === "succeeded" ? <Icon name="check" color="var(--success)" /> : s.status === "running" ? <span class="spin" />
                    : s.status === "failed" ? <Icon name="x" color="var(--danger)" /> : <span class="dot" />}</span>
                  <span style={{ color: s.status === "pending" || s.status === "skipped" ? "var(--muted)" : "var(--text)" }}>{s.title}</span>
                  <span class="muted small">{s.status === "running" ? `${Math.round(s.progress * 100)}%` : s.ended && s.started ? fmtDuration(s.ended - s.started) : s.status}</span>
                  {s.status === "running" && s.message && <span class="msg">{s.message}</span>}
                  {Object.keys(s.metrics || {}).length > 0 && (
                    <div class="metrics">{Object.entries(s.metrics).map(([k, v]) => <span key={k} class="badge">{k.replace(/_/g, " ")}: {Array.isArray(v) ? v.join(" × ") : String(v)}</span>)}</div>
                  )}
                </div>
              ))}
            </div>
            <div class="section-title" style={{ marginTop: 18 }}>Results</div>
            <Gallery items={mainArtifacts} />
            {mainArtifacts.length === 0 ? <div class="muted small">Results appear here as steps finish.</div> : (
              <div class="card">
                {mainArtifacts.map((a: Json) => <Artifact key={a.path} a={a} />)}
              </div>
            )}
            {job.provenance?.engines && <Provenance pv={job.provenance} />}
          </>
        )}
      </div>
    </div>
  );
}

function Artifact({ a }: { a: Json }) {
  const viewable = ["splat", "splat4d", "mesh", "video", "image", "pointcloud", "code", "cad", "motion"].includes(a.kind) ||
    /\.(glb|gltf|vrm|obj|stl|ply|fbx|dae|3mf|bvh|step|stp|iges|igs|brep|usdz|usd|blend|splat|spz|mp4|webm|png|jpg|jpeg|webp|py|json)$/i.test(a.path);
  return (
    <div class="artifact">
      {a.kind === "image" ? <img class="art-thumb" src={fileUrl(a.path)} alt="" loading="lazy" /> : <Icon name={KIND_ICON[a.kind] || "file"} />}
      <div style={{ minWidth: 0 }}>
        <div>{a.label}</div>
        <div class="path" title={a.path}>{"\u200E" + a.path + "\u200E"}</div>
      </div>
      <div class="row" style={{ flexWrap: "nowrap" }}>
        {viewable && <button class="btn small" onClick={() => openInViewer(viewOf(a))}><Icon name="eye" size={13} /> View</button>}
        {/\.html?$/i.test(a.path) && <button class="btn small" title="Open with the default browser" onClick={() => openPath(a.path)}><Icon name="monitor" size={13} /> Open</button>}
        <SendToMenu path={a.path} kind={a.kind} label={a.label} up={a.up} more={a} />
        <button class="btn small ghost" title="Show in folder" onClick={() => reveal(a.path)}><Icon name="folder" size={13} /></button>
      </div>
    </div>
  );
}

/** What made this job's results: engines with their pinned sources and weights, the hardware and
 *  the peak memory use (recorded since 2.0). */
function Provenance({ pv }: { pv: Json }) {
  return (
    <details class="prov-box">
      <summary>How these results were made</summary>
      <div class="col small">
        {Object.entries(pv.engines || {}).map(([id, e]: [string, any]) => (
          <div key={id} class="prov">
            <div class="row"><b>{e.title}</b><LicenceBadge cls={e.licence} /></div>
            {Object.entries(e.sources || {}).map(([k, v]: [string, any]) => <div key={k} class="muted">source {k} @ {String(v).slice(0, 10)}</div>)}
            {Object.entries(e.models || {}).map(([k, v]: [string, any]) => (
              <div key={k} class="muted">weights {v.repo || k}{v.commit ? ` @ ${String(v.commit).slice(0, 10)}` : ""}</div>))}
            {e.recipe && <div class="muted">install recipe {e.recipe}</div>}
          </div>
        ))}
        <div class="muted">OpenLift {pv.app}{pv.hardware?.gpu ? ` · ${pv.hardware.gpu}` : ""}{pv.hardware?.os ? ` · ${pv.hardware.os}` : ""}
          {pv.seconds ? ` · ${fmtDuration(pv.seconds)}` : ""}</div>
        {pv.peak?.gpu_mem_peak_mb != null && <div class="muted">Peak GPU memory in use: {(pv.peak.gpu_mem_peak_mb / 1024).toFixed(1)} GB
          (about {(pv.peak.gpu_mem_job_mb / 1024).toFixed(1)} GB for this job) · peak RAM {pv.peak.ram_peak_gb} GB</div>}
      </div>
    </details>
  );
}
