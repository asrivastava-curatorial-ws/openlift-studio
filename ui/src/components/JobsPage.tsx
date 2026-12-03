import { useEffect, useRef, useState } from "preact/hooks";
import { api, fmtDuration, fmtTime, Json, reveal } from "../api";
import { openInViewer, setState, toast, useAsInput, useStore } from "../store";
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

export function JobsPage() {
  const jobs = useStore((s) => s.jobs);
  const selected = useStore((s) => s.selectedJob);
  const list = Object.values(jobs).sort((a, b) => b.created - a.created);
  const [filter, setFilter] = useState<"all" | "pipeline" | "install">("all");
  const shown = list.filter((j) => filter === "all" || j.kind === filter);
  const current = selected ? jobs[selected] : shown[0];
  return (
    <>
      <div class="topbar">
        <h1>Jobs</h1>
        <div class="row">
          {(["all", "pipeline", "install"] as const).map((f) => (
            <button key={f} class={`btn small ${filter === f ? "blue" : ""}`} onClick={() => setFilter(f)}>
              {f === "all" ? "All" : f === "pipeline" ? "Pipelines" : "Installs"}
            </button>
          ))}
        </div>
      </div>
      <div class="content">
        {shown.length === 0 ? <div class="empty">No jobs yet. Start one from Create.</div> : (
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

const ART_ICON: Record<string, string> = { splat: "sparkles", splat4d: "film", mesh: "cube", cad: "ruler", code: "code", video: "play",
  image: "eye", folder: "folder", pointcloud: "sparkles", file: "file" };

function JobDetail({ id }: { id: string }) {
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
            <Icon name="eye" size={13} /> Live preview</button>}
          {(job.status === "running" || job.status === "queued") &&
            <button class="btn small danger" onClick={() => act(`/api/jobs/${id}/cancel`, "POST", "Cancelling…")}><Icon name="stop" size={13} /> Cancel</button>}
          {["failed", "cancelled", "interrupted", "succeeded"].includes(job.status) && job.kind !== "maintenance" &&
            <button class="btn small" onClick={() => act(`/api/jobs/${id}/rerun`, "POST", "Started again")}><Icon name="refresh" size={13} /> Run again</button>}
          <button class="btn small" onClick={() => reveal(job.job_dir)}><Icon name="folder" size={13} /> Folder</button>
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
            {mainArtifacts.length === 0 ? <div class="muted small">Results appear here as steps finish.</div> : (
              <div class="card">
                {mainArtifacts.map((a: Json) => <Artifact key={a.path} a={a} />)}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function Artifact({ a }: { a: Json }) {
  const viewable = ["splat", "splat4d", "mesh", "video", "image", "pointcloud", "code", "cad"].includes(a.kind) ||
    /\.(glb|gltf|vrm|obj|stl|ply|fbx|dae|3mf|step|stp|iges|igs|brep|usdz|usd|blend|splat|spz|mp4|webm|png|jpg|jpeg|webp|py|json)$/i.test(a.path);
  const isMesh = a.kind === "mesh" && /\.(glb|gltf|obj|stl|ply)$/i.test(a.path);
  return (
    <div class="artifact">
      <Icon name={ART_ICON[a.kind] || "file"} />
      <div style={{ minWidth: 0 }}>
        <div>{a.label}</div>
        <div class="path" title={a.path}>{"\u200E" + a.path + "\u200E"}</div>
      </div>
      <div class="row" style={{ flexWrap: "nowrap" }}>
        {viewable && <button class="btn small" onClick={() => openInViewer({ path: a.path, kind: a.kind, label: a.label, up: a.up })}><Icon name="eye" size={13} /> View</button>}
        {isMesh && !/\.stl$/i.test(a.path) && (
          <select class="btn small" style={{ width: "auto" }} onChange={(e) => {
            const v = (e.target as HTMLSelectElement).value;
            (e.target as HTMLSelectElement).value = "";
            if (v) useAsInput(v, v === "parametric_cad" ? { source: a.path } : { mesh: a.path });
          }}>
            <option value="">Use in…</option>
            <option value="mesh_to_cad">CAD files</option>
            <option value="game_ready">Game-ready asset</option>
            <option value="auto_rig">Auto-rig</option>
            <option value="parametric_cad">Parametric CAD</option>
          </select>
        )}
        <button class="btn small ghost" title="Show in folder" onClick={() => reveal(a.path)}><Icon name="folder" size={13} /></button>
      </div>
    </div>
  );
}
