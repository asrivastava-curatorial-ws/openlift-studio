import { useState } from "preact/hooks";
import { api, fmtBytes, Json, openExternal } from "../api";
import { go, refreshBackends, setState, toast, useStore } from "../store";
import { Icon } from "./Icon";
import { Progress } from "./JobsPage";

const CATEGORY: Record<string, string> = { core: "Core", reconstruction: "Reconstruction", generative: "Generative (one image)",
  stereo: "Stereo", cad: "CAD", game: "Games & engines" };
const STATE_BADGE: Record<string, [string, string]> = {
  storage_unavailable: ["err", "storage offline"],
  installed: ["ok", "installed"], ready: ["ok", "ready"], not_installed: ["", "not installed"], partial: ["warn", "incomplete"],
  outdated: ["warn", "update available"], unsupported: ["err", "unsupported here"], not_configured: ["warn", "path not set"],
};

export function ModelsPage() {
  const backends = useStore((s) => s.backends);
  const jobs = useStore((s) => s.jobs);
  const settings = useStore((s) => s.settings);
  const system = useStore((s) => s.system);
  const cats = Object.keys(CATEGORY).filter((c) => backends.some((b) => b.category === c));
  const installedGb = backends.filter((b) => b.status.state === "installed").reduce((a, b) => a + (b.approx_install_gb || 0) + (b.download_gb || 0), 0);
  return (
    <>
      <div class="topbar">
        <h1>Models</h1>
        <span class="muted">Each tool gets its own isolated environment; weights download once and then work offline.</span>
        <span class="pill right" title="Change where tools and weights are stored in Settings → Storage">
          ≈ {installedGb.toFixed(0)} GB installed
          {system?.storage && <> · <a href="#" onClick={(e) => { e.preventDefault(); go("settings"); }}>{system.storage.custom ? system.storage.path : "default folder"}</a></>}
        </span>
      </div>
      <div class="content">
        {!settings?.hf_token_set && (
          <div class="callout" style={{ marginBottom: 14 }}>
            TRELLIS.2 needs one gated model (DINOv3). Accept its licence on Hugging Face and add a free access token in{" "}
            <a href="#" onClick={(e) => { e.preventDefault(); go("settings"); }}>Settings</a>. Everything else downloads without an account.
          </div>
        )}
        {cats.map((c) => (
          <div key={c}>
            <div class="section-title">{CATEGORY[c]}</div>
            <div class="col">
              {backends.filter((b) => b.category === c).map((b) => <BackendCard key={b.id} b={b} jobs={jobs} />)}
            </div>
          </div>
        ))}
      </div>
    </>
  );
}

function activeInstall(jobs: Record<string, Json>, id: string): Json | undefined {
  return Object.values(jobs).find((j) => j.kind === "install" && j.params?.backend === id && (j.status === "running" || j.status === "queued"));
}

function BackendCard({ b, jobs }: { b: Json; jobs: Record<string, Json> }) {
  const [open, setOpen] = useState(false);
  const st = b.status.state as string;
  const [cls, label] = STATE_BADGE[st] || ["", st];
  const job = activeInstall(jobs, b.id);
  const run = async (path: string, method = "POST", body?: any, msg?: string) => {
    try {
      const r = await api(path, { method, body });
      if (msg) toast("info", msg);
      if (r?.id) setState({ selectedJob: r.id });
      await refreshBackends();
    } catch (e: any) { toast("err", e.message); }
  };
  const missingModels = b.models.filter((m: Json) => (m.required || m.default) && m.status.state !== "ready");
  return (
    <div class="card">
      <div class="card-head" style={{ cursor: "pointer" }} onClick={() => setOpen(!open)}>
        <div class="col" style={{ gap: 2, minWidth: 0 }}>
          <div class="row"><h3>{b.title}</h3><span class={`badge ${cls}`}>{label}</span>
            {b.non_commercial && <span class="badge warn" title={b.license_notes}>non-commercial parts</span>}
            {b.requires_gpu && <span class={`badge ${b.fit.state === "ok" ? "" : b.fit.state === "tight" ? "warn" : "err"}`} title={b.fit.label}>{b.fit.label}</span>}
          </div>
          <div class="muted small">{b.summary}</div>
        </div>
        <div class="row right" style={{ flexWrap: "nowrap" }} onClick={(e) => e.stopPropagation()}>
          {b.external ? (
            <button class="btn small" onClick={() => go("settings")}>Set path</button>
          ) : job ? (
            <button class="btn small" onClick={() => { setState({ selectedJob: job.id }); go("jobs"); }}><span class="spin" /> {Math.round(job.progress * 100)}%</button>
          ) : st === "installed" ? (
            missingModels.length ? <button class="btn small primary" onClick={() => run(`/api/backends/${b.id}/install`, "POST", { env: false }, "Downloading weights…")}>
              <Icon name="download" size={13} /> Get weights ({fmtBytes(missingModels.reduce((a: number, m: Json) => a + m.size_gb, 0))})</button>
              : <span class="badge ok"><Icon name="check" size={12} /> ready</span>
          ) : st === "unsupported" || st === "storage_unavailable" ? null : (
            <button class="btn small primary" onClick={() => run(`/api/backends/${b.id}/install`, "POST", {}, `Installing ${b.title}…`)}>
              <Icon name="download" size={13} /> {st === "outdated" ? "Update" : "Install"} (≈{fmtBytes((b.approx_install_gb || 0) + (b.download_gb || 0))})
            </button>
          )}
        </div>
      </div>
      {job && <div style={{ padding: "0 16px 10px" }}><Progress value={job.progress} /><div class="muted small" style={{ marginTop: 4 }}>{job.message}</div></div>}
      {open && (
        <div class="card-body col">
          {b.status.reason && <div class="callout warn">{b.status.reason}</div>}
          {b.license_notes && <div class="callout warn">{b.license_notes}</div>}
          {b.notes?.map((n: string) => <div key={n} class="muted small">• {n}</div>)}
          <table class="table">
            <thead><tr><th>Upstream</th><th>Version</th><th>Licence</th></tr></thead>
            <tbody>
              {b.upstream.map((u: Json) => (
                <tr key={u.name}><td><a href="#" onClick={(e) => { e.preventDefault(); openExternal(u.url); }}>{u.name}</a></td><td class="muted">{u.version}</td><td>{u.license}</td></tr>
              ))}
            </tbody>
          </table>
          {b.models.length > 0 && (
            <table class="table">
              <thead><tr><th>Weights</th><th>Size</th><th>Licence</th><th /></tr></thead>
              <tbody>
                {b.models.map((m: Json) => (
                  <tr key={m.id}>
                    <td>{m.title} {m.gated && <span class="badge warn">gated</span>} {!m.required && <span class="badge">optional</span>}
                      {m.description && <div class="muted small">{m.description}</div>}
                      {m.gated && m.status.state !== "ready" && (
                        <div class="small"><a href="#" onClick={(e) => { e.preventDefault(); openExternal(m.accept_url || `https://huggingface.co/${m.repo}`); }}>Accept the licence on Hugging Face →</a></div>
                      )}
                    </td>
                    <td class="muted">{fmtBytes(m.size_gb)}</td>
                    <td class="small">{m.license}</td>
                    <td style={{ textAlign: "right" }}>
                      {m.status.state === "ready" ? (
                        <button class="btn small ghost" title="Remove weights" onClick={() => confirm(`Remove ${m.title}?`) && run(`/api/backends/${b.id}/models/${m.id}`, "DELETE")}><Icon name="trash" size={13} /></button>
                      ) : (
                        <button class="btn small" disabled={!!job || (m.kind === "adapter" && st !== "installed")}
                          onClick={() => run(`/api/backends/${b.id}/models/${m.id}/download`, "POST", undefined, `Downloading ${m.title}…`)}>
                          <Icon name="download" size={13} /> Get</button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {!b.external && (st === "installed" || st === "outdated" || st === "partial") && (
            <div class="row">
              <button class="btn small" disabled={!!job} onClick={() => run(`/api/backends/${b.id}/install`, "POST", {}, "Reinstalling…")}><Icon name="refresh" size={13} /> Reinstall</button>
              <button class="btn small danger" disabled={!!job} onClick={() => confirm(`Remove the ${b.title} environment? Downloaded weights are kept.`) && run(`/api/backends/${b.id}/uninstall`)}><Icon name="trash" size={13} /> Remove environment</button>
              {b.status.installed_at && <span class="muted small right">installed {new Date(b.status.installed_at * 1000).toLocaleDateString()}</span>}
            </div>
          )}
          {b.step_titles?.length > 0 && <details><summary>Install steps ({b.step_titles.length})</summary>
            <ol class="muted small">{b.step_titles.map((t: string, i: number) => <li key={i}>{t}</li>)}</ol></details>}
        </div>
      )}
    </div>
  );
}
