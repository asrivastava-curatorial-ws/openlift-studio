import { useState } from "preact/hooks";
import { api, fmtBytes, Json, openExternal, pickPaths } from "../api";
import { go, refreshBackends, refreshProfile, setState, toast, useStore } from "../store";
import { CompatBadge, LicenceBadge, testedLine } from "./common";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";
import { Progress } from "./JobsPage";

const CATEGORY: Record<string, string> = { "3d": "3D generation", reconstruction: "Capture & reconstruction", image: "Images and video", video: "Video",
  cad: "CAD", character: "Characters", graphics: "Graphics", audio: "Audio", language: "Language models", export: "Export & formats", core: "Core" };
const FILTERS: [string, string][] = [["all", "All"], ["installed", "Installed"], ["available", "Available"], ["unfit", "Not for this PC"]];
const isInstalled = (b: Json) => ["installed", "ready", "outdated", "partial"].includes(b.status.state);
const STATE_BADGE: Record<string, [string, string]> = {
  storage_unavailable: ["err", "storage offline"],
  installed: ["ok", "installed"], ready: ["ok", "ready"], not_installed: ["", "not installed"], partial: ["warn", "incomplete"],
  outdated: ["warn", "update available"], unsupported: ["err", "unsupported here"], not_configured: ["warn", "path not set"],
};

export function EnginesPage() {
  const backends = useStore((s) => s.backends);
  const jobs = useStore((s) => s.jobs);
  const settings = useStore((s) => s.settings);
  const system = useStore((s) => s.system);
  const [filter, setFilter] = useState("all");
  const keep = (b: Json) => filter === "all" || (filter === "installed" ? isInstalled(b)
    : filter === "available" ? !isInstalled(b) && b.compat?.level !== "err" : b.compat?.level === "err");
  const shown = backends.filter(keep);
  const gated = backends.filter((b) => b.models?.some((m: Json) => m.gated && m.required)).map((b) => b.title);
  const cats = Object.keys(CATEGORY).filter((c) => shown.some((b) => b.category === c));
  const installedGb = backends.filter((b) => b.status.state === "installed").reduce((a, b) => a + (b.approx_install_gb || 0) + (b.download_gb || 0), 0);
  return (
    <>
      <div class="topbar">
        <h1>Engines</h1>
        <div class="seg small">
          {FILTERS.map(([id, label]) => (
            <div key={id} class={`seg-item ${filter === id ? "active" : ""}`} onClick={() => setFilter(id)}>
              {label} <span class="muted">{backends.filter((b) => id === "all" || (id === "installed" ? isInstalled(b)
                : id === "available" ? !isInstalled(b) && b.compat?.level !== "err" : b.compat?.level === "err")).length}</span></div>
          ))}
        </div>
        <span class="pill right" title="Change where tools and weights are stored in Settings → Storage">
          ≈ {installedGb.toFixed(0)} GB installed
          {system?.storage && <> · <a href="#" onClick={(e) => { e.preventDefault(); go("settings"); }}>{system.storage.custom ? system.storage.path : "default folder"}</a></>}
        </span>
      </div>
      <div class="content">
        <HardwareCard />
        {!settings?.hf_token_set && (
          <div class="callout" style={{ marginBottom: 14 }}>
            {gated.length} engines need a gated model: accept its licence on Hugging Face and add a free access token in{" "}
            <a href="#" onClick={(e) => { e.preventDefault(); go("settings"); }}>Settings</a>. Everything else downloads without an account.
            <div class="muted small" style={{ marginTop: 4 }}>{gated.join(" · ")}</div>
          </div>
        )}
        {cats.length === 0 && <div class="muted" style={{ marginTop: 16 }}>No engines in this view.</div>}
        {cats.map((c) => (
          <div key={c}>
            <div class="section-title">{CATEGORY[c]}</div>
            <div class="col">
              {shown.filter((b) => b.category === c).map((b) => <BackendCard key={b.id} b={b} jobs={jobs} />)}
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
  const backends = useStore((s) => s.backends);
  const [open, setOpen] = useState(false);
  const [sourceOf, setSourceOf] = useState<Json | null>(null);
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
  const install = (label: string) => {
    const c = b.compat;
    if (c?.level === "err" && !confirm(`${b.title}: ${c.label}.\n\n${(c.reasons || []).join("\n")}\n\nIt will probably fail or be very slow on this PC. Install anyway?`)) return;
    run(`/api/backends/${b.id}/install`, "POST", {}, label);
  };
  return (
    <div class="card">
      <div class="card-head" style={{ cursor: "pointer" }} onClick={() => setOpen(!open)}>
        <div class="col" style={{ gap: 2, minWidth: 0 }}>
          <div class="row"><h3>{b.title}</h3><span class={`badge ${cls}`}>{label}</span>
            <CompatBadge c={b.compat} />
            <LicenceBadge cls={b.licence_class} title={b.license_notes || b.license} />
          </div>
          <div class="muted small">{b.summary}</div>
          <div class="row small muted engine-meta">
            <span title={(b.validation?.runs || []).map((r: Json) => `${r.what}: ${Math.round(r.seconds)} s`).join("\n")}>
              <Icon name={b.validation?.status === "validated" ? "check" : "clock"} size={12} /> {testedLine(b.validation)}</span>
            <span>· {b.requires_gpu || (b.compute || []).includes("cuda") ? `${b.min_vram_gb ? `${b.min_vram_gb} GB VRAM min` : "GPU"}${b.recommended_vram_gb ? `, ${b.recommended_vram_gb} GB recommended` : ""}` : "CPU"}
              {(b.compute || []).includes("cpu") && (b.compute || []).includes("cuda") ? " (or CPU)" : ""}</span>
            {b.min_ram_gb ? <span>· {b.min_ram_gb} GB RAM</span> : null}
            {b.base && <span title="It is installed first when it is missing">· built on {backends.find((x) => x.id === b.base)?.title || b.base}</span>}
          </div>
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
            <button class={`btn small ${b.compat?.level === "err" ? "" : "primary"}`} onClick={() => install(`Installing ${b.title}…`)}>
              <Icon name="download" size={13} /> {st === "outdated" ? "Update" : "Install"} (≈{fmtBytes((b.approx_install_gb || 0) + (b.download_gb || 0))})
            </button>
          )}
        </div>
      </div>
      {job && <div style={{ padding: "0 16px 10px" }}><Progress value={job.progress} /><div class="muted small" style={{ marginTop: 4 }}>{job.message}</div></div>}
      {open && (
        <div class="card-body col">
          {b.status.reason && <div class="callout warn">{b.status.reason}</div>}
          {b.compat && b.compat.reasons?.length > 0 && (
            <div class={`callout ${b.compat.level === "err" ? "err" : b.compat.level === "warn" ? "warn" : b.compat.level === "ok" ? "ok" : ""}`}>
              <b>{b.compat.label}</b>{b.compat.reasons.map((r: string) => <div key={r} class="small">{r}</div>)}
            </div>
          )}
          {b.capabilities?.length > 0 && <div class="row">{b.capabilities.map((c: string) => <span key={c} class="chip">{c.replace(/-/g, " ")}</span>)}</div>}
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
                      {m.source?.custom && <span class="badge info" title={`${m.source.repo} @ ${m.source.revision}${m.source.endpoint ? ` from ${m.source.endpoint}` : ""}`}>custom source</span>}
                      {m.status.state === "ready" && m.status.shared && <span class="badge" title="One copy on the disk serves both engines">shared with {m.status.shared}</span>}
                      {m.status.state === "ready" && m.source?.imported_from && <span class="badge" title={m.source.imported_from}>from a folder</span>}
                      {m.description && <div class="muted small">{m.description}</div>}
                      {m.gated && m.status.state !== "ready" && (
                        <div class="small"><a href="#" onClick={(e) => { e.preventDefault(); openExternal(m.accept_url || `https://huggingface.co/${m.repo}`); }}>Accept the licence on Hugging Face →</a></div>
                      )}
                    </td>
                    <td class="muted">{fmtBytes(m.size_gb)}</td>
                    <td class="small">{m.license}</td>
                    <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                      {m.kind === "hf" && (
                        <button class="btn small ghost" title="Download source, or use files you downloaded yourself" onClick={() => setSourceOf(m)}>
                          <Icon name="link" size={13} /></button>
                      )}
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
      {sourceOf && <SourceDialog b={b} m={b.models.find((x: Json) => x.id === sourceOf.id) || sourceOf} onClose={() => setSourceOf(null)} />}
    </div>
  );
}

/** Where one model's weights come from: another repository, revision or mirror server - or files the
 *  user downloaded themselves. */
function SourceDialog({ b, m, onClose }: { b: Json; m: Json; onClose: () => void }) {
  const settings = useStore((s) => s.settings);
  const raw: Json = settings?.model_sources?.[`${b.id}/${m.id}`] || {};
  const [repo, setRepo] = useState<string>(raw.repo || "");
  const [rev, setRev] = useState<string>(raw.revision || "");
  const [endpoint, setEndpoint] = useState<string>(raw.endpoint || "");
  const [busy, setBusy] = useState<"" | "save" | "reset" | "import">("");
  const [browsing, setBrowsing] = useState(false);
  const url = `/api/backends/${b.id}/models/${m.id}`;
  const ready = m.status.state === "ready";
  const act = async (kind: "save" | "reset" | "import", fn: () => Promise<string>) => {
    setBusy(kind);
    try {
      toast("ok", await fn());
      await refreshBackends();
      onClose();
    } catch (e: any) {
      toast("err", e.message);
    } finally {
      setBusy("");
    }
  };
  const save = () => act("save", async () => {
    const r = await api<Json>(`${url}/source`, { method: "PUT", body: { repo, revision: rev, endpoint } });
    const next = ready ? "Remove the current weights (bin icon) and press Get to download them from there." : "Press Get to download from there.";
    return r.custom ? `${m.title} will download from ${r.repo}. ${next}` : `${m.title} uses its default source again.`;
  });
  const reset = () => act("reset", async () => {
    await api(`${url}/source`, { method: "DELETE" });
    return `${m.title} downloads from ${m.repo} again.`;
  });
  const importFrom = (path: string) => act("import", async () => {
    const r = await api<Json>(`${url}/import`, { method: "POST", body: { path } });
    const gb = (r.bytes || 0) / 1024 ** 3;
    const skipped = r.unmatched?.length ? ` Nothing matched ${r.unmatched.join(", ")} (fine if the repository has no such files).` : "";
    return `${m.title}: ${r.files} file${r.files === 1 ? "" : "s"} (${fmtBytes(gb)}) ready to use.${skipped}`;
  });
  const pickFolder = async () => {
    const r = await pickPaths({ directory: true, title: `Folder with the ${m.title} files` });
    if (r === null) setBrowsing(true);
    else if (r.length) importFrom(r[0]);
  };
  const server = (endpoint || settings?.hf_endpoint || "https://huggingface.co").replace(/\/+$/, "");
  const page = `${server}/${repo || m.repo}/tree/${rev || m.revision || "main"}`;
  return (
    <div class="modal-bg" onClick={(e) => e.target === e.currentTarget && !busy && onClose()}>
      <div class="card modal" style={{ width: "min(680px, 92vw)" }}>
        <div class="card-head">
          <Icon name="link" />
          <h2>{m.title}: where the weights come from</h2>
          <button class="btn ghost small right" disabled={!!busy} onClick={onClose}><Icon name="x" /></button>
        </div>
        <div class="card-body col">
          <div class="muted small">
            {b.title} normally downloads these from Hugging Face <code>{m.repo}</code>{m.revision && m.revision !== "main" ? <> at <code>{m.revision}</code></> : null}.
            If they have moved, the site is blocked or a mirror is faster, download them from somewhere else. {b.title} still finds them
            under <code>{m.repo}</code>.
          </div>
          <div class="field">
            <label>Repository</label>
            <input type="text" value={repo} placeholder={m.repo} spellcheck={false} onInput={(e) => setRepo((e.target as HTMLInputElement).value)} />
            <div class="help">owner/name or its huggingface.co address, e.g. a copy of the repository. Empty = {m.repo}.</div>
          </div>
          <div class="row" style={{ alignItems: "flex-start", gap: 12 }}>
            <div class="field" style={{ flex: 1 }}>
              <label>Revision</label>
              <input type="text" value={rev} placeholder={m.revision || "main"} spellcheck={false} onInput={(e) => setRev((e.target as HTMLInputElement).value)} />
              <div class="help">Branch, tag or commit.</div>
            </div>
            <div class="field" style={{ flex: 2 }}>
              <label>Server</label>
              <input type="text" value={endpoint} placeholder={settings?.hf_endpoint || "https://huggingface.co"} spellcheck={false}
                onInput={(e) => setEndpoint((e.target as HTMLInputElement).value)} />
              <div class="help">A Hugging Face mirror, e.g. https://hf-mirror.com. Empty = Settings → Mirror endpoint.</div>
            </div>
          </div>
          <div class="row">
            <button class="btn primary" disabled={!!busy} onClick={save}>{busy === "save" && <span class="spin" />} Save</button>
            {m.source?.custom && <button class="btn" disabled={!!busy} onClick={reset}>{busy === "reset" && <span class="spin" />} Reset to default</button>}
            <button class="btn ghost right" onClick={() => openExternal(page)}><Icon name="link" size={13} /> Open the repository page</button>
          </div>
          <div class="section-title" style={{ marginTop: 8 }}>Or use files you downloaded yourself</div>
          <div class="muted small">
            Download them in a browser, with <code>git clone</code> and <code>git lfs pull</code>, or with{" "}
            <code>hf download {repo || m.repo} --local-dir &lt;folder&gt;</code>, keeping the repository's sub-folders. A Hugging Face
            cache folder (<code>models--…</code>) copied from another computer works too. The files are linked or copied into OpenLift's
            storage, so the folder can be removed afterwards.
          </div>
          <div class="small">Files needed:{" "}
            {m.allow_patterns?.length ? m.allow_patterns.map((p: string) => <code key={p} style={{ marginRight: 6 }}>{p}</code>) : "all files of the repository"}
            {" "}({fmtBytes(m.size_gb || 0)})</div>
          <div class="row">
            <button class="btn" disabled={!!busy} onClick={pickFolder}>
              {busy === "import" ? <span class="spin" /> : <Icon name="folder" size={13} />} Use files from a folder…</button>
            {busy === "import" && <span class="muted small">Adding the files… large files take a while when the folder is on another drive.</span>}
          </div>
        </div>
      </div>
      {browsing && <FsBrowser directory onDone={(p) => { setBrowsing(false); if (p?.length) importFrom(p[0]); }} />}
    </div>
  );
}


/** What this PC has: tier, GPUs, CPU, RAM, compute backends, precisions, CUDA, free space. */
function HardwareCard() {
  const profile = useStore((s) => s.profile);
  const [busy, setBusy] = useState(false);
  if (!profile) return null;
  const recheck = async () => {
    setBusy(true);
    try {
      await refreshProfile(true);
      await refreshBackends();
      toast("ok", "Hardware checked again");
    } catch (e: any) { toast("err", e.message); } finally { setBusy(false); }
  };
  const ack = async () => {
    try { setState({ profile: await api("/api/system/profile/ack", { method: "POST" }) }); } catch (e: any) { toast("err", e.message); }
  };
  const yes = (ok: boolean, label: string, title?: string) => <span class={`chip ${ok ? "on" : "off"}`} title={title}>{ok ? "✓" : "–"} {label}</span>;
  const pr = profile.precision || {};
  return (
    <div class="card hw-card">
      <div class="card-head">
        <Icon name="monitor" />
        <h2>This PC</h2>
        <span class="badge info" title="The tier decides which engines OpenLift recommends">{profile.tier.label}</span>
        <button class="btn small right" disabled={busy} onClick={recheck}>{busy ? <span class="spin" /> : <Icon name="refresh" size={13} />} Check again</button>
      </div>
      {profile.changed && (
        <div class="callout warn" style={{ margin: "12px 16px 0" }}>
          Hardware changed since last time{profile.previous?.gpu ? ` (was ${profile.previous.gpu}, ${profile.previous.ram_gb} GB RAM)` : ""}.
          Compatibility below is for the new hardware. <button class="btn small" onClick={ack}>OK</button>
        </div>
      )}
      <div class="card-body hw-grid">
        <dl class="kv compact">
          <dt>GPU{profile.gpus.length > 1 ? "s" : ""}</dt>
          <dd>{profile.gpus.length ? profile.gpus.map((g: Json) => (
            <div key={`${g.vendor}${g.index}${g.bus}`}>{g.name}{g.vram_mb ? ` · ${(g.vram_mb / 1024).toFixed(0)} GB` : g.integrated ? " · shared memory" : ""}
              {g.compute_capability ? <span class="muted"> · compute {g.compute_capability}</span> : null}
              {g.driver ? <span class="muted"> · driver {g.driver}</span> : null}</div>)) : "none found"}</dd>
          <dt>CPU</dt><dd>{profile.cpu.name}{profile.cpu.cores ? ` · ${profile.cpu.cores} cores` : ""}{profile.cpu.threads ? ` / ${profile.cpu.threads} threads` : ""}</dd>
          <dt>RAM</dt><dd>{profile.ram.total_gb} GB ({profile.ram.available_gb} GB free)</dd>
          <dt>System</dt><dd>{profile.os.name} {profile.os.release}</dd>
          {profile.cuda?.driver_supports && <><dt>CUDA</dt><dd>driver supports {profile.cuda.driver_supports}
            {profile.cuda.toolkits?.length ? ` · toolkit ${profile.cuda.toolkits.map((t: Json) => t.version).join(", ")}` : " · no toolkit (needed to build some engines)"}</dd></>}
          {profile.disk?.storage && <><dt>Storage</dt><dd>{profile.disk.storage.free_gb} GB free of {profile.disk.storage.total_gb} GB</dd></>}
        </dl>
        <div class="col">
          <div class="muted small">Compute</div>
          <div class="row">{yes(profile.backends.cuda, "NVIDIA CUDA")}{yes(profile.backends.rocm, "AMD ROCm", "Detected; no OpenLift engine uses ROCm yet")}
            {yes(profile.backends.xpu, "Intel XPU", "Detected; no OpenLift engine uses Intel XPU yet")}{yes(true, "CPU")}</div>
          <div class="muted small">Precision ({pr.device === "gpu" ? "GPU" : "CPU"})</div>
          <div class="row">{yes(pr.fp16, "FP16")}{yes(pr.bf16, "BF16")}{yes(pr.int8, "INT8")}
            {yes(pr.fp8, "FP8", pr.fp8 ? "" : "Needs an RTX 40-series / Ada or newer; FP8 weights still save memory here, without the speed-up")}{yes(pr.fp4, "FP4")}</div>
        </div>
      </div>
    </div>
  );
}
