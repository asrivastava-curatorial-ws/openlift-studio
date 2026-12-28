import { useEffect, useMemo, useState } from "preact/hooks";
import { api, fmtDuration, isTauri, Json, openExternal, pickPaths, reveal } from "../api";
import { go, refreshSettings, setState, toast, useStore } from "../store";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";
import { Progress } from "./JobsPage";

const EDITABLE = ["torch_variant", "torch_index_base", "pypi_index_url", "hf_endpoint", "lichtfeld_path", "cuda_home",
  "allow_private_cuda_toolkit", "gpu_index", "max_build_jobs", "output_dir"] as const;

function pick(s: Json | null): Json {
  const o: Json = {};
  if (s) EDITABLE.forEach((k) => (o[k] = s[k]));
  return o;
}

/** Text field with a Browse… button (native dialog in the desktop app, in-app browser otherwise). */
function PathField({ value, onChange, directory, placeholder }: {
  value: string; onChange: (v: string) => void; directory?: boolean; placeholder?: string;
}) {
  const [browsing, setBrowsing] = useState(false);
  const browse = async () => {
    const r = await pickPaths({ directory });
    if (r === null) setBrowsing(true);
    else if (r.length) onChange(r[0]);
  };
  return (
    <div class="inline">
      <input type="text" value={value} placeholder={placeholder} spellcheck={false}
        onInput={(e) => onChange((e.target as HTMLInputElement).value)} />
      <button class="btn small" onClick={browse}><Icon name="folder" size={13} /> Browse</button>
      {browsing && <FsBrowser directory={directory} onDone={(p) => { setBrowsing(false); if (p?.length) onChange(p[0]); }} />}
    </div>
  );
}


const CAT_COLORS: Record<string, string> = { envs: "var(--accent)", models: "var(--success)", src: "var(--purple)",
  python: "var(--warn)", cache: "var(--muted)", jobs: "#f78166" };

export function fmtSize(n: number): string {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(u.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  const v = n / 1024 ** i;
  return `${v >= 100 || i < 2 ? v.toFixed(0) : v.toFixed(1)} ${u[i]}`;
}

/** Where the big things live; changing it moves them (or starts fresh there). */
function StorageSection() {
  const system = useStore((s) => s.system);
  const jobs = useStore((s) => s.jobs);
  const [info, setInfo] = useState<Json | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const [plan, setPlan] = useState<Json | null>(null);
  const [mode, setMode] = useState<"move" | "fresh">("move");
  const [includeJobs, setIncludeJobs] = useState(true);
  const [deleteOld, setDeleteOld] = useState(false);
  const [busy, setBusy] = useState(false);
  const moving = Object.values(jobs).find((j) => j.kind === "maintenance" && (j.status === "running" || j.status === "queued"));

  const load = () => api("/api/storage").then(setInfo).catch(() => setInfo(null));
  useEffect(() => { load(); }, [system?.storage?.path, system?.storage?.available, moving?.status]);

  const check = async (path: string, inc = includeJobs) => {
    try {
      const p = await api("/api/storage/check", { method: "POST", body: { path, include_jobs: inc } });
      setPlan(p);
      setMode("move");
      setDeleteOld(false);
    } catch (e: any) { toast("err", e.message); }
  };
  const choose = async () => {
    const r = await pickPaths({ directory: true, title: "Choose a folder for tools, weights and results" });
    if (r === null) setBrowsing(true);
    else if (r.length) check(r[0]);
  };
  const start = async () => {
    if (!plan) return;
    setBusy(true);
    try {
      const job = await api("/api/storage/change", { method: "POST",
        body: { path: plan.target, mode: plan.adopt ? "adopt" : mode, include_jobs: includeJobs, delete_old: deleteOld } });
      setPlan(null);
      setState((s) => ({ jobs: { ...s.jobs, [job.id]: job }, selectedJob: job.id }));
      toast("info", mode === "move" && !plan.adopt ? "Moving the storage folder…" : "Switching the storage folder…");
    } catch (e: any) { toast("err", e.message); } finally { setBusy(false); }
  };

  if (!info) return null;
  const usage: Record<string, number> = info.usage || {};
  const total = Object.values(usage).reduce((a, b) => a + b, 0);
  const toolBytes = plan ? plan.move_bytes - plan.jobs_bytes : 0;
  return (
    <>
      <div class="section-title">Storage</div>
      <div class="card"><div class="card-body col">
        <div class="row" style={{ flexWrap: "nowrap", alignItems: "flex-start" }}>
          <div class="col" style={{ gap: 4, minWidth: 0, flex: 1 }}>
            <div style={{ wordBreak: "break-all" }}>
              <b>{info.path}</b>{" "}
              {info.custom ? <span class="badge info">your folder</span> : <span class="badge">default</span>}{" "}
              {!info.available && <span class="badge err">not available</span>}
            </div>
            <div class="muted small">
              {info.available ? `${fmtSize(info.free_bytes)} free on this drive · ${fmtSize(total)} used by OpenLift`
                : "The folder is missing — is its drive connected?"}
            </div>
          </div>
          {info.available && <button class="btn small ghost" title="Open the folder" onClick={() => reveal(info.path)}><Icon name="folder" size={13} /></button>}
          <button class="btn" disabled={!!moving || !!info.busy} onClick={choose}><Icon name="folder" size={13} /> Change…</button>
        </div>
        {moving && (
          <div class="col" style={{ gap: 6 }}>
            <Progress value={moving.progress} />
            <div class="row small muted" style={{ flexWrap: "nowrap" }}>
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{moving.message}</span>
              <a href="#" class="right" onClick={(e) => { e.preventDefault(); setState({ selectedJob: moving.id }); go("jobs"); }}>details</a>
            </div>
          </div>
        )}
        {total > 0 && (
          <div class="col" style={{ gap: 6 }}>
            <div style={{ display: "flex", height: 8, borderRadius: 4, overflow: "hidden", background: "var(--bg-3)" }}>
              {Object.entries(usage).filter(([, v]) => v > 0).map(([k, v]) => (
                <div key={k} title={`${info.titles?.[k] || k}: ${fmtSize(v)}`} style={{ width: `${(v / total) * 100}%`, background: CAT_COLORS[k] }} />
              ))}
            </div>
            <div class="row small" style={{ gap: 14 }}>
              {Object.entries(usage).filter(([, v]) => v > 0).map(([k, v]) => (
                <span key={k} class="row" style={{ gap: 6 }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: CAT_COLORS[k], display: "inline-block" }} />
                  {info.titles?.[k] || k} <span class="muted">{fmtSize(v)}</span>
                </span>
              ))}
            </div>
          </div>
        )}
        <div class="help" style={{ marginTop: 0 }}>
          Everything the Models page downloads — tool environments, their Python runtimes, model weights and download
          caches — plus job results (unless you set a separate job output folder below). Settings, logs and the app's own
          runtime always stay in {system?.data_dir}, so OpenLift still starts when this drive is unplugged.
        </div>
      </div></div>

      {browsing && <FsBrowser directory onDone={(p) => { setBrowsing(false); if (p?.length) check(p[0]); }} />}
      {plan && (
        <div class="modal-bg" onClick={(e) => e.target === e.currentTarget && setPlan(null)}>
          <div class="card modal">
            <div class="card-head"><h2>{plan.to_default ? "Back to the default folder" : plan.adopt ? "Use an existing storage folder" : "New storage folder"}</h2></div>
            <div class="card-body col">
              <div style={{ wordBreak: "break-all" }}>
                <b>{plan.target}</b>
                {plan.target !== plan.picked && !plan.to_default && (
                  <div class="muted small">A new <code>openlift-studio</code> folder inside the one you chose, because it already has other files.</div>
                )}
              </div>
              {plan.problems.map((p: string) => <div key={p} class="callout err">{p}</div>)}
              {plan.notes.map((n: string) => <div key={n} class="callout">{n}</div>)}
              {plan.ok && !plan.adopt && (
                <>
                  <label class="check">
                    <input type="radio" name="smode" checked={mode === "move"} onChange={() => setMode("move")} />
                    <span><b>Move everything there</b> — installed tools keep working; nothing is downloaded again.</span>
                  </label>
                  {mode === "move" && (
                    <div class="help" style={{ marginLeft: 26, marginTop: -4 }}>
                      {plan.move_bytes === 0 ? "Nothing to move yet."
                        : plan.fast ? `${fmtSize(plan.move_bytes)} on the same drive: this takes seconds.`
                        : `${fmtSize(plan.copy_bytes)} to copy · ${fmtSize(plan.free_bytes)} free there · about ${fmtDuration(Math.max(plan.eta_s, 5))}.`}
                    </div>
                  )}
                  <label class="check">
                    <input type="radio" name="smode" checked={mode === "fresh"} onChange={() => setMode("fresh")} />
                    <span><b>Start empty there</b> — install tools and weights again when you need them.</span>
                  </label>
                  {mode === "fresh" && toolBytes > 0 && (
                    <label class="check small" style={{ marginLeft: 26 }}>
                      <input type="checkbox" checked={deleteOld} onChange={(e) => setDeleteOld((e.target as HTMLInputElement).checked)} />
                      Delete the old tools and weights ({fmtSize(toolBytes)}) to free that space
                    </label>
                  )}
                </>
              )}
              {plan.ok && plan.jobs_bytes > 0 && (
                <label class="check">
                  <input type="checkbox" checked={includeJobs} onChange={(e) => { const v = (e.target as HTMLInputElement).checked; setIncludeJobs(v); check(plan.picked, v); }} />
                  <span>Also move existing job results ({fmtSize(plan.jobs_bytes)})</span>
                </label>
              )}
              {plan.ok && mode === "move" && plan.move_bytes > 0 && (
                <table class="table small">
                  <tbody>
                    {Object.entries(plan.by_category as Record<string, number>).filter(([, v]) => v > 0).map(([k, v]) => (
                      <tr key={k}><td>{info.titles?.[k] || k}</td><td class="muted" style={{ textAlign: "right" }}>{fmtSize(v)}</td></tr>
                    ))}
                  </tbody>
                </table>
              )}
              {plan.ok && (
                <div class="muted small">
                  Jobs can't run while this happens. Afterwards every installed tool is checked in its new place; any that
                  fail are marked for a one-click reinstall. If anything goes wrong before the switch, the old folder stays exactly as it was.
                </div>
              )}
            </div>
            <div class="row" style={{ padding: "12px 16px", justifyContent: "flex-end", borderTop: "1px solid var(--border)" }}>
              <button class="btn" onClick={() => setPlan(null)}>Cancel</button>
              <button class="btn primary" disabled={!plan.ok || busy} onClick={start}>
                {plan.adopt ? "Use this folder" : mode === "move" ? (plan.to_default ? "Move back" : "Move") : "Switch"}
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

export function SettingsPage() {
  const settings = useStore((s) => s.settings);
  const system = useStore((s) => s.system);
  const [draft, setDraft] = useState<Json>(pick(settings));
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const saved = useMemo(() => JSON.stringify(pick(settings)), [settings]);
  const dirty = JSON.stringify(draft) !== saved;
  // Accept outside changes (another window, CLI) when there are no local edits.
  useEffect(() => { if (!dirty) setDraft(pick(settings)); }, [saved]);
  const set = (k: string, v: any) => setDraft((d) => ({ ...d, [k]: v }));

  const save = async (body: Json, msg: string) => {
    setBusy(true);
    try {
      await api("/api/settings", { method: "PUT", body });
      await refreshSettings();
      toast("ok", msg);
      return true;
    } catch (e: any) {
      toast("err", e.message);
      return false;
    } finally { setBusy(false); }
  };
  if (!settings || !system) return null;
  const gpus: Json[] = system.gpus || [];

  return (
    <>
      <div class="topbar">
        <h1>Settings</h1>
        <div class="row right">
          {dirty && <span class="muted small">Unsaved changes</span>}
          <button class="btn" disabled={!dirty || busy} onClick={() => setDraft(JSON.parse(saved))}>Revert</button>
          <button class="btn primary" disabled={!dirty || busy} onClick={() => save(draft, "Settings saved")}>Save</button>
        </div>
      </div>
      <div class="content" style={{ maxWidth: 900 }}>
        <StorageSection />

        <div class="section-title">Hugging Face</div>
        <div class="card"><div class="card-body">
          <div class="field">
            <label>Access token {settings.hf_token_set ? <span class="badge ok">saved</span> : <span class="badge">not set</span>}</label>
            <div class="inline" style={{ gridTemplateColumns: "1fr auto auto" }}>
              <input type="password" value={token} placeholder={settings.hf_token_set ? "•••••••• (saved — paste a new one to replace)" : "hf_…"}
                autocomplete="off" spellcheck={false} onInput={(e) => setToken((e.target as HTMLInputElement).value)} />
              <button class="btn small primary" disabled={!token.trim() || busy}
                onClick={async () => { if (await save({ hf_token: token.trim() }, "Token saved")) setToken(""); }}>Save token</button>
              <button class="btn small" disabled={!settings.hf_token_set || busy} onClick={() => save({ hf_token: "" }, "Token removed")}>Remove</button>
            </div>
            <div class="help">
              Only needed for gated weights (marked "gated" in Engines, for example Meta's DINOv3 for TRELLIS.2). Create a free <i>read</i> token at{" "}
              <a href="#" onClick={(e) => { e.preventDefault(); openExternal("https://huggingface.co/settings/tokens"); }}>huggingface.co/settings/tokens</a>.
              It is stored only on this computer, readable by your user account alone, and never sent anywhere except Hugging Face.
            </div>
          </div>
          <div class="field" style={{ marginBottom: 0 }}>
            <label>Mirror endpoint</label>
            <input type="text" value={draft.hf_endpoint} placeholder="https://huggingface.co (default)" spellcheck={false}
              onInput={(e) => set("hf_endpoint", (e.target as HTMLInputElement).value)} />
            <div class="help">Optional. Use a Hugging Face mirror if huggingface.co is slow or blocked on your network.</div>
          </div>
        </div></div>

        <div class="section-title">Python packages</div>
        <div class="card"><div class="card-body">
          <div class="field">
            <label>PyTorch build</label>
            <select value={draft.torch_variant} onChange={(e) => set("torch_variant", (e.target as HTMLSelectElement).value)}>
              <option value="cuda">NVIDIA CUDA 12.4 wheels (recommended)</option>
              <option value="cpu">CPU-only wheels (no GPU — very slow, testing only)</option>
              <option value="pypi">Default PyPI wheels</option>
            </select>
            <div class="help">Changing this marks installed tools as needing an update; reinstall them from Models.</div>
          </div>
          <div class="field">
            <label>PyTorch wheel index</label>
            <input type="text" value={draft.torch_index_base} spellcheck={false} onInput={(e) => set("torch_index_base", (e.target as HTMLInputElement).value)} />
          </div>
          <div class="field" style={{ marginBottom: 0 }}>
            <label>PyPI mirror</label>
            <input type="text" value={draft.pypi_index_url} placeholder="https://pypi.org/simple (default)" spellcheck={false}
              onInput={(e) => set("pypi_index_url", (e.target as HTMLInputElement).value)} />
            <div class="help">Optional, e.g. a local devpi or bandersnatch mirror for offline sites.</div>
          </div>
        </div></div>

        <div class="section-title">GPU and CUDA</div>
        <div class="card"><div class="card-body">
          <div class="field">
            <label>GPU used for jobs</label>
            <select value={String(draft.gpu_index)} onChange={(e) => set("gpu_index", Number((e.target as HTMLSelectElement).value))} disabled={gpus.length < 2}>
              {gpus.length === 0 && <option value="0">No NVIDIA GPU detected</option>}
              {gpus.map((g) => <option key={g.index} value={String(g.index)}>#{g.index} {g.name} · {(g.memory_mb / 1024).toFixed(0)} GB</option>)}
            </select>
          </div>
          <div class="field">
            <label>CUDA toolkit folder</label>
            <PathField directory value={draft.cuda_home} onChange={(v) => set("cuda_home", v)}
              placeholder={system.nvcc ? `${system.nvcc.cuda_home} (auto-detected)` : "auto-detect (CUDA_HOME, /usr/local/cuda, PATH)"} />
            <div class="help">Some tools compile small CUDA extensions once, at install time. {system.nvcc
              ? `Found nvcc ${system.nvcc.version}.` : "No nvcc found on this computer."}</div>
          </div>
          <div class="field">
            <label class="check">
              <input type="checkbox" checked={draft.allow_private_cuda_toolkit} onChange={(e) => set("allow_private_cuda_toolkit", (e.target as HTMLInputElement).checked)} />
              Use a private CUDA compiler when none is installed
            </label>
            <div class="help">Built from NVIDIA's PyPI packages (a few hundred MB, mostly shared with PyTorch) inside the tool's own environment.</div>
          </div>
          <div class="field" style={{ marginBottom: 0 }}>
            <label>Parallel compile jobs</label>
            <input type="number" min={0} max={64} value={draft.max_build_jobs} style={{ width: 120 }}
              onInput={(e) => set("max_build_jobs", Math.max(0, Number((e.target as HTMLInputElement).value) || 0))} />
            <div class="help">0 = automatic (limited by RAM: nvcc needs about 2.5 GB per job).</div>
          </div>
        </div></div>

        <div class="section-title">Engines and output</div>
        <div class="card"><div class="card-body">
          <div class="field">
            <label>LichtFeld Studio executable (optional)</label>
            <PathField value={draft.lichtfeld_path} onChange={(v) => set("lichtfeld_path", v)} placeholder="Not set — the built-in gsplat engine is used" />
            <div class="help">If you already use LichtFeld Studio, OpenLift can train with it instead of gsplat. Nothing else needs it.</div>
          </div>
          <div class="field" style={{ marginBottom: 0 }}>
            <label>Job output folder</label>
            <PathField directory value={draft.output_dir} onChange={(v) => set("output_dir", v)} placeholder={`${system.storage?.results || system.data_dir + "/jobs"} (default)`} />
          </div>
        </div></div>

        <div class="section-title">This computer</div>
        <div class="card"><div class="card-body">
          <dl class="kv">
            <dt>System</dt><dd>{system.os} {system.os_release} ({system.arch})</dd>
            <dt>CPU / RAM</dt><dd>{system.cpu_count} threads · {system.ram_gb?.toFixed(0)} GB RAM</dd>
            <dt>GPU</dt><dd>{gpus.length ? gpus.map((g) => `${g.name} — ${(g.memory_mb / 1024).toFixed(1)} GB, compute ${g.compute_capability}, driver ${g.driver}`).join("; ") : "none detected (nvidia-smi not found)"}</dd>
            <dt>CUDA toolkit</dt><dd>{system.nvcc ? `${system.nvcc.version} — ${system.nvcc.nvcc}` : "not installed"}</dd>
            <dt>C++ compiler</dt><dd>{system.gcc || "not found"}</dd>
            <dt>ffmpeg</dt><dd>{system.ffmpeg || "not found (a bundled copy is used for video)"}</dd>
            <dt>git</dt><dd>{system.git || "not found"}</dd>
            <dt>Free disk</dt><dd>{system.disk_free_gb != null ? `${system.disk_free_gb.toFixed(0)} GB` : "?"}</dd>
            <dt>Data folder</dt><dd>{system.data_dir} <a href="#" onClick={(e) => { e.preventDefault(); reveal(system.data_dir); }}>open</a></dd>
            <dt>Storage folder</dt><dd>{system.storage?.path}{system.storage && !system.storage.custom ? " (same as data)" : ""}</dd>
            <dt>Environment manager</dt><dd>{system.uv}</dd>
            <dt>Worker</dt><dd>OpenLift worker {system.worker_version} on Python {system.worker_python}{isTauri() ? "" : " (browser mode)"}</dd>
          </dl>
        </div></div>
      </div>
    </>
  );
}

const APP_LIBS: { name: string; url: string; license: string; role: string }[] = [
  { name: "Tauri", url: "https://tauri.app", license: "MIT / Apache-2.0", role: "desktop shell" },
  { name: "Preact", url: "https://preactjs.com", license: "MIT", role: "user interface" },
  { name: "three.js", url: "https://threejs.org", license: "MIT", role: "3D viewer" },
  { name: "Spark", url: "https://sparkjs.dev", license: "MIT", role: "Gaussian splat rendering" },
  { name: "JetBrains Mono", url: "https://www.jetbrains.com/lp/mono/", license: "OFL-1.1", role: "typeface" },
  { name: "FastAPI", url: "https://fastapi.tiangolo.com", license: "MIT", role: "local worker API" },
  { name: "uv", url: "https://github.com/astral-sh/uv", license: "MIT / Apache-2.0", role: "Python environments" },
  { name: "huggingface_hub", url: "https://github.com/huggingface/huggingface_hub", license: "Apache-2.0", role: "weight downloads" },
];

export function AboutPage() {
  const backends = useStore((s) => s.backends);
  const system = useStore((s) => s.system);
  const upstream = new Map<string, Json>();
  backends.forEach((b) => b.upstream.forEach((u: Json) => {
    if (!upstream.has(u.name)) upstream.set(u.name, { ...u, used: [b.title], nc: b.non_commercial });
    else upstream.get(u.name)!.used.push(b.title);
  }));
  const nc = backends.filter((b) => b.non_commercial);
  return (
    <>
      <div class="topbar"><h1>About</h1></div>
      <div class="content" style={{ maxWidth: 900 }}>
        <div class="card"><div class="card-body row" style={{ gap: 18, flexWrap: "nowrap" }}>
          <img src="./icon.svg" alt="" width={64} height={64} />
          <div class="col" style={{ gap: 4 }}>
            <h2 style={{ margin: 0 }}>OpenLift Studio {system?.worker_version}</h2>
            <div class="muted">Photos, video and single images to Gaussian splats, 4D splats, textured meshes, stereo video, CAD and game-ready assets — on your own GPU, offline after setup.</div>
            <div class="row small">
              <span class="badge">GPL-3.0-or-later</span>
              <a href="#" onClick={(e) => { e.preventDefault(); openExternal("https://github.com/asrivastava-curatorial-ws/openlift-studio"); }}>
                <Icon name="link" size={12} /> github.com/asrivastava-curatorial-ws/openlift-studio</a>
            </div>
          </div>
        </div></div>

        {nc.length > 0 && (
          <div class="callout warn" style={{ marginTop: 14 }}>
            Licence check before commercial use: {nc.map((b) => b.title).join(", ")} {nc.length === 1 ? "includes" : "include"} code or weights
            licensed for non-commercial or research use only. Details are on each tool's card in Models.
          </div>
        )}

        <div class="section-title">Research projects it runs (unmodified, pinned versions)</div>
        <div class="card"><table class="table">
          <thead><tr><th>Project</th><th>Version</th><th>Licence</th><th>Used by</th></tr></thead>
          <tbody>
            {[...upstream.values()].sort((a, b) => a.name.localeCompare(b.name)).map((u) => (
              <tr key={u.name}>
                <td><a href="#" onClick={(e) => { e.preventDefault(); openExternal(u.url); }}>{u.name}</a></td>
                <td class="muted">{u.version}</td>
                <td>{u.license}</td>
                <td class="muted small">{u.used.join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table></div>

        <div class="section-title">Built with</div>
        <div class="card"><table class="table">
          <tbody>
            {APP_LIBS.map((l) => (
              <tr key={l.name}>
                <td><a href="#" onClick={(e) => { e.preventDefault(); openExternal(l.url); }}>{l.name}</a></td>
                <td class="muted">{l.role}</td>
                <td>{l.license}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p class="muted small" style={{ marginTop: 14 }}>
          Model weights are downloaded from their original publishers on Hugging Face and keep their own licences.
          OpenLift never uploads your photos, videos or models anywhere.
        </p>
      </div>
    </>
  );
}
