import { useEffect, useState } from "preact/hooks";
import { api, browserConn, Json, isTauri, setConn, subscribe } from "../api";
import { go, loadAll, onEvent, openInViewer, openWorkspace, Page, refreshAssets, refreshBackends, refreshJobs, refreshSettings, setState, toast, useAsInput, useStore } from "../store";
import { Boot } from "./Boot";
import { CommandPalette } from "./CommandPalette";
import { inputKind, sendTargets, sendTo, VIEWABLE, WORKSPACES } from "./common";
import { EnginesPage } from "./EnginesPage";
import { HomePage } from "./HomePage";
import { Icon } from "./Icon";
import { JobsPage } from "./JobsPage";
import { LibraryPage } from "./LibraryPage";
import { SettingsPage, AboutPage } from "./SettingsPage";
import { StatusBar } from "./StatusBar";
import { Viewer } from "./Viewer";
import { BatchPage } from "./BatchPage";
import { WorkspacePage } from "./Workspace";

const OTHER: { id: Page; label: string; icon: string; section: string }[] = [
  { id: "library", label: "Library", icon: "grid", section: "Results" },
  { id: "jobs", label: "Jobs", icon: "list", section: "Results" },
  { id: "viewer", label: "Viewer", icon: "eye", section: "Results" },
  { id: "batch", label: "Batch digitisation", icon: "layers", section: "Results" },
  { id: "engines", label: "Engines", icon: "box", section: "System" },
  { id: "settings", label: "Settings", icon: "gear", section: "System" },
];

export function App() {
  const [ready, setReady] = useState(false);
  const [bootError, setBootError] = useState<string | null>(null);

  useEffect(() => {
    let unsub: (() => void) | null = null;
    const start = async () => {
      try {
        await loadAll();
        setReady(true);
        // after (re)connecting, reload jobs: events sent while disconnected were missed
        unsub = subscribe(onEvent, (ok) => {
          setState({ connected: ok });
          if (ok) refreshJobs().catch(() => {});
        });
      } catch (e: any) {
        setBootError(String(e?.message || e));
      }
    };
    if (!isTauri()) {
      const c = browserConn();
      if (!c) {
        setBootError("Open this page from the link printed by `openlift-worker serve --open` (it carries the access token).");
        return;
      }
      setConn(c);
      start();
    } else {
      (window as any).__openliftStart = start; // Boot calls this once the worker is up
    }
    return () => unsub?.();
  }, []);

  if (!ready) return <Boot error={bootError} onReady={() => (window as any).__openliftStart?.()} />;
  return <Shell />;
}

function Shell() {
  const page = useStore((s) => s.page);
  const workspace = useStore((s) => s.workspace);
  const jobs = useStore((s) => s.jobs);
  const pipelines = useStore((s) => s.pipelines);
  const system = useStore((s) => s.system);
  const profile = useStore((s) => s.profile);
  const backends = useStore((s) => s.backends);
  const toasts = useStore((s) => s.toasts);
  const [dragging, setDragging] = useState(false);
  const running = Object.values(jobs).filter((j) => j.status === "running" || j.status === "queued");
  const runningIn = (ws: string) => running.filter((j) => pipelines.find((p) => p.id === j.pipeline)?.workspace === ws).length;
  const needUpdate = backends.filter((b) => b.status.state === "outdated").length;

  // Ctrl/Cmd+K opens the search palette from anywhere
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setState((s) => ({ palette: !s.palette }));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Files dropped on the window (desktop app): the open tool takes them if it can, otherwise ask.
  useEffect(() => {
    if (!isTauri()) return;
    let unlisten: (() => void) | undefined;
    import("@tauri-apps/api/webview").then(({ getCurrentWebview }) =>
      getCurrentWebview().onDragDropEvent((ev: any) => {
        const t = ev.payload.type;
        if (t === "enter" || t === "over") setDragging(true);
        else if (t === "leave") setDragging(false);
        else if (t === "drop") {
          setDragging(false);
          const paths: string[] = ev.payload.paths || [];
          if (!paths.length) return;
          const handled = !window.dispatchEvent(new CustomEvent("openlift-drop", { detail: paths, cancelable: true }));
          if (!handled) setState({ dropped: paths });
        }
      })).then((fn) => { unlisten = fn; }).catch(() => {});
    return () => unlisten?.();
  }, []);

  const ack = async () => {
    try { setState({ profile: await api("/api/system/profile/ack", { method: "POST" }) }); } catch { /* ignore */ }
  };

  return (
    <div class="shell">
      <aside class="sidebar">
        <div class="brand">
          <img src="./icon.svg" alt="" />
          <div>
            <b>OpenLift Studio</b>
            <small>Offline AI media &amp; 3D studio</small>
          </div>
        </div>
        <button class="search-btn" onClick={() => setState({ palette: true })} title="Search everything (Ctrl+K)">
          <Icon name="search" size={14} /> Search… <span class="kbd">Ctrl K</span>
        </button>
        <div class={`nav ${page === "home" ? "active" : ""}`} onClick={() => go("home")}><Icon name="home" /> Home</div>
        <div class="nav-section">Workspaces</div>
        {WORKSPACES.map((w) => (
          <div key={w.id} class={`nav ${page === "workspace" && workspace === w.id ? "active" : ""}`} onClick={() => openWorkspace(w.id)} title={w.blurb}>
            <Icon name={w.icon} /> {w.label}
            {runningIn(w.id) > 0 && <span class="count live">{runningIn(w.id)}</span>}
          </div>
        ))}
        {["Results", "System"].map((sec) => (
          <div key={sec} class="col" style={{ gap: 4 }}>
            <div class="nav-section">{sec}</div>
            {OTHER.filter((n) => n.section === sec).map((n) => (
              <div key={n.id} class={`nav ${page === n.id ? "active" : ""}`} onClick={() => go(n.id)}>
                <Icon name={n.icon} />
                {n.label}
                {n.id === "jobs" && running.length > 0 && <span class="count live">{running.length}</span>}
                {n.id === "engines" && needUpdate > 0 && <span class="count warn" title="Engines with an update">{needUpdate}</span>}
              </div>
            ))}
          </div>
        ))}
        <div class="spacer" />
        <div class="footer row">
          <a href="#" onClick={(e) => { e.preventDefault(); go("about"); }}>About</a>
          <span class="muted right">v{system?.worker_version}</span>
        </div>
      </aside>
      <main class="main">
        {system?.storage && !system.storage.available && (
          <div class="callout err banner">
            <Icon name="alert" />
            <span style={{ flex: 1 }}>The storage folder <b>{system.storage.path}</b> is not available, so engines and weights
              can't be used. Connect its drive, or choose another folder in Settings → Storage.</span>
            <button class="btn small" onClick={() => refreshSettings().then(refreshBackends).catch(() => {})}>Retry</button>
            {page !== "settings" && <button class="btn small" onClick={() => go("settings")}>Settings</button>}
          </div>
        )}
        {profile?.changed && page !== "engines" && (
          <div class="callout warn banner">
            <Icon name="monitor" />
            <span style={{ flex: 1 }}>This PC's hardware changed{profile.previous?.gpu ? ` (was ${profile.previous.gpu})` : ""}: engine
              compatibility has been checked again for {profile.main_gpu?.name || "a PC without an NVIDIA GPU"}.</span>
            <button class="btn small" onClick={() => go("engines")}>Review engines</button>
            <button class="btn small" onClick={ack}>OK</button>
          </div>
        )}
        <div class="page">
          {page === "home" && <HomePage />}
          {page === "workspace" && <WorkspacePage />}
          {page === "library" && <LibraryPage />}
          {page === "jobs" && <JobsPage />}
          {page === "viewer" && <Viewer />}
          {page === "batch" && <BatchPage />}
          {page === "engines" && <EnginesPage />}
          {page === "settings" && <SettingsPage />}
          {page === "about" && <AboutPage />}
        </div>
        <StatusBar />
      </main>
      <CommandPalette />
      <DroppedDialog />
      {dragging && <div class="drop-overlay"><div><Icon name="upload" size={34} /><div>Drop files to use them</div></div></div>}
      <div class="toasts">
        {toasts.map((t) => (
          <div key={t.id} class={`callout toast ${t.kind === "info" ? "" : t.kind}`}>{t.text}</div>
        ))}
      </div>
    </div>
  );
}

/** Files were dropped where no tool could take them: offer the tools that can. */
function DroppedDialog() {
  const dropped = useStore((s) => s.dropped);
  const pipelines = useStore((s) => s.pipelines);
  if (!dropped) return null;
  const first = dropped[0];
  const kind = inputKind(first);
  const targets = sendTargets(first, undefined, pipelines);
  const close = () => setState({ dropped: null });
  const addToLibrary = async () => {
    close();
    try {
      const r = await api("/api/assets/add", { method: "POST", body: { paths: dropped } });
      toast("ok", `Added ${r.added.length} file${r.added.length === 1 ? "" : "s"} to the Library`);
      refreshAssets().catch(() => {});
    } catch (e: any) { toast("err", e.message); }
  };
  const name = first.split(/[\\/]/).pop();
  return (
    <div class="modal-bg" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}>
      <div class="card modal" style={{ width: "min(560px, 92vw)" }}>
        <div class="card-head"><Icon name="upload" /><h2 class="ellipsis">What do you want to do with {name}{dropped.length > 1 ? ` and ${dropped.length - 1} more` : ""}?</h2>
          <button class="btn ghost small right" onClick={close}><Icon name="x" /></button></div>
        <div class="card-body col">
          {targets.map((t: Json) => (
            <div key={t.pipeline} class="tool-row" onClick={() => {
              close();
              const same = dropped.filter((p) => inputKind(p) === kind);
              if (t.input.multiple) useAsInput(t.pipeline, { [t.input.id]: same });
              else sendTo(t, first);
            }}>
              <div class="tool-icon"><Icon name={t.icon} size={16} /></div>
              <div class="col" style={{ gap: 0, minWidth: 0, flex: 1 }}><div>{t.task}</div><div class="muted small">{t.title}</div></div>
              <Icon name="arrow" size={14} />
            </div>
          ))}
          {VIEWABLE.test(first) && (
            <div class="tool-row" onClick={() => { close(); openInViewer({ path: first, kind: kind === "image" ? "image" : kind === "video" ? "video" : "file" }); }}>
              <div class="tool-icon"><Icon name="eye" size={16} /></div><div style={{ flex: 1 }}>Open in the Viewer</div><Icon name="arrow" size={14} />
            </div>
          )}
          <div class="tool-row" onClick={addToLibrary}>
            <div class="tool-icon"><Icon name="grid" size={16} /></div><div style={{ flex: 1 }}>Add to the Library</div><Icon name="arrow" size={14} />
          </div>
          {!targets.length && <div class="muted small">No tool takes this kind of file as input yet.</div>}
        </div>
      </div>
    </div>
  );
}
