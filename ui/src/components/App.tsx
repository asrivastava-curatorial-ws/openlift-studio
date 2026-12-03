import { useEffect, useState } from "preact/hooks";
import { browserConn, isTauri, setConn, subscribe } from "../api";
import { go, loadAll, onEvent, Page, refreshBackends, refreshJobs, refreshSettings, setState, useStore } from "../store";
import { Boot } from "./Boot";
import { CreatePage } from "./CreatePage";
import { Icon } from "./Icon";
import { JobsPage } from "./JobsPage";
import { ModelsPage } from "./ModelsPage";
import { SettingsPage, AboutPage } from "./SettingsPage";
import { Viewer } from "./Viewer";

const NAV: { id: Page; label: string; icon: string }[] = [
  { id: "create", label: "Create", icon: "plus" },
  { id: "jobs", label: "Jobs", icon: "list" },
  { id: "viewer", label: "Viewer", icon: "eye" },
  { id: "models", label: "Models", icon: "box" },
  { id: "settings", label: "Settings", icon: "gear" },
  { id: "about", label: "About", icon: "info" },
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
  const jobs = useStore((s) => s.jobs);
  const connected = useStore((s) => s.connected);
  const system = useStore((s) => s.system);
  const toasts = useStore((s) => s.toasts);
  const running = Object.values(jobs).filter((j) => j.status === "running" || j.status === "queued").length;
  const gpu = system?.gpus?.[0];
  return (
    <div class="shell">
      <aside class="sidebar">
        <div class="brand">
          <img src="./icon.svg" alt="" />
          <div>
            <b>OpenLift Studio</b>
            <small>2D → 3D, offline</small>
          </div>
        </div>
        {NAV.map((n) => (
          <div key={n.id} class={`nav ${page === n.id ? "active" : ""}`} onClick={() => go(n.id)}>
            <Icon name={n.icon} />
            {n.label}
            {n.id === "jobs" && running > 0 && <span class="count live">{running}</span>}
          </div>
        ))}
        <div class="spacer" />
        <div class="footer">
          <div class="row">
            <span class={`dot ${connected ? "ok" : "err"}`} /> {connected ? "worker connected" : "reconnecting…"}
          </div>
          {gpu ? (
            <div class="row" title={`driver ${gpu.driver}, compute ${gpu.compute_capability}`}>
              <Icon name="chip" size={13} /> {gpu.name.replace("NVIDIA ", "")} · {(gpu.memory_mb / 1024).toFixed(0)} GB
            </div>
          ) : (
            <div class="row"><Icon name="alert" size={13} /> no NVIDIA GPU detected</div>
          )}
        </div>
      </aside>
      <main class="main">
        {system?.storage && !system.storage.available && (
          <div class="callout err" style={{ margin: "12px 24px 0", display: "flex", gap: 12, alignItems: "center" }}>
            <Icon name="alert" />
            <span style={{ flex: 1 }}>The storage folder <b>{system.storage.path}</b> is not available, so tools and weights
              can't be used. Connect its drive, or choose another folder in Settings → Storage.</span>
            <button class="btn small" onClick={() => refreshSettings().then(refreshBackends).catch(() => {})}>Retry</button>
            {page !== "settings" && <button class="btn small" onClick={() => go("settings")}>Settings</button>}
          </div>
        )}
        {page === "create" && <CreatePage />}
        {page === "jobs" && <JobsPage />}
        {page === "viewer" && <Viewer />}
        {page === "models" && <ModelsPage />}
        {page === "settings" && <SettingsPage />}
        {page === "about" && <AboutPage />}
      </main>
      <div class="toasts">
        {toasts.map((t) => (
          <div key={t.id} class={`callout toast ${t.kind === "info" ? "" : t.kind}`}>{t.text}</div>
        ))}
      </div>
    </div>
  );
}
