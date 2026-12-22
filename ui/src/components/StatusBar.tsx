// Bottom status bar: worker connection, GPU use and memory, RAM, CPU, free space, the job queue.
import { useEffect, useState } from "preact/hooks";
import { api, Json } from "../api";
import { go, useStore } from "../store";
import { Icon } from "./Icon";

function Meter({ used, total, warn = 0.85 }: { used: number; total: number; warn?: number }) {
  const f = total > 0 ? Math.min(1, used / total) : 0;
  return <span class={`meter ${f >= warn ? "hot" : ""}`}><span style={{ width: `${Math.round(f * 100)}%` }} /></span>;
}

export function StatusBar() {
  const connected = useStore((s) => s.connected);
  const profile = useStore((s) => s.profile);
  const settings = useStore((s) => s.settings);
  const [st, setSt] = useState<Json | null>(null);
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      if (document.visibilityState !== "visible") return;
      try {
        const s = await api("/api/system/stats");
        if (alive) setSt(s);
      } catch { /* worker restarting */ }
    };
    tick();
    const t = window.setInterval(tick, 3000);
    return () => { alive = false; window.clearInterval(t); };
  }, []);
  const idx = settings?.gpu_index ?? 0;
  const g = st?.gpus?.find((x: Json) => x.index === idx) || st?.gpus?.[0];
  const gpuName = (profile?.main_gpu?.name || "").replace(/^NVIDIA (GeForce )?/, "");
  const q = st?.queue || { running: 0, queued: 0 };
  return (
    <footer class="statusbar">
      <span class="sb-item" title={connected ? "The worker is running" : "Reconnecting to the worker…"}>
        <span class={`dot ${connected ? "ok" : "err"}`} /> {connected ? "Ready" : "Reconnecting…"}
      </span>
      {g ? (
        <span class="sb-item link" title={`${profile?.main_gpu?.name || "GPU"}: ${g.util ?? "?"}% busy, ${g.temp_c ?? "?"} °C`} onClick={() => go("engines")}>
          <Icon name="chip" size={13} /> {gpuName} {g.util != null && <>{Math.round(g.util)}%</>}
          <span class="muted">VRAM</span> <Meter used={g.vram_used_mb || 0} total={g.vram_total_mb || 1} />
          {((g.vram_used_mb || 0) / 1024).toFixed(1)}/{((g.vram_total_mb || 0) / 1024).toFixed(0)} GB
        </span>
      ) : profile && (
        <span class="sb-item link" onClick={() => go("engines")}><Icon name="chip" size={13} /> {profile.main_gpu ? gpuName : "No NVIDIA GPU (CPU engines only)"}</span>
      )}
      {st?.ram?.total_gb ? (
        <span class="sb-item" title="System memory in use">
          <span class="muted">RAM</span> <Meter used={st.ram.used_gb} total={st.ram.total_gb} /> {st.ram.used_gb}/{st.ram.total_gb} GB
        </span>
      ) : null}
      {st?.cpu_percent != null && <span class="sb-item"><span class="muted">CPU</span> {Math.round(st.cpu_percent)}%</span>}
      {st?.disk_free_gb != null && (
        <span class={`sb-item ${st.disk_free_gb < 20 ? "warn-text" : ""}`} title="Free space in the storage folder">
          <Icon name="folder" size={13} /> {st.disk_free_gb >= 1000 ? `${(st.disk_free_gb / 1024).toFixed(1)} TB` : `${Math.round(st.disk_free_gb)} GB`} free
        </span>
      )}
      <span class="sb-spacer" />
      <span class="sb-item link" onClick={() => go("jobs")} title="Jobs">
        {q.running ? <><span class="dot busy" /> {q.running} running</> : <><Icon name="check" size={13} /> idle</>}
        {q.queued ? <span class="muted"> · {q.queued} queued</span> : null}
      </span>
      {profile && <span class="sb-item muted" title="Hardware tier">{profile.tier.label}</span>}
    </footer>
  );
}
