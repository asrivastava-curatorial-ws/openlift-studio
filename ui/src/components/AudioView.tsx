import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { api, fileUrl, Json } from "../api";
import { toast, ViewTarget } from "../store";
import { Icon } from "./Icon";

/** One timed lyric line. */
export type Line = { t: number; text: string };

/** LRC lyrics, "[01:02.50]words" (several time stamps on a line allowed; [ar:], [ti:] tags skipped), by time. */
export function parseLrc(text: string): Line[] {
  const out: Line[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const stamps = [...raw.matchAll(/\[(\d+):(\d+(?:\.\d+)?)\]/g)];
    if (!stamps.length) continue;
    const words = raw.replace(/\[[^\]]*\]/g, "").replace(/<\d+:\d+(?:\.\d+)?>/g, "").replace(/\s+/g, " ").trim();
    if (!words) continue;   // a blank stamped line only marks where the previous one ends
    for (const m of stamps) out.push({ t: Number(m[1]) * 60 + Number(m[2]), text: words });
  }
  return out.sort((a, b) => a.t - b.t);
}

/** WebVTT or SRT captions as lines: each cue's start and its text on one line (tags removed). */
export function parseCues(text: string): Line[] {
  const out: Line[] = [];
  for (const block of text.replace(/\r/g, "").split(/\n\s*\n/)) {
    const rows = block.split("\n");
    const i = rows.findIndex((r) => r.includes("-->"));
    const m = i < 0 ? null : /(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->/.exec(rows[i]);
    if (!m) continue;
    const t = Number(m[1] || 0) * 3600 + Number(m[2]) * 60 + Number(m[3]) + Number(m[4].padEnd(3, "0")) / 1000;
    const words = rows.slice(i + 1).join(" ").replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
    if (words) out.push({ t, text: words });
  }
  return out.sort((a, b) => a.t - b.t);
}

/** Index of the line being sung at `time` (-1 before the first). */
export function currentLine(lines: Line[], time: number): number {
  let i = -1;
  for (let k = 0; k < lines.length && lines[k].t <= time + 0.05; k++) i = k;
  return i;
}

const base = (p: string) => p.split(/[\\/]/).pop() || p;
/** "hi" → "Hindi" with the browser's own language names (falls back to the code). */
function languageName(code: string): string {
  try {
    return new Intl.DisplayNames(["en"], { type: "language" }).of(code) || code;
  } catch {
    return code;
  }
}
const clock = (s: number) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "–:––");

/** Loudest sample in each of `bins` slices of the file (decoded by the browser), for the waveform. */
async function peaksOf(url: string, bins: number): Promise<Float32Array | null> {
  const r = await fetch(url);
  if (!r.ok) return null;
  const data = await r.arrayBuffer();
  const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!Ctx) return null;
  const ctx = new Ctx();
  try {
    const audio = await ctx.decodeAudioData(data);
    const chans = Array.from({ length: audio.numberOfChannels }, (_, c) => audio.getChannelData(c));
    const per = Math.max(1, Math.floor(audio.length / bins));
    const step = Math.max(1, Math.floor(per / 256));
    const peaks = new Float32Array(bins);
    for (let b = 0; b < bins; b++) {
      let m = 0;
      const end = Math.min(audio.length, (b + 1) * per);
      for (const ch of chans) for (let i = b * per; i < end; i += step) { const v = Math.abs(ch[i]); if (v > m) m = v; }
      peaks[b] = m;
    }
    return peaks;
  } finally {
    ctx.close().catch(() => undefined);
  }
}

/** Songs and other audio: a waveform to click through, the player, lyrics that follow the song (from a .lrc
 *  beside it) and how it was made (from the .json beside songs made by Text → Song). */
export function AudioView({ t }: { t: ViewTarget }) {
  const url = fileUrl(t.path);
  const audio = useRef<HTMLAudioElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const [peaks, setPeaks] = useState<Float32Array | null | "none">(null);
  const [lines, setLines] = useState<Line[]>([]);
  const [lrcText, setLrcText] = useState("");
  const [meta, setMeta] = useState<Json | null>(null);
  const [time, setTime] = useState(0);
  const [dur, setDur] = useState(NaN);

  useEffect(() => {
    let alive = true;
    peaksOf(url, 1200).then((p) => alive && setPeaks(p || "none")).catch(() => alive && setPeaks("none"));
    (async () => {   // what lies beside the file: timed lyrics (.lrc) or captions (.vtt / .srt), and how it was made
      const near = await api<Record<string, string>>(`/api/files/companions?path=${encodeURIComponent(t.path)}`);
      for (const ext of ["lrc", "vtt", "srt"]) {
        if (!near[ext]) continue;
        const r = await fetch(fileUrl(near[ext]));
        if (!r.ok) continue;
        const text = await r.text();
        const found = ext === "lrc" ? parseLrc(text) : parseCues(text);
        if (!found.length) continue;
        if (alive) { setLrcText(text); setLines(found); }
        break;
      }
      if (near.json) {
        const j = await fetch(fileUrl(near.json)).then((r) => (r.ok ? r.json() : null)).catch(() => null);
        if (alive && j && typeof j === "object" && !Array.isArray(j)) setMeta(j);
      }
    })().catch(() => undefined);
    return () => { alive = false; };
  }, [t.path]);

  // the waveform: played part in the accent colour; redrawn every frame while playing
  useEffect(() => {
    const c = canvas.current, a = audio.current;
    if (!c || !a) return;
    let raf = 0;
    const draw = () => {
      const w = Math.max(1, Math.round(c.clientWidth * devicePixelRatio)), h = Math.max(1, Math.round(c.clientHeight * devicePixelRatio));
      if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
      const g = c.getContext("2d");
      if (!g) return;
      g.clearRect(0, 0, w, h);
      const css = getComputedStyle(c);
      const played = css.getPropertyValue("--accent").trim() || "#2f81f7";
      const rest = css.getPropertyValue("--border").trim() || "#30363d";
      const p = peaks instanceof Float32Array ? peaks : null;
      const frac = a.duration > 0 ? a.currentTime / a.duration : 0;
      const bars = Math.min(w, p ? p.length : w);
      const bw = w / bars;
      let top = 1e-6;
      if (p) for (const v of p) top = Math.max(top, v);
      for (let i = 0; i < bars; i++) {
        const v = p ? p[Math.floor((i / bars) * p.length)] / top : 0.08;
        const bh = Math.max(devicePixelRatio, v * h * 0.92);
        g.fillStyle = (i + 0.5) / bars <= frac ? played : rest;
        g.fillRect(i * bw, (h - bh) / 2, Math.max(1, bw - devicePixelRatio * 0.5), bh);
      }
      if (!a.paused) raf = requestAnimationFrame(draw);
    };
    const onPlay = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(draw); };
    a.addEventListener("play", onPlay);
    a.addEventListener("seeked", draw);
    const ro = new ResizeObserver(draw);
    ro.observe(c);
    draw();
    return () => { cancelAnimationFrame(raf); a.removeEventListener("play", onPlay); a.removeEventListener("seeked", draw); ro.disconnect(); };
  }, [peaks]);

  const cur = currentLine(lines, time);
  useEffect(() => {   // keep the sung line in the middle of the lyrics box
    const b = box.current;
    const el = b?.querySelector<HTMLElement>(".lyric-line.current");
    if (b && el) b.scrollTop = el.offsetTop - b.clientHeight / 2 + el.clientHeight / 2;
  }, [cur]);

  const seek = (s: number) => { const a = audio.current; if (a && Number.isFinite(s)) { a.currentTime = Math.max(0, s); setTime(a.currentTime); } };
  const plain = useMemo(() => (meta?.lyrics && meta.lyrics !== "[Instrumental]" ? String(meta.lyrics) : ""), [meta]);
  const rows: [string, string][] = [];
  if (meta) {
    if (meta.caption) rows.push(["Style", String(meta.caption)]);
    if (meta.instrumental) rows.push(["Vocals", "None (instrumental)"]);
    else if (meta.vocal_language && meta.vocal_language !== "unknown") rows.push(["Language", languageName(String(meta.vocal_language))]);
    if (meta.bpm) rows.push(["Tempo", `${meta.bpm} BPM`]);
    if (meta.keyscale) rows.push(["Key", String(meta.keyscale)]);
    if (meta.timesignature) rows.push(["Time", `${meta.timesignature}/${meta.timesignature === "6" ? 8 : 4}`]);
    if (meta.seed !== undefined && meta.seed !== null) rows.push(["Seed", String(meta.seed)]);
    if (meta.task && meta.task !== "text2music") rows.push(["Made by", `${meta.task}${meta.source ? ` of ${meta.source}` : ""}`]);
    if (meta.model) rows.push(["Model", String(meta.model) + (meta.planner ? `, planner ${meta.planner}` : "")]);
    if (meta.created) rows.push(["Made", String(meta.created).replace("T", " ").slice(0, 16)]);
  }

  return (
    <div class="viewer audio-view">
      <div class="audio-main">
        <div class="row" style={{ gap: 8 }}>
          <Icon name="music" size={16} />
          <strong class="audio-title" title={t.path}>{t.label || base(t.path)}</strong>
          <span class="muted small right">{clock(time)} / {clock(dur)}</span>
        </div>
        <canvas class="wave" ref={canvas} title="Click to play from here"
          data-state={peaks === null ? "loading" : peaks === "none" ? "none" : "ready"}
          onClick={(e) => {
            const r = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect();
            const a = audio.current;
            if (a && a.duration > 0) seek(((e.clientX - r.left) / r.width) * a.duration);
          }} />
        {peaks === "none" && <div class="muted small">No waveform: this system cannot decode the file for drawing, but it may still play.</div>}
        <audio ref={audio} src={url} controls preload="metadata" style={{ width: "100%" }}
          onLoadedMetadata={(e) => setDur((e.currentTarget as HTMLAudioElement).duration)}
          onTimeUpdate={(e) => setTime((e.currentTarget as HTMLAudioElement).currentTime)}
          onSeeked={(e) => setTime((e.currentTarget as HTMLAudioElement).currentTime)} />
        <div class="lyrics" ref={box}>
          {lines.length > 0 ? lines.map((l, i) => (
            <div key={`${l.t}-${i}`} class={`lyric-line ${i === cur ? "current" : i < cur ? "sung" : ""}`}
              onClick={() => { seek(l.t); audio.current?.play().catch(() => undefined); }}>
              <span class="lyric-time">{clock(l.t)}</span>{l.text || "♪"}
            </div>
          )) : plain ? <pre class="lyrics-plain">{plain}</pre>
            : <div class="muted small">{meta?.instrumental ? "Instrumental: no lyrics." : "No lyrics with this file."}</div>}
        </div>
      </div>
      {(meta || lines.length > 0) && (
        <aside class="audio-side panel">
          <div class="panel-title">About this song</div>
          <div class="panel-body col" style={{ gap: 8 }}>
            {rows.length > 0 && <dl class="kv compact">{rows.map(([k, v]) => [<dt key={`${k}-t`}>{k}</dt>, <dd key={`${k}-d`}>{v}</dd>])}</dl>}
            {meta?.licence && <div class="muted small">{String(meta.licence)}</div>}
            <div class="row" style={{ gap: 6, flexWrap: "wrap" }}>
              {(plain || lrcText) && (
                <button class="btn small" onClick={() => { navigator.clipboard?.writeText(plain || lrcText); toast("ok", "Lyrics copied"); }}>
                  <Icon name="copy" size={12} /> Copy lyrics</button>
              )}
              {meta?.caption && (
                <button class="btn small" onClick={() => { navigator.clipboard?.writeText(String(meta.caption)); toast("ok", "Style copied"); }}>
                  <Icon name="copy" size={12} /> Copy style</button>
              )}
            </div>
          </div>
        </aside>
      )}
    </div>
  );
}
