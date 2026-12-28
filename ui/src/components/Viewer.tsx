import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { api, ApiError, fileUrl, Json, pickPaths, reveal } from "../api";
import { go, openInViewer, toast, useStore, viewOf, ViewTarget } from "../store";
import type { Loaded, Stage, Up } from "../viewer/stage";
import { SendToMenu } from "./common";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";
import { AnnotationTools } from "./ViewerTools";
import { AudioView } from "./AudioView";

const MODEL_RE = /\.(glb|gltf|vrm|obj|stl|ply|fbx|dae|3mf|splat|spz|ksplat|sog|bvh)$/i;
// Converted to .glb by the worker first (CAD in the CAD tool's environment, the rest in Blender's).
const CAD_RE = /\.(step|stp|iges|igs|brep|brp)$/i;
const CONVERT_RE = /\.(step|stp|iges|igs|brep|brp|usdz|usd|usda|usdc|blend|abc)$/i;
const VIDEO_RE = /\.(mp4|webm|mov|m4v|mkv)$/i;
const IMAGE_RE = /\.(png|jpe?g|webp|gif|bmp|svg)$/i;
const TEXT_RE = /\.(py|json|txt|log|csv|mtl|lrc|srt|vtt)$/i;
const AUDIO_RE = /\.(wav|flac|mp3|ogg|m4a|opus)$/i;
const OPEN_EXT = ["glb", "gltf", "vrm", "obj", "stl", "ply", "fbx", "dae", "3mf", "bvh", "splat", "spz", "ksplat", "sog",
  "step", "stp", "iges", "igs", "brep", "brp", "usdz", "usd", "usda", "usdc", "blend", "abc",
  "json", "mp4", "webm", "mov", "m4v", "mkv", "png", "jpg", "jpeg", "webp", "gif", "bmp", "svg", "py", "txt", "log", "csv", "mtl",
  "wav", "flac", "mp3", "ogg", "m4a", "opus", "lrc"];

const base = (p: string) => p.split(/[\\/]/).pop() || p;

const thumbed = new Set<string>();

/** Shrink a screenshot (data URL) for the Library; "" when there is nothing to shrink. */
async function downscale(dataUrl: string, width: number): Promise<string> {
  const img = new Image();
  img.src = dataUrl;
  await img.decode();
  if (!img.width) return "";
  const c = document.createElement("canvas");
  const scale = Math.min(1, width / img.width);
  c.width = Math.round(img.width * scale);
  c.height = Math.round(img.height * scale);
  c.getContext("2d")?.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL("image/png");
}

/** A file referenced by `path` (texture, .bin, .mtl): relative names next to it; absolute paths written by
 *  another computer (common in FBX and MTL files) are looked for next to it by name. */
function sibling(path: string, rel: string): string {
  const sep = path.includes("/") ? "/" : "\\";
  const dir = path.replace(/[\\/][^\\/]*$/, "");
  const name = /^([a-zA-Z]:)?[\\/]/.test(rel) ? base(rel) : rel;
  return dir + sep + name.split(/[\\/]/).join(sep);
}

/** Rows for the info panel from a converted file's facts (see adapters/cad_preview.py, blender_preview.py). */
function previewRows(i: Json): [string, string][] {
  const rows: [string, string][] = [];
  if (i.format) rows.push(["Format", `${i.format} (shown as a converted copy)`]);
  if (i.solids !== undefined) rows.push(["Solids", String(i.solids)]);
  if (i.faces !== undefined) rows.push(["CAD faces", Number(i.faces).toLocaleString("en-US")]);
  if (Array.isArray(i.size_mm)) rows.push(["Size (mm)", i.size_mm.map((v: number) => Number(v.toFixed(2)).toLocaleString("en-US")).join(" × ")]);
  if (i.colours) rows.push(["Colours", String(i.colours)]);
  if (i.objects !== undefined) rows.push(["Objects", String(i.objects)]);
  return rows;
}

function modeOf(t: ViewTarget): "3d" | "video" | "image" | "audio" | "text" | "none" {
  if (t.kind === "splat4d" || MODEL_RE.test(t.path) || CONVERT_RE.test(t.path)) return "3d";
  if (VIDEO_RE.test(t.path)) return "video";
  if (IMAGE_RE.test(t.path)) return "image";
  if (AUDIO_RE.test(t.path)) return "audio";
  if (TEXT_RE.test(t.path)) return "text";
  return "none";
}

function kindOf(path: string): string {
  if (/sequence\.json$/i.test(path)) return "splat4d";
  if (/\.(splat|spz|ksplat|sog)$/i.test(path)) return "splat";
  if (CAD_RE.test(path)) return "cad";
  if (/\.bvh$/i.test(path)) return "motion";
  if (MODEL_RE.test(path) || CONVERT_RE.test(path)) return "mesh";
  if (VIDEO_RE.test(path)) return "video";
  if (IMAGE_RE.test(path)) return "image";
  if (AUDIO_RE.test(path)) return "audio";
  return "file";
}

export function Viewer() {
  const view = useStore((s) => s.view);
  const jobs = useStore((s) => s.jobs);
  const [browsing, setBrowsing] = useState(false);
  const recent = useMemo(() => {
    const out: (Json & { job: string })[] = [];
    Object.values(jobs).sort((a, b) => b.created - a.created).forEach((j) =>
      (j.artifacts || []).filter((a: Json) => !a.preview && modeOf(a as ViewTarget) !== "none")
        .forEach((a: Json) => out.push({ ...a, job: j.title })));
    return out.slice(0, 40);
  }, [jobs]);

  const open = async () => {
    const r = await pickPaths({ extensions: OPEN_EXT, title: "Open in viewer" });
    if (r === null) setBrowsing(true);
    else if (r.length) openInViewer({ path: r[0], kind: kindOf(r[0]) });
  };

  return (
    <>
      <div class="topbar">
        <h1>Viewer</h1>
        {view && <span class="muted" title={view.path} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", minWidth: 0 }}>
          {view.label || base(view.path)}</span>}
        <div class="row right" style={{ flexWrap: "nowrap" }}>
          {recent.length > 0 && (
            <select class="btn small" style={{ width: 220 }} value="" onChange={(e) => {
              const a = recent[Number((e.target as HTMLSelectElement).value)];
              if (a) openInViewer(viewOf(a));
            }}>
              <option value="">Recent results…</option>
              {recent.map((a, i) => <option key={a.path} value={String(i)}>{a.label} — {a.job}</option>)}
            </select>
          )}
          <button class="btn small" onClick={open}><Icon name="folder" size={13} /> Open file…</button>
          {view && <SendToMenu path={view.path} kind={view.kind} label={view.label} up={view.up} />}
          {view && <button class="btn small ghost" title="Show in folder" onClick={() => reveal(view.path)}><Icon name="folder" size={13} /></button>}
        </div>
      </div>
      <div class="content flush">
        {!view ? <Welcome recent={recent} /> : <Body key={`${view.path}|${view.kind}`} t={view} />}
      </div>
      {browsing && <FsBrowser onDone={(p) => { setBrowsing(false); if (p?.length) openInViewer({ path: p[0], kind: kindOf(p[0]) }); }} />}
    </>
  );
}

function Welcome({ recent }: { recent: Json[] }) {
  return (
    <div class="viewer">
      <div class="center" style={{ pointerEvents: "auto" }}>
        <div class="col" style={{ alignItems: "center", gap: 10, maxWidth: 520 }}>
          <Icon name="cube" size={36} />
          <div>Open a splat, 4D sequence, mesh, CAD model, body motion, point cloud, stereo video or image — from OpenLift or anywhere else.</div>
          <div class="small">Splats: .ply .splat .spz .ksplat .sog · Meshes: .glb .gltf .obj .stl .ply .fbx .dae .3mf .vrm · CAD: .step .iges .brep ·
            USD &amp; Blender: .usdz .usd .blend .abc · Motion: .bvh · 4D: sequence.json</div>
          <div class="small muted">CAD files open once the CAD engine is installed (Engines); USD and .blend files need the Blender engine.</div>
          {recent.slice(0, 6).map((a) => (
            <button key={a.path} class="btn small" style={{ maxWidth: 480 }} onClick={() => openInViewer(viewOf(a))}>
              <Icon name={a.kind === "splat" || a.kind === "splat4d" ? "sparkles" : a.kind === "video" ? "play" : a.kind === "audio" ? "music" : "cube"} size={13} />
              <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{a.label} · {a.job}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

function Body({ t }: { t: ViewTarget }) {
  const m = modeOf(t);
  if (m === "3d") return <Scene3D t={t} />;
  if (m === "video") return (
    <div class="viewer" style={{ display: "flex", flexDirection: "column" }}>
      <VideoView path={t.path} />
      <div class="muted small" style={{ padding: "8px 14px" }}>
        {/_(LRF?|RLF?|TBF?|VR180)\b|anaglyph|red_cyan|sbs/i.test(base(t.path)) ? "Stereo video — watch it in a VR player (Quest: Skybox, DeoVR, Moon) or on a 3D TV in side-by-side mode." : base(t.path)}
      </div>
    </div>
  );
  if (m === "image") return <ImageView t={t} />;
  if (m === "audio") return <AudioView t={t} />;
  if (m === "text") return <TextView t={t} />;
  return <div class="empty">This file type can't be previewed here. Use “Show in folder” to open it in another program.</div>;
}

/** A picture; with the original it was made from, a line to drag between before and after. */
function ImageView({ t }: { t: ViewTarget }) {
  const box = useRef<HTMLDivElement>(null);
  const [at, setAt] = useState(50);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [real, setReal] = useState<{ w: number; h: number } | null>(null);
  const [show, setShow] = useState(!!t.before);
  useEffect(() => {
    const el = box.current;
    if (!el || !real) return;
    const fit = () => {
      const k = Math.min(el.clientWidth / real.w, el.clientHeight / real.h);
      setSize({ w: Math.round(real.w * k), h: Math.round(real.h * k) });
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, [real]);
  const move = (e: PointerEvent) => {
    if (e.buttons !== 1) return;
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    setAt(Math.min(100, Math.max(0, ((e.clientX - r.left) / r.width) * 100)));
  };
  return (
    <div class="viewer image-view" ref={box}>
      <div class={`img-stage ${t.before && show ? "cmp" : ""}`} style={size ? { width: size.w, height: size.h } : undefined}
        onPointerDown={(e) => { (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); move(e); }} onPointerMove={move}>
        <img src={fileUrl(t.path)} alt={t.label || ""} draggable={false}
          onLoad={(e) => { const i = e.target as HTMLImageElement; if (i.naturalWidth) setReal({ w: i.naturalWidth, h: i.naturalHeight }); }} />
        {t.before && show && <>
          <img class="before" src={fileUrl(t.before)} alt="Before" draggable={false} style={{ clipPath: `inset(0 ${100 - at}% 0 0)` }} onError={() => setShow(false)} />
          <div class="split" style={{ left: `${at}%` }}><span>◂▸</span></div>
          <span class="tag l">before</span><span class="tag r">after</span>
        </>}
      </div>
      <div class="img-info panel small muted">
        {real ? `${real.w} × ${real.h} px` : ""}
        {t.before && <button class="btn small" onClick={() => setShow(!show)}>{show ? "Only the result" : "Compare with before"}</button>}
      </div>
    </div>
  );
}

function TextView({ t }: { t: ViewTarget }) {
  const [text, setText] = useState<string | null>(null);
  useEffect(() => {
    fetch(fileUrl(t.path)).then(async (r) => {
      const s = await r.text();
      if (!r.ok) throw new Error(s);
      try { setText(/\.json$/i.test(t.path) ? JSON.stringify(JSON.parse(s), null, 2) : s); } catch { setText(s); }
    }).catch((e) => setText(`Could not read the file: ${e.message}`));
  }, [t.path]);
  return (
    <div style={{ padding: 16, height: "100%", boxSizing: "border-box", display: "flex", flexDirection: "column", gap: 8 }}>
      <div class="row"><button class="btn small" disabled={text === null} onClick={() => { navigator.clipboard?.writeText(text || ""); toast("ok", "Copied"); }}>Copy</button></div>
      <pre class="log" style={{ flex: 1, margin: 0 }}>{text ?? "…"}</pre>
    </div>
  );
}

const UPS: { v: Up; label: string }[] = [
  { v: "+Y", label: "+Y up (glTF, OpenLift)" },
  { v: "-Y", label: "−Y up (COLMAP / 3DGS)" },
  { v: "+Z", label: "+Z up (CAD, Blender)" },
  { v: "-Z", label: "−Z up" },
];

function Scene3D({ t }: { t: ViewTarget }) {
  const host = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage | null>(null);
  const [status, setStatus] = useState<{ f: number; text: string } | null>({ f: 0, text: "Starting viewer…" });
  const [error, setError] = useState<string | null>(null);
  const [needsTool, setNeedsTool] = useState(false);
  const [info, setInfo] = useState<Loaded | null>(null);
  const [up, setUp] = useState<Up>("+Y");
  const [opts, setOpts] = useState({ grid: true, wire: false, rotate: false, bones: false, collision: false, lod: 0, point: 2 });
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [cams, setCams] = useState({ n: 0, i: 0 });
  const [anim, setAnim] = useState({ clip: 0, time: 0, length: 0, paused: false });
  const [tris, setTris] = useState<number | null>(null);
  const [upByUser, setUpByUser] = useState(0);
  // the hotspot / measure tools sit just under the controls panel, which can wrap onto more lines
  const root = useRef<HTMLDivElement>(null);
  const controls = useRef<HTMLDivElement>(null);
  const [toolsTop, setToolsTop] = useState(56);
  useEffect(() => {
    const el = controls.current, box = root.current;
    if (!el || !box) return;
    const place = () => setToolsTop(Math.round(el.getBoundingClientRect().bottom - box.getBoundingClientRect().top + 8));
    place();
    const ro = new ResizeObserver(place);
    ro.observe(el);
    ro.observe(box);
    return () => ro.disconnect();
  }, [info]);

  useEffect(() => {
    const ctrl = new AbortController();
    let s: Stage | null = null;
    (async () => {
      try {
        const mod = await import("../viewer/stage");
        if (ctrl.signal.aborted || !host.current) return;
        s = new mod.Stage(host.current);
        stage.current = s;
        s.onFrame = (i) => setFrame(i);
        let shown = 0;
        s.onTime = (time) => {
          if (Math.abs(time - shown) < 0.05 && time !== 0) return;      // twenty updates a second are enough for the slider
          shown = time;
          setAnim((a) => ({ ...a, time }));
        };
        let url = fileUrl(t.path), name = base(t.path);
        let extra: [string, string][] = [];
        let convertedUp: Up | null = null;
        if (CONVERT_RE.test(t.path)) {
          // STEP/IGES/BREP and USD/Blender files: converted once to a cached .glb by the worker
          setStatus({ f: 0, text: `Preparing ${(t.path.split(".").pop() || "").toUpperCase()} for viewing… (first time only)` });
          const r = await api<Json>("/api/preview", { method: "POST", body: { path: t.path } });
          if (ctrl.signal.aborted) return;
          url = fileUrl(r.path);
          name = base(r.path);
          extra = previewRows(r.info || {});
          convertedUp = mod.normUp(r.info?.up);
        }
        const initialUp = mod.normUp(t.up) ?? convertedUp ?? mod.defaultUp(t.path, t.kind);
        const resolve = CONVERT_RE.test(t.path) ? undefined : (rel: string) => fileUrl(sibling(t.path, rel));
        let res = await s.load(url, name, { kind: t.kind, resolve }, (f, text) => setStatus({ f, text }), ctrl.signal);
        if (ctrl.signal.aborted) return;
        if (extra.length) res = { ...res, info: [...res.info.filter(([k]) => !(k === "Size" && extra.some(([e]) => e === "Size (mm)"))), ...extra] };
        s.setUp(initialUp);
        setUp(initialUp);
        if (t.inside) s.setInside(true);
        else s.frameView();
        if (res.duration) setAnim((a) => ({ ...a, length: res.duration! }));
        if (t.inside || res.kind === "splat" || res.kind === "splat4d" || res.kind === "points") {
          s.setGrid(false);
          setOpts((o) => ({ ...o, grid: false }));
        }
        if (res.kind === "splat" && !t.inside) {
          // OpenLift captures ship their training cameras: start from the first photo's viewpoint.
          const dir = t.path.replace(/[\\/][^\\/]*$/, "");
          const sep = t.path.includes("/") ? "/" : "\\";
          try {
            const r = await fetch(fileUrl(`${dir}${sep}cameras.json`));
            if (r.ok) {
              const n = s.setCameras(await r.json());
              if (n) { s.goToCamera(0); setCams({ n, i: 0 }); }
            }
          } catch { /* no cameras */ }
        }
        setInfo(res);
        setStatus(null);
        // A small picture for the Library, made once per file (worker keeps an existing one).
        if (!thumbed.has(t.path)) {
          thumbed.add(t.path);
          const shot = s;
          window.setTimeout(() => {
            if (ctrl.signal.aborted || !shot || stage.current !== shot) return;
            try {
              downscale(shot.screenshot(), 384).then((png) => {
                if (png) api("/api/thumbs", { method: "POST", body: { path: t.path, png, only_if_missing: true } }).catch(() => {});
              }).catch(() => {});
            } catch { /* no thumbnail */ }
          }, 1800);
        }
      } catch (e: any) {
        if (e?.name !== "AbortError") {
          setError(String(e?.message || e));
          setNeedsTool(e instanceof ApiError && e.status === 409);
          setStatus(null);
        }
      }
    })();
    return () => { ctrl.abort(); s?.dispose(); stage.current = null; };
  }, [t.path, t.kind]);

  const set = (patch: Partial<typeof opts>) => {
    const n = { ...opts, ...patch };
    setOpts(n);
    const s = stage.current;
    if (!s) return;
    if ("grid" in patch) s.setGrid(n.grid);
    if ("wire" in patch) s.setWireframe(n.wire);
    if ("rotate" in patch) s.setAutoRotate(n.rotate);
    if ("bones" in patch) s.setBones(n.bones);
    if ("collision" in patch) s.setCollision(n.collision);
    if ("lod" in patch) setTris(s.setLod(n.lod));
    if ("point" in patch) s.setPointSize(n.point);
  };
  const changeUp = (u: Up, byUser = true) => {
    setUp(u);
    stage.current?.setUp(u);
    stage.current?.frameView();
    if (byUser) setUpByUser((n) => n + 1);
  };
  const shot = async () => {
    const s = stage.current;
    if (!s) return;
    try {
      const r = await api("/api/screenshot", { method: "POST", body: { data_url: s.screenshot(), name: base(t.path) } });
      toast("ok", `Screenshot saved: ${r.path}`);
      reveal(r.path);
    } catch (e: any) { toast("err", e.message); }
  };
  const cam = (d: number) => {
    const i = (cams.i + d + cams.n) % cams.n;
    stage.current?.goToCamera(i);
    setCams({ ...cams, i });
  };

  return (
    <div class="viewer" ref={root}>
      <div ref={host} style={{ position: "absolute", inset: 0 }} />
      {status && (
        <div class="center"><div class="col" style={{ alignItems: "center", gap: 8, width: 320 }}>
          <span class="spin" /> <span>{status.text}</span>
          {status.f > 0 && <div class="progress" style={{ width: "100%" }}><div style={{ width: `${Math.round(status.f * 100)}%` }} /></div>}
        </div></div>
      )}
      {error && <div class="center"><div class="callout err" style={{ maxWidth: 520, pointerEvents: "auto" }}>{error}
        {needsTool && <div style={{ marginTop: 10 }}><button class="btn small" onClick={() => go("engines")}>Open Engines</button></div>}</div></div>}
      {info && (
        <>
          <div class="hud">
            <div class="panel col" style={{ gap: 2, minWidth: 200 }}>
              <div class="row"><span class="badge info">{info.kind === "motion" ? "Body motion" : info.kind === "splat4d" ? "4D splat" : info.kind === "splat" ? "Gaussian splat" : info.kind === "points" ? "Point cloud" : "Mesh"}</span></div>
              <dl class="kv" style={{ gridTemplateColumns: "auto 1fr", marginTop: 4 }}>
                {info.info.map(([k, v]) => [<dt key={k}>{k}</dt>, <dd key={k + "v"}>{k === "Triangles" && tris !== null ? tris.toLocaleString("en-US") : v}</dd>])}
              </dl>
            </div>
            <div class="panel row right" style={{ gap: 6 }} ref={controls}>
              <select value={up} onChange={(e) => changeUp((e.target as HTMLSelectElement).value as Up)} style={{ width: "auto" }} title="Which axis points up in the file">
                {UPS.map((u) => <option key={u.v} value={u.v}>{u.label}</option>)}
              </select>
              <button class="btn small" title="Fit to view" onClick={() => stage.current?.frameView()}><Icon name="refresh" size={13} /> Fit</button>
              {cams.n > 0 && <>
                <button class="btn small" title="Previous photo viewpoint" onClick={() => cam(-1)}>‹</button>
                <span class="small muted" title="Viewpoints of the input photos">view {cams.i + 1}/{cams.n}</span>
                <button class="btn small" title="Next photo viewpoint" onClick={() => cam(1)}>›</button>
              </>}
              <button class="btn small" title="Save a screenshot" onClick={shot}><Icon name="camera" size={13} /></button>
            </div>
          </div>
          {stage.current && (info.kind === "mesh" || info.kind === "splat") && (
            <AnnotationTools stage={stage.current} path={t.path} splat={info.kind === "splat"} up={up} upSetByUser={upByUser} top={toolsTop}
              onUp={(u) => { if (u !== up) changeUp(u, false); }} />
          )}
          <div class="bottom">
            <div class="panel row" style={{ gap: 14 }}>
              <label class="check small"><input type="checkbox" checked={opts.grid} onChange={(e) => set({ grid: (e.target as HTMLInputElement).checked })} /> Grid</label>
              <label class="check small"><input type="checkbox" checked={opts.rotate} onChange={(e) => set({ rotate: (e.target as HTMLInputElement).checked })} /> Turntable</label>
              {info.kind === "mesh" && <label class="check small"><input type="checkbox" checked={opts.wire} onChange={(e) => set({ wire: (e.target as HTMLInputElement).checked })} /> Wireframe</label>}
              {info.hasBones && info.kind !== "motion" && <label class="check small"><input type="checkbox" checked={opts.bones} onChange={(e) => set({ bones: (e.target as HTMLInputElement).checked })} /> Skeleton</label>}
              {info.hasCollision && <label class="check small"><input type="checkbox" checked={opts.collision} onChange={(e) => set({ collision: (e.target as HTMLInputElement).checked })} /> Collision hulls</label>}
              {(info.lods || 0) > 1 && (
                <label class="check small">LOD
                  <select value={String(opts.lod)} style={{ width: "auto", padding: "0 6px" }} onChange={(e) => set({ lod: Number((e.target as HTMLSelectElement).value) })}>
                    {Array.from({ length: info.lods! }, (_, i) => <option key={i} value={String(i)}>{i}</option>)}
                  </select>
                </label>
              )}
              {info.kind === "points" && (
                <label class="check small">Point size
                  <input type="range" min={1} max={8} step={0.5} value={opts.point} style={{ width: 90 }} onInput={(e) => set({ point: Number((e.target as HTMLInputElement).value) })} />
                </label>
              )}
            </div>
            {anim.length > 0 && (
              <div class="panel row anim-bar" style={{ flex: 1, gap: 10, flexWrap: "nowrap" }}>
                <button class="btn small" onClick={() => { const paused = !anim.paused; stage.current?.setAnimationPaused(paused); setAnim({ ...anim, paused }); }}>
                  <Icon name={anim.paused ? "play" : "stop"} size={13} /> {anim.paused ? "Play" : "Pause"}
                </button>
                {(info.clips?.length || 0) > 1 && (
                  <select value={String(anim.clip)} style={{ width: "auto", maxWidth: 220 }} title="Motions in this file" onChange={(e) => {
                    const clip = Number((e.target as HTMLSelectElement).value);
                    const length = stage.current?.playClip(clip) || 0;
                    setAnim({ clip, time: 0, length, paused: false });
                  }}>
                    {info.clips!.map((c, i) => <option key={i} value={String(i)}>{c}</option>)}
                  </select>
                )}
                <input type="range" min={0} max={anim.length} step={0.01} value={Math.min(anim.time, anim.length)} style={{ flex: 1 }} onInput={(e) => {
                  const time = Number((e.target as HTMLInputElement).value);
                  stage.current?.setAnimationPaused(true);
                  stage.current?.seek(time);
                  setAnim({ ...anim, time, paused: true });
                }} />
                <span class="small muted" style={{ minWidth: 84, textAlign: "right" }}>{anim.time.toFixed(1)} / {anim.length.toFixed(1)} s</span>
              </div>
            )}
            {info.kind === "splat4d" && (
              <div class="panel row" style={{ flex: 1, gap: 10, flexWrap: "nowrap" }}>
                <button class="btn small" onClick={() => { const p = !playing; setPlaying(p); if (stage.current) stage.current.playing = p; }}>
                  <Icon name={playing ? "stop" : "play"} size={13} /> {playing ? "Pause" : "Play"}
                </button>
                <input type="range" min={0} max={(info.frames || 1) - 1} value={frame} style={{ flex: 1 }}
                  onInput={(e) => { const s = stage.current; if (!s) return; s.playing = false; setPlaying(false); s.setFrame(Number((e.target as HTMLInputElement).value)); }} />
                <span class="small muted" style={{ minWidth: 90, textAlign: "right" }}>frame {frame + 1}/{info.frames}</span>
              </div>
            )}
            <span class={t.inside ? "small right panel" : "small muted right"} style={t.inside ? undefined : { textShadow: "0 1px 2px #000" }}>
              {t.inside ? "drag: look around · right-drag: lean · wheel: zoom" : "drag: orbit · right-drag: pan · wheel: zoom"}</span>
          </div>
        </>
      )}
    </div>
  );
}


/** A video, with the subtitles of the same name beside it (.vtt, or .srt converted) shown as a caption track. */
function VideoView({ path }: { path: string }) {
  const [track, setTrack] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    let url: string | null = null;
    setTrack(null);
    (async () => {
      const near = await api<Record<string, string>>(`/api/files/companions?path=${encodeURIComponent(path)}`);
      for (const ext of ["vtt", "srt"]) {
        if (!near[ext]) continue;
        const r = await fetch(fileUrl(near[ext]));
        if (!r.ok) continue;
        let text = await r.text();
        if (ext === "srt") text = "WEBVTT\n\n" + text.replace(/(\d{2}:\d{2}:\d{2}),(\d{3})/g, "$1.$2");
        url = URL.createObjectURL(new Blob([text], { type: "text/vtt" }));
        if (alive) setTrack(url);
        return;
      }
    })().catch(() => undefined);
    return () => { alive = false; if (url) URL.revokeObjectURL(url); };
  }, [path]);
  return (
    <video src={fileUrl(path)} controls autoPlay loop muted playsInline style={{ flex: 1, minHeight: 0 }} data-subtitles={track ? "yes" : "no"}>
      {track && <track kind="subtitles" src={track} default label="Subtitles" />}
    </video>
  );
}
