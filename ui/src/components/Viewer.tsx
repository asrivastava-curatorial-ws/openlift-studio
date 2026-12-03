import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { api, ApiError, fileUrl, Json, pickPaths, reveal } from "../api";
import { go, openInViewer, toast, useStore, ViewTarget } from "../store";
import type { Loaded, Stage, Up } from "../viewer/stage";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";

const MODEL_RE = /\.(glb|gltf|vrm|obj|stl|ply|fbx|dae|3mf|splat|spz|ksplat|sog)$/i;
// Converted to .glb by the worker first (CAD in the CAD tool's environment, the rest in Blender's).
const CAD_RE = /\.(step|stp|iges|igs|brep|brp)$/i;
const CONVERT_RE = /\.(step|stp|iges|igs|brep|brp|usdz|usd|usda|usdc|blend|abc)$/i;
const VIDEO_RE = /\.(mp4|webm|mov|m4v|mkv)$/i;
const IMAGE_RE = /\.(png|jpe?g|webp|gif|bmp|svg)$/i;
const TEXT_RE = /\.(py|json|txt|log|csv|mtl)$/i;
const OPEN_EXT = ["glb", "gltf", "vrm", "obj", "stl", "ply", "fbx", "dae", "3mf", "splat", "spz", "ksplat", "sog",
  "step", "stp", "iges", "igs", "brep", "brp", "usdz", "usd", "usda", "usdc", "blend", "abc",
  "json", "mp4", "webm", "mov", "m4v", "mkv", "png", "jpg", "jpeg", "webp", "gif", "bmp", "svg", "py", "txt", "log", "csv", "mtl"];

const base = (p: string) => p.split(/[\\/]/).pop() || p;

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

function modeOf(t: ViewTarget): "3d" | "video" | "image" | "text" | "none" {
  if (t.kind === "splat4d" || MODEL_RE.test(t.path) || CONVERT_RE.test(t.path)) return "3d";
  if (VIDEO_RE.test(t.path)) return "video";
  if (IMAGE_RE.test(t.path)) return "image";
  if (TEXT_RE.test(t.path)) return "text";
  return "none";
}

function kindOf(path: string): string {
  if (/sequence\.json$/i.test(path)) return "splat4d";
  if (/\.(splat|spz|ksplat|sog)$/i.test(path)) return "splat";
  if (CAD_RE.test(path)) return "cad";
  if (MODEL_RE.test(path) || CONVERT_RE.test(path)) return "mesh";
  if (VIDEO_RE.test(path)) return "video";
  if (IMAGE_RE.test(path)) return "image";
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
              if (a) openInViewer({ path: a.path, kind: a.kind, label: a.label, up: a.up });
            }}>
              <option value="">Recent results…</option>
              {recent.map((a, i) => <option key={a.path} value={String(i)}>{a.label} — {a.job}</option>)}
            </select>
          )}
          <button class="btn small" onClick={open}><Icon name="folder" size={13} /> Open file…</button>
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
          <div>Open a splat, 4D sequence, mesh, CAD model, point cloud, stereo video or image — from OpenLift or anywhere else.</div>
          <div class="small">Splats: .ply .splat .spz .ksplat .sog · Meshes: .glb .gltf .obj .stl .ply .fbx .dae .3mf .vrm · CAD: .step .iges .brep ·
            USD &amp; Blender: .usdz .usd .blend .abc · 4D: sequence.json</div>
          <div class="small muted">CAD files open once the CAD tool is installed (Models); USD and .blend files need the Blender tool.</div>
          {recent.slice(0, 6).map((a) => (
            <button key={a.path} class="btn small" style={{ maxWidth: 480 }} onClick={() => openInViewer({ path: a.path, kind: a.kind, label: a.label, up: a.up })}>
              <Icon name={a.kind === "splat" || a.kind === "splat4d" ? "sparkles" : a.kind === "video" ? "play" : "cube"} size={13} />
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
      <video src={fileUrl(t.path)} controls autoPlay loop muted playsInline style={{ flex: 1, minHeight: 0 }} />
      <div class="muted small" style={{ padding: "8px 14px" }}>
        {/_(LRF?|RLF?|TBF?|VR180)\b|anaglyph|red_cyan|sbs/i.test(base(t.path)) ? "Stereo video — watch it in a VR player (Quest: Skybox, DeoVR, Moon) or on a 3D TV in side-by-side mode." : base(t.path)}
      </div>
    </div>
  );
  if (m === "image") return (
    <div class="viewer" style={{ display: "grid", placeItems: "center" }}>
      <img src={fileUrl(t.path)} alt={t.label || ""} style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }} />
    </div>
  );
  if (m === "text") return <TextView t={t} />;
  return <div class="empty">This file type can't be previewed here. Use “Show in folder” to open it in another program.</div>;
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
  const [tris, setTris] = useState<number | null>(null);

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
        s.frameView();
        if (res.kind === "splat" || res.kind === "splat4d" || res.kind === "points") {
          s.setGrid(false);
          setOpts((o) => ({ ...o, grid: false }));
        }
        if (res.kind === "splat") {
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
  const changeUp = (u: Up) => {
    setUp(u);
    stage.current?.setUp(u);
    stage.current?.frameView();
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
    <div class="viewer">
      <div ref={host} style={{ position: "absolute", inset: 0 }} />
      {status && (
        <div class="center"><div class="col" style={{ alignItems: "center", gap: 8, width: 320 }}>
          <span class="spin" /> <span>{status.text}</span>
          {status.f > 0 && <div class="progress" style={{ width: "100%" }}><div style={{ width: `${Math.round(status.f * 100)}%` }} /></div>}
        </div></div>
      )}
      {error && <div class="center"><div class="callout err" style={{ maxWidth: 520, pointerEvents: "auto" }}>{error}
        {needsTool && <div style={{ marginTop: 10 }}><button class="btn small" onClick={() => go("models")}>Open Models</button></div>}</div></div>}
      {info && (
        <>
          <div class="hud">
            <div class="panel col" style={{ gap: 2, minWidth: 200 }}>
              <div class="row"><span class="badge info">{info.kind === "splat4d" ? "4D splat" : info.kind === "splat" ? "Gaussian splat" : info.kind === "points" ? "Point cloud" : "Mesh"}</span></div>
              <dl class="kv" style={{ gridTemplateColumns: "auto 1fr", marginTop: 4 }}>
                {info.info.map(([k, v]) => [<dt key={k}>{k}</dt>, <dd key={k + "v"}>{k === "Triangles" && tris !== null ? tris.toLocaleString("en-US") : v}</dd>])}
              </dl>
            </div>
            <div class="panel row right" style={{ gap: 6 }}>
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
          <div class="bottom">
            <div class="panel row" style={{ gap: 14 }}>
              <label class="check small"><input type="checkbox" checked={opts.grid} onChange={(e) => set({ grid: (e.target as HTMLInputElement).checked })} /> Grid</label>
              <label class="check small"><input type="checkbox" checked={opts.rotate} onChange={(e) => set({ rotate: (e.target as HTMLInputElement).checked })} /> Turntable</label>
              {info.kind === "mesh" && <label class="check small"><input type="checkbox" checked={opts.wire} onChange={(e) => set({ wire: (e.target as HTMLInputElement).checked })} /> Wireframe</label>}
              {info.hasBones && <label class="check small"><input type="checkbox" checked={opts.bones} onChange={(e) => set({ bones: (e.target as HTMLInputElement).checked })} /> Skeleton</label>}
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
            <span class="small muted right" style={{ textShadow: "0 1px 2px #000" }}>drag: orbit · right-drag: pan · wheel: zoom</span>
          </div>
        </>
      )}
    </div>
  );
}
