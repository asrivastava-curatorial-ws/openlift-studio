// Pieces shared by the workspaces, Home, Library, Jobs and the Viewer.
import { useEffect, useRef, useState } from "preact/hooks";
import { fileUrl, Json } from "../api";
import { openInViewer, useAsInput, useStore } from "../store";
import { Icon } from "./Icon";

export const WORKSPACES: { id: string; label: string; icon: string; blurb: string }[] = [
  { id: "3d", label: "3D Studio", icon: "shapes", blurb: "3D models and splats from one or a few pictures, and game-ready assets." },
  { id: "reconstruction", label: "Capture & Reconstruct", icon: "camera", blurb: "Photos or video of real places and objects into 3D and 4D scenes." },
  { id: "image", label: "Image Studio", icon: "image", blurb: "Pictures from words, changes by instruction or brush, clean cut-outs and large prints — all on this PC." },
  { id: "video", label: "Video", icon: "film", blurb: "Clips from words or pictures, subjects cut out of footage, sharper video, and stereo 3D for VR headsets." },
  { id: "animation", label: "Animation", icon: "run", blurb: "Stories into narrated films, animated 3D models from video or words, and body movement onto your characters." },
  { id: "cad", label: "CAD Studio", icon: "ruler", blurb: "Design parts from a description, turn meshes into STEP, rebuild scans as editable CAD." },
  { id: "character", label: "Characters", icon: "bone", blurb: "Skeletons and skin weights so characters can be animated." },
  { id: "exhibit", label: "Exhibits & Archive", icon: "monitor", blurb: "Optimise scans, finish splats, package touch-screen and Quest exhibits, and archive results with a digitisation report." },
  { id: "graphics", label: "Graphics", icon: "layers", blurb: "Editable vector graphics (SVG) for CorelDRAW, Inkscape and Illustrator: drawn from a description or traced from a picture." },
  { id: "audio", label: "Audio", icon: "music", blurb: "Songs, narration in Indian languages, subtitles, stems, sound effects, lyric videos and kiosk-ready sound — all on this PC." },
];

export const EXT: Record<string, string[]> = {
  image: [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"],
  video: [".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts"],
  mesh: [".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".fbx", ".vrm"],
  splat: [".spz", ".splat", ".ply"],      // .ply is listed under mesh first; the worker tells them apart
  audio: [".mp3", ".wav", ".ogg", ".m4a", ".flac", ".opus"],
  cad: [".step", ".stp", ".iges", ".igs", ".brep", ".brp"],
  subtitles: [".lrc", ".srt", ".vtt"],
  motion: [".bvh"],
};

/** The same file classes the worker uses for tool inputs (pipelines.classify). */
export function inputKind(path: string): string {
  const ext = (/\.[^./\\]+$/.exec(path)?.[0] || "").toLowerCase();
  for (const [k, list] of Object.entries(EXT)) if (list.includes(ext)) return k;
  return "unknown";
}

export const KIND_ICON: Record<string, string> = {
  splat: "sparkles", splat4d: "film", mesh: "cube", cad: "ruler", code: "code", video: "play", image: "eye",
  folder: "folder", pointcloud: "sparkles", file: "file", audio: "music", subtitles: "text", motion: "run", storyboard: "film",
};

/** Tools that can take this file as an input: [{pipeline, input, title, task, icon}]. Artifacts whose
 *  kind is known to be a splat / CAD file / code are not offered to mesh tools even if the extension fits. */
export function sendTargets(path: string, kind: string | undefined, pipelines: Json[]) {
  if (kind === "storyboard") {          // a film's folder goes back into the film tool, to be changed and filmed
    const p = pipelines.find((x) => x.id === "story_film");
    return p ? [{ pipeline: p.id, input: p.inputs[0], title: p.title, task: "Go on with this storyboard", icon: p.icon }] : [];
  }
  if (kind && ["splat4d", "code", "folder"].includes(kind)) return [];
  // the worker sniffs .ply files (mesh or Gaussian splat); here the artifact's kind says which
  let k = kind === "splat" ? "splat" : kind === "cad" ? "cad" : kind === "audio" ? "audio" : inputKind(path);
  if (kind === "pointcloud" || (kind === "file" && k === "mesh" && /\.ply$/i.test(path))) k = "unknown";
  const rigOnly = /\.(fbx|vrm)$/i.test(path);   // only Auto-rig reads FBX/VRM; the mesh tools use trimesh formats
  const out: Json[] = [];
  for (const p of pipelines) {
    if (rigOnly && p.id !== "auto_rig" && p.id !== "archive") continue;
    const inp = (p.inputs || []).find((i: Json) => (k !== "unknown" && i.kinds.includes(k)) || i.kinds.includes("any"));
    if (inp) out.push({ pipeline: p.id, input: inp, title: p.title, task: p.task || p.title, icon: p.icon });
  }
  return out;
}

export function sendTo(target: Json, path: string) {
  useAsInput(target.pipeline, { [target.input.id]: target.input.multiple ? [path] : path });
}

export const VIEWABLE = /\.(glb|gltf|vrm|obj|stl|ply|fbx|dae|3mf|bvh|step|stp|iges|igs|brep|brp|usdz|usd|usda|usdc|blend|abc|splat|spz|ksplat|sog|mp4|webm|mov|m4v|mkv|png|jpg|jpeg|webp|gif|bmp|svg|py|json|txt|lrc|srt|vtt|wav|flac|mp3|ogg|m4a|opus)$/i;

/** "Send to…" button with a menu of tools that accept the file, plus Open in Viewer. */
export function SendToMenu({ path, kind, label, up, more, small = true }: { path: string; kind?: string; label?: string; up?: string; more?: Json; small?: boolean }) {
  const pipelines = useStore((s) => s.pipelines);
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  const targets = sendTargets(path, kind, pipelines);
  if (!targets.length) return null;
  return (
    <div class="menu-anchor" ref={ref}>
      <button class={`btn ${small ? "small" : ""}`} title="Use this file in another tool" onClick={() => setOpen(!open)}>
        <Icon name="send" size={13} /> Send to…</button>
      {open && (
        <div class="menu">
          {targets.map((t) => (
            <div key={t.pipeline} class="menu-item" onClick={() => { setOpen(false); sendTo(t, path); }}>
              <Icon name={t.icon} size={14} /><div><div>{t.task}</div><div class="muted small">{t.title}</div></div>
            </div>
          ))}
          {VIEWABLE.test(path) && (
            <div class="menu-item" onClick={() => { setOpen(false); openInViewer({ path, kind: kind || "file", label, up, inside: more?.inside, before: more?.before }); }}>
              <Icon name="eye" size={14} /><div>Open in the Viewer</div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

const LEVEL_CLS: Record<string, string> = { ok: "ok", info: "info", warn: "warn", err: "err" };

export function CompatBadge({ c }: { c?: Json | null }) {
  if (!c) return null;
  return <span class={`badge ${LEVEL_CLS[c.level] || ""}`} title={(c.reasons || []).join("\n")}>{c.label}</span>;
}

const LICENCE_CLS: Record<string, string> = { foss: "ok", "open-weight": "info", "non-commercial": "warn", "research-only": "warn",
  restricted: "err", unverified: "" };
const LICENCE_LABEL: Record<string, string> = { foss: "FOSS", "open-weight": "Open weights", "non-commercial": "Non-commercial",
  "research-only": "Research only", restricted: "Restricted licence", unverified: "Licence unverified" };

export function LicenceBadge({ cls, title }: { cls?: string; title?: string }) {
  if (!cls) return null;
  return <span class={`badge ${LICENCE_CLS[cls] || ""}`} title={title}>{LICENCE_LABEL[cls] || cls}</span>;
}

/** "Tested on RTX A4000 16 GB · ~2 min" from an engine's validation record, for one tool: only a run that
 *  exercised this tool counts (runs list their tools; an engine can be tested through another tool). */
export function testedLine(v?: Json | null, pipeline?: string): string {
  if (!v || v.status !== "validated") return "Not yet tested on real hardware";
  const runs: Json[] = (v.runs || []).filter((r: Json) => !pipeline || !r.pipelines || r.pipelines.includes(pipeline));
  if (!runs.length) return "This tool is not yet tested on real hardware";
  const gpu = (v.hardware || "").split(" · ")[0];
  const run = runs[0];
  return `Tested on ${gpu} · ${run.seconds < 90 ? `${Math.round(run.seconds)} s` : `${Math.round(run.seconds / 60)} min`} (${run.what})`;
}

/** The record of the engine that was run for this tool, whichever of its engines that is. */
export const testedWith = (p: Json): Json | undefined => (p.engines || []).map((e: Json) => e.validation)
  .find((v: Json) => (v?.runs || []).some((r: Json) => r.pipelines?.includes(p.id))) || p.engines?.[0]?.validation;

export const fmtSize = (n?: number | null) => {
  if (n == null) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
};

/** Picture for a library item: the image itself, a video's first frame, the viewer-made thumbnail of a
 *  3D file, or an icon with the file type. */
export function AssetThumb({ a }: { a: Json }) {
  const [broken, setBroken] = useState(false);
  if (!a.exists) return <div class="thumb empty-thumb"><Icon name="alert" size={22} /><span>missing</span></div>;
  if (!broken && a.kind === "image") return <div class="thumb"><img src={fileUrl(a.path)} loading="lazy" onError={() => setBroken(true)} alt="" /></div>;
  if (!broken && a.thumb) return <div class="thumb"><img src={fileUrl(a.thumb)} loading="lazy" onError={() => setBroken(true)} alt="" /></div>;
  if (!broken && a.kind === "video") return <div class="thumb"><video src={fileUrl(a.path) + "#t=0.5"} preload="metadata" muted playsInline onError={() => setBroken(true)} /></div>;
  return (
    <div class={`thumb empty-thumb k-${a.kind}`}>
      <Icon name={KIND_ICON[a.kind] || "file"} size={26} />
      <span>{(a.ext || "").replace(".", "").toUpperCase() || a.kind}</span>
    </div>
  );
}

export function Empty({ icon, title, children }: { icon: string; title: string; children?: any }) {
  return (
    <div class="empty-state">
      <div class="empty-icon"><Icon name={icon} size={26} /></div>
      <h3>{title}</h3>
      {children && <div class="muted">{children}</div>}
    </div>
  );
}
