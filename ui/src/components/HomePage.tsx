// Home: "What do you want to make?" — search, templates, every tool by task, recent results and
// a summary of this PC.
import { useEffect, useMemo, useState } from "preact/hooks";
import { Json } from "../api";
import { go, openInViewer, openTool, openWorkspace, refreshAssets, useStore, viewOf } from "../store";
import { AssetThumb, CompatBadge, WORKSPACES } from "./common";
import { Icon } from "./Icon";

export const TEMPLATES: { id: string; title: string; text: string; pipeline: string; params: Json; icon: string }[] = [
  { id: "kiosk-object", title: "Museum object → kiosk-ready 3D model", text: "One photo of an object becomes a textured model, packaged for Godot at real size.",
    pipeline: "image_to_mesh", params: { game_ready: true, game_engine: "godot" }, icon: "shapes" },
  { id: "room-scan", title: "Walk-around video → 3D scene", text: "Film slowly around a gallery or object; get a Gaussian splat you can fly through.",
    pipeline: "photos_to_splat", params: { quality: "standard" }, icon: "camera" },
  { id: "vr-video", title: "Exhibit film → VR stereo", text: "Any 2D film becomes full side-by-side 3D for headsets and 3D projectors.",
    pipeline: "stereo", params: {}, icon: "glasses" },
  { id: "words-picture", title: "Words → picture", text: "Photographs, museum illustrations, posters, blueprints. A few versions in seconds, on this PC.",
    pipeline: "text_to_image", params: {}, icon: "image" },
  { id: "tourists", title: "Take the tourists out of a photo", text: "Paint over people, wires or bins, or name them; the background is continued.",
    pipeline: "fill_image", params: { action: "remove" }, icon: "eraser" },
  { id: "catalogue", title: "Artefact photos → catalogue cut-outs", text: "Transparent or white background, centred on a square, many at once.",
    pipeline: "cutout_image", params: { background: "white", square: true, shadow: true }, icon: "scissors" },
  { id: "old-photo", title: "Small or old picture → large print", text: "2 to 4 times larger with clean edges, for posters and 4K screens.",
    pipeline: "upscale_image", params: { factor: 4 }, icon: "zoom" },
  { id: "alive", title: "Painting or diagram → moving clip", text: "A still picture comes to life for a few seconds, for a screen next to the original.",
    pipeline: "text_to_video", params: {}, icon: "film" },
  { id: "story", title: "Story → narrated animated film", text: "Storyboard first; then the shots, narration in 20 Indian languages, music, titles and subtitles.",
    pipeline: "story_film", params: { make: "storyboard" }, icon: "film" },
  { id: "place", title: "Describe a place, stand in it", text: "A 360° place with real depth for Quest and projection: a workshop, a cave, a lost city.",
    pipeline: "picture_to_scene", params: { view: "360" }, icon: "glasses" },
  { id: "words-3d", title: "Words → 3D model", text: "Describe a prop or a figure; it is drawn, then turned into a model for print, games or exhibits.",
    pipeline: "text_to_3d", params: {}, icon: "cube" },
  { id: "parts", title: "Machine photo → exploded view", text: "One picture becomes a model in separate parts, with an exploded copy for explainers and puzzles.",
    pipeline: "image_to_parts", params: {}, icon: "layers" },
  { id: "walk", title: "Make a character move", text: "Film yourself with any camera; the movement is put on your rigged character.",
    pipeline: "video_to_motion", params: {}, icon: "run" },
  { id: "part-text", title: "Part from a description → STEP", text: "Type the dimensions; a local AI writes editable CAD and checks it builds.",
    pipeline: "text_to_cad", params: {}, icon: "text" },
  { id: "part-scan", title: "Scanned part → editable CAD", text: "A mesh or photo of a simple part becomes CadQuery code plus STEP.",
    pipeline: "parametric_cad", params: { candidates: 6 }, icon: "code" },
  { id: "rig-godot", title: "Character → rigged for Godot", text: "Predict a skeleton and skin weights, then package it for the game engine.",
    pipeline: "auto_rig", params: { game_ready: true, game_engine: "godot" }, icon: "bone" },
  { id: "turntable", title: "Turntable photos → clean object splat", text: "Photos on a turntable or in a photo tent: the backdrop is masked out, only the object is trained.",
    pipeline: "photos_to_splat", params: { background: "backdrop", quality: "standard" }, icon: "camera" },
  { id: "exhibit", title: "Scan → touch-screen & Quest exhibit", text: "Optimise a scan, add hotspots in three languages, get one offline HTML exhibit and a WebXR version.",
    pipeline: "exhibit_package", params: { preset: "kiosk" }, icon: "monitor" },
  { id: "archive", title: "Results → archival package", text: "BagIt package with glTF + PLY, Dublin Core metadata, paradata and a printable report.",
    pipeline: "archive", params: {}, icon: "file" },
  { id: "logo-svg", title: "Logo or scan → editable SVG", text: "Trace a picture into vector shapes that CorelDRAW, Inkscape and Illustrator can edit.",
    pipeline: "image_to_svg", params: { preset: "logo" }, icon: "wand" },
  { id: "exhibit-song", title: "Theme song for an exhibit or show", text: "Describe it, in Hindi, English or 48 more languages; a local model writes the lyrics and sings them.",
    pipeline: "text_to_song", params: { mode: "describe" }, icon: "music" },
  { id: "audio-guide", title: "Audio guide in Kannada, Hindi or English", text: "Paste the label text; get natural narration and matching captions, ready for a kiosk.",
    pipeline: "text_to_speech", params: { language: "kn" }, icon: "mic" },
  { id: "film-subtitles", title: "Subtitles for a film, talk or interview", text: "SRT and WebVTT subtitles and a transcript, in the language spoken or in English.",
    pipeline: "transcribe", params: {}, icon: "text" },
  { id: "karaoke", title: "Sing-along lyric video", text: "A song's lyrics filling in word by word, with a visualiser — for screens and YouTube.",
    pipeline: "lyric_video", params: {}, icon: "film" },
  { id: "kiosk-sound", title: "Same volume on every kiosk", text: "Level a whole gallery's audio and videos to one loudness, with seamless loops.",
    pipeline: "audio_finish", params: { preset: "kiosk" }, icon: "sliders" },
  { id: "silent-film", title: "Sound for a silent clip", text: "Footsteps, machines, rain, crowds — made to match what happens in the video.",
    pipeline: "sound_effects", params: {}, icon: "sparkles" },
];

/** Shown before "All templates"; a search looks through every one. */
const FIRST = ["kiosk-object", "words-picture", "catalogue", "tourists", "room-scan", "place", "story", "audio-guide", "exhibit"];

const hello = () => {
  const h = new Date().getHours();
  return h < 12 ? "Good morning" : h < 17 ? "Good afternoon" : "Good evening";
};

export function HomePage() {
  const pipelines = useStore((s) => s.pipelines);
  const assets = useStore((s) => s.assets);
  const loaded = useStore((s) => s.assetsLoaded);
  const [q, setQ] = useState("");
  const [allTpl, setAllTpl] = useState(false);
  useEffect(() => { refreshAssets().catch(() => {}); }, []);
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const match = (text: string) => words.every((w) => text.toLowerCase().includes(w));
  const tools = pipelines.filter((p) => !words.length || match(`${p.task} ${p.title} ${p.description} ${(p.keywords || []).join(" ")} ${p.group}`));
  const templates = TEMPLATES.filter((t) => pipelines.some((p) => p.id === t.pipeline) && (!words.length || match(`${t.title} ${t.text}`)));
  const shownTpl = allTpl || words.length ? templates : FIRST.map((id) => templates.find((t) => t.id === id)).filter(Boolean) as typeof templates;
  const recent = assets.filter((a) => a.exists && a.source?.type === "job").slice(0, 8);
  const go1 = () => { if (templates[0] && !tools.length) startTemplate(templates[0], pipelines); else if (tools[0]) openTool(tools[0].id); };
  return (
    <div class="home">
      <div class="home-main">
        <div class="hero">
          <div class="muted">{hello()}.</div>
          <h1>What do you want to make?</h1>
          <div class="hero-search">
            <Icon name="search" size={18} />
            <input type="text" value={q} autoFocus placeholder="Search tools: e.g. “3D from a photo”, “remove background”, “STEP”, “VR video”…"
              onInput={(e) => setQ((e.target as HTMLInputElement).value)}
              onKeyDown={(e) => { if (e.key === "Enter") go1(); }} />
            <span class="kbd">Ctrl K</span>
          </div>
        </div>

        {templates.length > 0 && (
          <>
            <div class="section-title"><Icon name="wand" size={14} /> Start from a template
              {!words.length && <a href="#" class="right" onClick={(e) => { e.preventDefault(); setAllTpl(!allTpl); }}>
                {allTpl ? "Fewer" : `All ${templates.length} templates`}</a>}</div>
            <div class="tpl-grid">
              {shownTpl.map((t) => (
                <div key={t.id} class="tpl card" onClick={() => startTemplate(t, pipelines)}>
                  <div class="tpl-icon"><Icon name={t.icon} size={18} /></div>
                  <div><h3>{t.title}</h3><p class="muted small">{t.text}</p></div>
                </div>
              ))}
            </div>
          </>
        )}

        <div class="section-title"><Icon name="grid" size={14} /> All tools</div>
        {tools.length === 0 && <div class="muted">Nothing matches “{q}”.</div>}
        <div class="tool-cols">
          {WORKSPACES.map((ws) => {
            const list = tools.filter((p) => p.workspace === ws.id);
            if (!list.length) return null;
            return (
              <div key={ws.id} class="tool-group">
                <div class="tool-group-head" onClick={() => openWorkspace(ws.id)}><Icon name={ws.icon} size={14} /> {ws.label}
                  <Icon name="arrow" size={13} /></div>
                {list.map((p) => <ToolRow key={p.id} p={p} />)}
              </div>
            );
          })}
        </div>

        <div class="section-title"><Icon name="clock" size={14} /> Recent results
          <a href="#" class="right" onClick={(e) => { e.preventDefault(); go("library"); }}>Open the Library →</a></div>
        {recent.length === 0 ? <div class="muted small">{loaded ? "Results appear here after your first job." : "…"}</div> : (
          <div class="tiles compact">
            {recent.map((a) => (
              <div key={a.key} class="tile" title={a.path} onClick={() => openInViewer(viewOf(a))}>
                <AssetThumb a={a} />
                <div class="tile-text"><div class="ellipsis">{a.label}</div><div class="muted small ellipsis">{a.source?.job_title}</div></div>
              </div>
            ))}
          </div>
        )}
      </div>
      <ThisPc />
    </div>
  );
}

function ToolRow({ p }: { p: Json }) {
  const ready = !p.missing?.length;
  return (
    <div class="tool-row" onClick={() => openTool(p.id)} title={p.description}>
      <div class="tool-icon"><Icon name={p.icon} size={16} /></div>
      <div class="col" style={{ gap: 0, minWidth: 0, flex: 1 }}>
        <div class="ellipsis">{p.task || p.title}</div>
        <div class="muted small ellipsis">{p.title}</div>
      </div>
      {p.compat && p.compat.level === "err" ? <CompatBadge c={p.compat} />
        : ready ? <span class="badge ok">ready</span> : <span class="badge warn" title={p.missing.map((m: Json) => m.label).join("\n")}>install</span>}
    </div>
  );
}

export function startTemplate(t: { pipeline: string; params: Json }, pipelines: Json[]) {
  const p = pipelines.find((x) => x.id === t.pipeline);
  if (!p) return;
  openTool(p.id, { pipeline: p.id, inputs: {}, params: t.params });
}

function ThisPc() {
  const profile = useStore((s) => s.profile);
  const backends = useStore((s) => s.backends);
  const installed = useMemo(() => backends.filter((b) => ["installed", "ready"].includes(b.status.state)).length, [backends]);
  if (!profile) return <aside class="home-side" />;
  const g = profile.main_gpu;
  return (
    <aside class="home-side">
      <div class="card pc-card">
        <div class="row"><Icon name="monitor" /><h3>This PC</h3><span class="badge info right">{profile.tier.label}</span></div>
        <dl class="kv compact">
          <dt>GPU</dt><dd>{g ? `${g.name.replace("NVIDIA ", "")}${g.vram_mb ? ` · ${Math.round(g.vram_mb / 1024)} GB` : ""}` : "none found"}</dd>
          <dt>CPU</dt><dd>{profile.cpu.name.replace(/\(R\)|\(TM\)|CPU|Processor/g, "").replace(/\s+/g, " ").trim()}{profile.cpu.threads ? ` · ${profile.cpu.threads} threads` : ""}</dd>
          <dt>RAM</dt><dd>{profile.ram.total_gb} GB</dd>
          {profile.disk?.storage && <><dt>Storage</dt><dd>{profile.disk.storage.free_gb} GB free</dd></>}
          <dt>Engines</dt><dd>{installed} of {backends.length} installed</dd>
        </dl>
        <button class="btn small" onClick={() => go("engines")}><Icon name="box" size={13} /> Engine Manager</button>
      </div>
      <div class="card pc-card">
        <h3>Works offline</h3>
        <p class="muted small">Every engine runs on this PC. After an engine and its weights are installed, no internet or account is needed.</p>
      </div>
    </aside>
  );
}
