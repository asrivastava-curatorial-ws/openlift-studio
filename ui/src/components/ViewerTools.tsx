// Viewer tools for exhibits: measure, set the real scale, and place hotspots (title, text and narration in
// English, Hindi and Kannada, plus a camera view each). Saved per file by the worker (/api/annotations) in
// the file's own coordinates, and used by the Exhibit packager.
import { useEffect, useRef, useState } from "preact/hooks";
import { api, Json, pickPaths } from "../api";
import { openTool, toast } from "../store";
import type { Stage, Up } from "../viewer/stage";
import { Icon } from "./Icon";

type View = { position: number[]; target: number[] };
type Hotspot = { id: string; position: number[]; normal: number[] | null; view: View | null;
  title: Record<string, string>; text: Record<string, string>; audio: Record<string, string> };
type Ann = { up?: Up; scale_mm_per_unit?: number; home_view?: View; hotspots: Hotspot[];
  measurements?: { a: number[]; b: number[]; label?: string }[] };

const LANGS: [string, string][] = [["en", "English"], ["hi", "हिन्दी"], ["kn", "ಕನ್ನಡ"]];
const AUDIO_EXT = [".mp3", ".wav", ".ogg", ".m4a", ".opus", ".flac"];
const dist = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const fmt = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toPrecision(3));

export function AnnotationTools({ stage, path, splat, onUp, up, upSetByUser, top }: {
  stage: Stage; path: string; splat: boolean; onUp: (u: Up) => void; up: Up; upSetByUser: number;
  /** where the tools start: just under the viewer's controls (measured, they can wrap) */ top: number }) {
  const [tool, setTool] = useState<null | "measure" | "hotspots">(null);
  const [ann, setAnn] = useState<Ann>({ hotspots: [] });
  const [loaded, setLoaded] = useState(false);
  const [saving, setSaving] = useState<"" | "saving" | "saved" | "error">("");
  const [sel, setSel] = useState<string | null>(null);
  const [lang, setLang] = useState("en");
  const [mA, setMA] = useState<number[] | null>(null);
  const [mB, setMB] = useState<number[] | null>(null);
  const [realMm, setRealMm] = useState("");
  const pins = useRef(new Map<string, HTMLDivElement>());
  const annRef = useRef(ann);
  const toolRef = useRef(tool);
  const dirty = useRef(false);
  annRef.current = ann;
  toolRef.current = tool;

  // load once per file
  useEffect(() => {
    let alive = true;
    setLoaded(false);
    api<Json>(`/api/annotations?path=${encodeURIComponent(path)}`).then((r) => {
      if (!alive) return;
      const d = r.data || {};
      setAnn({ ...d, hotspots: d.hotspots || [] });
      if (d.up) onUp(d.up);
      setLoaded(true);
    }).catch(() => setLoaded(true));
    return () => { alive = false; };
  }, [path]);

  // save shortly after every change
  useEffect(() => {
    if (!loaded || !dirty.current) return;
    setSaving("saving");
    const t = setTimeout(() => {
      api("/api/annotations", { method: "PUT", body: { path, data: annRef.current } })
        .then(() => { dirty.current = false; setSaving("saved"); })
        .catch((e) => { setSaving("error"); toast("err", `Hotspots not saved: ${e.message}`); });
    }, 700);
    return () => clearTimeout(t);
  }, [ann]);

  const update = (fn: (a: Ann) => Ann) => { dirty.current = true; setAnn((a) => fn(a)); };

  // an up axis the user picks is remembered with the file (exhibits and archives use it)
  useEffect(() => { if (upSetByUser && loaded) update((a) => ({ ...a, up })); }, [upSetByUser]);

  // pins follow the model every frame
  useEffect(() => {
    stage.onRender = () => {
      for (const h of annRef.current.hotspots) {
        const el = pins.current.get(h.id);
        if (!el) continue;
        const s = stage.toScreen(h.position, h.normal);
        el.style.transform = `translate(${s.x}px, ${s.y}px)`;
        el.style.display = s.behind ? "none" : "";
        el.classList.toggle("away", !s.facing);
      }
    };
    return () => { stage.onRender = undefined; };
  }, [stage]);

  useEffect(() => { stage.setMeasure(tool === "measure" ? mA : null, tool === "measure" ? mB : null); }, [mA, mB, tool, stage]);

  // clicks (not drags) on the model
  useEffect(() => {
    const el = stage.renderer.domElement;
    let down: { x: number; y: number; t: number } | null = null;
    const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; };
    const onUp = (e: PointerEvent) => {
      const t = toolRef.current;
      if (!down || !t || e.button !== 0) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (moved > 5) return;
      const hit = stage.pick(e.clientX, e.clientY);
      if (!hit) return;
      if (t === "measure") {
        if (!mARef.current || mBRef.current) { setMA(hit.point); setMB(null); }
        else setMB(hit.point);
      } else {
        const n = annRef.current.hotspots.length + 1;
        let id = `h${n}`;
        while (annRef.current.hotspots.some((h) => h.id === id)) id = `h${Math.floor(Math.random() * 1e6)}`;
        const h: Hotspot = { id, position: hit.point, normal: hit.normal, view: stage.getView(),
          title: { en: `Hotspot ${n}` }, text: {}, audio: {} };
        update((a) => ({ ...a, hotspots: [...a.hotspots, h] }));
        setSel(id);
      }
    };
    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointerup", onUp);
    el.style.cursor = tool ? "crosshair" : "";
    return () => { el.removeEventListener("pointerdown", onDown); el.removeEventListener("pointerup", onUp); el.style.cursor = ""; };
  }, [stage, tool]);
  const mARef = useRef(mA);
  const mBRef = useRef(mB);
  mARef.current = mA;
  mBRef.current = mB;

  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") setTool(null); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const h = ann.hotspots.find((x) => x.id === sel) || null;
  const setH = (patch: Partial<Hotspot>) => update((a) => ({ ...a, hotspots: a.hotspots.map((x) => (x.id === sel ? { ...x, ...patch } : x)) }));
  const move = (d: number) => update((a) => {
    const i = a.hotspots.findIndex((x) => x.id === sel);
    const j = i + d;
    if (i < 0 || j < 0 || j >= a.hotspots.length) return a;
    const list = a.hotspots.slice();
    [list[i], list[j]] = [list[j], list[i]];
    return { ...a, hotspots: list };
  });
  const measured = mA && mB ? dist(mA, mB) : null;
  const scale = ann.scale_mm_per_unit || 0;
  const chooseAudio = async () => {
    const r = await pickPaths({ extensions: AUDIO_EXT, title: "Narration for this hotspot" });
    if (r && r[0] && h) setH({ audio: { ...h.audio, [lang]: r[0] } });
    else if (r === null) toast("info", "Type or paste the audio file's full path in the box.");
  };
  const packageIt = () => openTool("exhibit_package", { pipeline: "exhibit_package", inputs: { model: path } });

  return (
    <>
      <div class="pins">
        {ann.hotspots.map((x, i) => (
          <div key={x.id} ref={(el) => { if (el) pins.current.set(x.id, el); else pins.current.delete(x.id); }}
            class={`pin ${x.id === sel && tool === "hotspots" ? "sel" : ""}`} title={x.title.en || x.title.hi || x.title.kn || x.id}
            onClick={() => { setTool("hotspots"); setSel(x.id); }}>{i + 1}</div>
        ))}
      </div>
      <div class="annot-dock" style={{ top }}>
      <div class="tool-bar">
        <button class={`btn small ${tool === "measure" ? "blue" : ""}`} title="Measure between two points and set the real scale"
          onClick={() => setTool(tool === "measure" ? null : "measure")}><Icon name="ruler" size={13} /> Measure</button>
        <button class={`btn small ${tool === "hotspots" ? "blue" : ""}`} title="Hotspots for the exhibit: click the model to add one"
          onClick={() => setTool(tool === "hotspots" ? null : "hotspots")}><Icon name="tag" size={13} /> Hotspots{ann.hotspots.length ? ` (${ann.hotspots.length})` : ""}</button>
        {saving && <span class="small muted">{saving === "saving" ? "Saving…" : saving === "saved" ? "Saved" : "Not saved"}</span>}
      </div>
      {tool === "measure" && (
        <div class="annot-panel panel">
          <div class="panel-title"><Icon name="ruler" size={14} /> Measure <button class="btn small right" onClick={() => setTool(null)}><Icon name="x" size={12} /></button></div>
          <div class="panel-body col">
            <div class="muted small">Click two points on the {splat ? "splat" : "model"}. Esc closes.</div>
            {measured !== null ? (
              <div class="measure-result">
                <div><b>{fmt(measured)}</b> model units</div>
                {scale > 0 && <div><b>{fmt(measured * scale)} mm</b></div>}
              </div>
            ) : <div class="muted">{mA ? "Now the second point…" : "First point…"}</div>}
            {measured !== null && (
              <div class="field">
                <label>Real length of this line</label>
                <div class="row" style={{ flexWrap: "nowrap" }}>
                  <input type="number" min="0" step="any" value={realMm} placeholder="mm" onInput={(e) => setRealMm((e.target as HTMLInputElement).value)} />
                  <button class="btn small" disabled={!(Number(realMm) > 0)} onClick={() => {
                    update((a) => ({ ...a, scale_mm_per_unit: Number(realMm) / measured! }));
                    toast("ok", `Scale set: 1 unit = ${fmt(Number(realMm) / measured!)} mm`);
                  }}>Set scale</button>
                </div>
              </div>
            )}
            <div class="small">{scale > 0
              ? <>Scale: 1 unit = {fmt(scale)} mm · model ≈ {fmt(stage.modelSize() * scale)} mm across <a href="#" onClick={(e) => { e.preventDefault(); update((a) => ({ ...a, scale_mm_per_unit: undefined })); }}>clear</a></>
              : <span class="muted">No real scale yet. Measure a known length (a ruler, a scale bar, the object's width) and enter it above. The exhibit uses it for true-size AR.</span>}</div>
          </div>
        </div>
      )}
      {tool === "hotspots" && (
        <div class="annot-panel panel">
          <div class="panel-title"><Icon name="tag" size={14} /> Hotspots <button class="btn small right" onClick={() => setTool(null)}><Icon name="x" size={12} /></button></div>
          <div class="panel-body col">
            <div class="muted small">Click the {splat ? "splat" : "model"} to add a hotspot. Each keeps the current view, so visitors fly there when they tap it.</div>
            <div class="hs-list">
              {ann.hotspots.map((x, i) => (
                <div key={x.id} class={`hs-item ${x.id === sel ? "active" : ""}`} onClick={() => { setSel(x.id); if (x.view) stage.setView(x.view); }}>
                  <span class="pin static">{i + 1}</span><span class="ellipsis">{x.title.en || x.title.hi || x.title.kn || "(untitled)"}</span>
                </div>
              ))}
              {!ann.hotspots.length && <div class="muted small">No hotspots yet.</div>}
            </div>
            {h && (
              <div class="hs-edit col">
                <div class="seg small">{LANGS.map(([k, l]) => <div key={k} class={`seg-item ${lang === k ? "active" : ""}`} onClick={() => setLang(k)}>{l}</div>)}</div>
                <input type="text" value={h.title[lang] || ""} placeholder="Title" maxLength={200}
                  onInput={(e) => setH({ title: { ...h.title, [lang]: (e.target as HTMLInputElement).value } })} />
                <textarea rows={4} value={h.text[lang] || ""} placeholder="What visitors read" maxLength={4000}
                  onInput={(e) => setH({ text: { ...h.text, [lang]: (e.target as HTMLTextAreaElement).value } })} />
                <div class="row" style={{ flexWrap: "nowrap" }}>
                  <input type="text" value={h.audio[lang] || ""} placeholder="Narration file (optional)"
                    onInput={(e) => setH({ audio: { ...h.audio, [lang]: (e.target as HTMLInputElement).value } })} />
                  <button class="btn small" onClick={chooseAudio}>Choose…</button>
                </div>
                <div class="row">
                  <button class="btn small" title="Visitors fly to this view when they tap the hotspot" onClick={() => { setH({ view: stage.getView() }); toast("ok", "View saved for this hotspot"); }}><Icon name="camera" size={12} /> Use this view</button>
                  <button class="btn small" title="Move up" onClick={() => move(-1)}>↑</button>
                  <button class="btn small" title="Move down" onClick={() => move(1)}>↓</button>
                  <button class="btn small danger right" title="Delete this hotspot" onClick={() => { update((a) => ({ ...a, hotspots: a.hotspots.filter((x) => x.id !== sel) })); setSel(null); }}><Icon name="trash" size={12} /></button>
                </div>
              </div>
            )}
            <div class="row" style={{ marginTop: 6 }}>
              <button class="btn small" title="Where the exhibit starts and returns after the idle time" onClick={() => { update((a) => ({ ...a, home_view: stage.getView() })); toast("ok", "Start view saved"); }}>
                <Icon name="home" size={12} /> Set start view</button>
              <button class="btn small blue right" onClick={packageIt}><Icon name="monitor" size={12} /> Package as exhibit…</button>
            </div>
          </div>
        </div>
      )}
      </div>
    </>
  );
}
