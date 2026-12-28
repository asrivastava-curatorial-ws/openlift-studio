// Inputs and parameters of a tool (rendered from the worker's pipeline schema).
import { useState } from "preact/hooks";
import { api, fileUrl, fmtTime, Json, pickPaths } from "../api";
import { refreshVoices, setState, toast, useStore } from "../store";
import { EXT, inputKind } from "./common";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";
import { MaskPainter } from "./MaskPainter";

export function visible(param: Json, values: Json) {
  if (!param.visible_if) return true;
  return Object.entries(param.visible_if).every(([k, allowed]) => (allowed as any[]).includes(values[k]));
}

export function InputField({ spec, value, onChange, over, labels }: { spec: Json; value: any; onChange: (v: any) => void; over?: string; labels?: string[] }) {
  const [browser, setBrowser] = useState<null | { directory: boolean }>(null);
  const [painting, setPainting] = useState(false);
  const items: string[] = Array.isArray(value) ? value : value ? [value] : [];
  const exts: string[] = spec.kinds.includes("any") ? [] : Array.from(new Set<string>(spec.kinds.flatMap((k: string) => EXT[k] || [])));
  const allowFolder = spec.kinds.includes("folder");
  const add = (paths: string[] | null) => {
    if (!paths || !paths.length) return;
    onChange(spec.multiple ? Array.from(new Set([...items, ...paths])) : paths[0]);
  };
  const choose = async (directory: boolean) => {
    const native = await pickPaths({ directory, multiple: spec.multiple, extensions: directory || !exts.length ? undefined : exts, title: spec.label });
    if (native === null) setBrowser({ directory });
    else add(native);
  };
  const remove = (p: string) => onChange(spec.multiple ? items.filter((x) => x !== p) : null);
  const earlier = (k: number) => onChange([...items.slice(0, k - 1), items[k], items[k - 1], ...items.slice(k + 1)]);
  const ordered = !!labels?.length && items.length > 1;
  const images = items.filter((p) => inputKind(p) === "image");
  const video = items.find((p) => inputKind(p) === "video");
  return (
    <div class="field">
      <label>{spec.label}{spec.required && <span class="muted">*</span>}</label>
      {spec.help && <div class="help">{spec.help}</div>}
      {spec.paint && (
        <div class="row" style={{ marginBottom: 6 }}>
          <button class="btn small blue" disabled={!over} title={over ? "" : "Add the picture first"} onClick={() => setPainting(true)}>
            <Icon name="brush" size={13} /> {items.length ? "Change what is painted" : "Paint the part"}</button>
        </div>
      )}
      {images.length > 0 && (
        <div class={`previews ${images.length === 1 ? "single" : ""}`}>
          {images.slice(0, 12).map((p, k) => ordered
            ? <figure key={p}><img src={fileUrl(p)} alt="" title={p} loading="lazy" /><figcaption>{labels![k] || "not used"}</figcaption></figure>
            : <img key={p} src={fileUrl(p)} alt="" title={p} loading="lazy" />)}
          {images.length > 12 && <div class="more">+{images.length - 12}</div>}
        </div>
      )}
      {video && <video class="preview-video" src={fileUrl(video)} controls muted preload="metadata" />}
      <div class="files">
        {items.map((p, k) => (
          <div key={p} class="file-chip"><Icon name="file" size={13} /><span title={p}>{"\u200E" + p + "\u200E"}</span>
            {ordered && k > 0 && <button class="btn ghost small" title="Move earlier" aria-label="Move earlier" onClick={() => earlier(k)}>↑</button>}
            <button class="btn ghost small" title="Remove" onClick={() => remove(p)}><Icon name="x" size={12} /></button></div>
        ))}
      </div>
      {(spec.multiple || !items.length) && !spec.paint && (
        <div class="drop-hint">
          <Icon name="upload" size={16} />
          <span>Drop {spec.kinds.filter((k: string) => k !== "folder").join(" / ")} files here, or</span>
          <div class="row">
            <button class="btn small" onClick={() => choose(false)}><Icon name="file" size={13} /> {spec.multiple ? "Add files" : "Choose file"}</button>
            {allowFolder && <button class="btn small" onClick={() => choose(true)}><Icon name="folder" size={13} /> Add folder</button>}
          </div>
        </div>
      )}
      {spec.paint && !items.length && <a href="#" class="small" onClick={(e) => { e.preventDefault(); choose(false); }}>or choose a picture where the part is white</a>}
      {painting && over && <MaskPainter image={over} mask={items[0]} onDone={(path) => { setPainting(false); if (path) onChange(path); }} />}
      {browser && (
        <FsBrowser multiple={spec.multiple} directory={browser.directory} kinds={spec.kinds}
          onDone={(paths) => { setBrowser(null); add(paths); }} />
      )}
    </div>
  );
}

const LANG_NAME: Record<string, string> = { en: "English", hi: "Hindi", kn: "Kannada", ta: "Tamil", te: "Telugu",
  ml: "Malayalam", mr: "Marathi", bn: "Bengali", gu: "Gujarati", or: "Odia", pa: "Punjabi", as: "Assamese" };

/** One of My voices: pick it, hear its reference, see whose voice it is and on what consent, or delete it. */
function VoiceField({ p, value, onChange }: { p: Json; value: any; onChange: (v: any) => void }) {
  const voices = useStore((s) => s.voices);
  const v = voices.find((x) => x.id === value);
  const open = () => setState((s) => ({ selectedPipeline: "clone_voice", toolTab: { ...s.toolTab, audio: "clone_voice" } }));
  const remove = async () => {
    if (!v || !confirm(`Delete the voice ‘${v.name}’? Files already made in it stay.`)) return;
    try {
      await api(`/api/voices/${v.id}`, { method: "DELETE" });
      onChange("");
      await refreshVoices();
      toast("ok", `Deleted ‘${v.name}’`);
    } catch (e: any) { toast("err", e.message); }
  };
  return (
    <div class="field voice-field">
      <label>{p.label}</label>
      {voices.length === 0 ? (
        <div class="help">No voices yet. <a href="#" onClick={(e) => { e.preventDefault(); open(); }}>Clone a voice</a> from a short recording first.</div>
      ) : (
        <select value={String(value ?? "")} onChange={(e) => onChange((e.target as HTMLSelectElement).value)}>
          <option value="">Choose a voice…</option>
          {voices.map((x) => <option key={x.id} value={x.id}>{x.name}{x.language ? ` · ${LANG_NAME[x.language] || x.language}` : ""}</option>)}
        </select>
      )}
      {v && (
        <div class="voice-card">
          <audio controls preload="none" src={fileUrl(v.reference)} />
          <div class="small muted">
            {v.speaker}{v.consent?.basis === "self" ? " (own voice)" : " (agreed to be cloned)"} · {v.reference_seconds} s
            reference{v.created ? ` · ${fmtTime(v.created)}` : ""}
          </div>
          {v.transcript && <div class="small muted ellipsis" title={v.transcript}>“{v.transcript}”</div>}
          <button class="btn small danger" title="Delete this voice" onClick={remove}><Icon name="trash" size={13} /> Delete voice</button>
        </div>
      )}
      {p.help && <div class="help">{p.help}</div>}
    </div>
  );
}

export function ParamField({ p, value, onChange }: { p: Json; value: any; onChange: (v: any) => void }) {
  if (p.type === "voice") return <VoiceField p={p} value={value} onChange={onChange} />;
  if (p.type === "bool") {
    return (
      <div class="field">
        <label class="check"><input type="checkbox" checked={!!value} onChange={(e) => onChange((e.target as HTMLInputElement).checked)} /> {p.label}</label>
        {p.help && <div class="help">{p.help}</div>}
      </div>
    );
  }
  return (
    <div class="field">
      <label>{p.label}{p.unit && <span class="muted">({p.unit})</span>}</label>
      {p.type === "choice" ? (
        <select value={String(value)} onChange={(e) => {
          const raw = (e.target as HTMLSelectElement).value;
          const match = p.choices.find((c: Json) => String(c.value) === raw);
          onChange(match ? match.value : raw);
        }}>
          {p.choices.map((c: Json) => <option key={String(c.value)} value={String(c.value)}>{c.label}</option>)}
        </select>
      ) : p.type === "text" && p.multiline ? (
        <textarea class="prompt" rows={6} value={value ?? ""} placeholder={p.placeholder || ""} spellcheck={true}
          onInput={(e) => onChange((e.target as HTMLTextAreaElement).value)} />
      ) : p.type === "text" ? (
        <input type="text" value={value ?? ""} placeholder={p.placeholder || ""} onInput={(e) => onChange((e.target as HTMLInputElement).value)} />
      ) : (
        <input type="number" value={value} min={p.min ?? undefined} max={p.max ?? undefined} step={p.step ?? (p.type === "int" ? 1 : "any")}
          onInput={(e) => {
            const v = (e.target as HTMLInputElement).value;
            onChange(v === "" ? "" : p.type === "int" ? parseInt(v, 10) : parseFloat(v));
          }} />
      )}
      {p.help && <div class="help">{p.help}</div>}
    </div>
  );
}
