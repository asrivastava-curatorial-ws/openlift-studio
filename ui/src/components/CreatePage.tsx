import { useEffect, useMemo, useState } from "preact/hooks";
import { api, Json, pickPaths } from "../api";
import { go, refreshJobs, setState, toast, useStore } from "../store";
import { FsBrowser } from "./FsBrowser";
import { Icon } from "./Icon";

const GROUP_ORDER = ["Capture → 3D", "Generate from one image", "Stereo for VR", "CAD", "Games & engines"];
const EXT: Record<string, string[]> = {
  image: [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"],
  video: [".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts"],
  mesh: [".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".fbx", ".vrm"],
};

export function CreatePage() {
  const pipelines = useStore((s) => s.pipelines);
  const selected = useStore((s) => s.selectedPipeline);
  const p = pipelines.find((x) => x.id === selected);
  if (p) return <PipelineForm p={p} />;
  const groups = GROUP_ORDER.map((g) => ({ g, items: pipelines.filter((p) => p.group === g) })).filter((x) => x.items.length);
  return (
    <>
      <div class="topbar"><h1>Create</h1><span class="muted">Pick what you want to make</span></div>
      <div class="content">
        {groups.map(({ g, items }) => (
          <div key={g}>
            <div class="section-title">{g}</div>
            <div class="grid">
              {items.map((p) => <PipelineCard key={p.id} p={p} />)}
            </div>
          </div>
        ))}
      </div>
    </>
  );
}

function PipelineCard({ p }: { p: Json }) {
  const ready = !p.missing?.length;
  return (
    <div class="card pipe-card" onClick={() => setState({ selectedPipeline: p.id, prefill: null })}>
      <div class="row" style={{ flexWrap: "nowrap", alignItems: "flex-start" }}>
        <div class="icon"><Icon name={p.icon} size={18} /></div>
        <h3 style={{ marginTop: 2 }}>{p.title}</h3>
      </div>
      <p>{p.description}</p>
      <div class="foot">
        {ready ? <span class="badge ok"><Icon name="check" size={12} /> ready</span>
          : <span class="badge warn" title={p.missing.map((m: Json) => m.label).join("\n")}>needs setup</span>}
        {p.experimental && <span class="badge purple">experimental</span>}
      </div>
    </div>
  );
}

function visible(param: Json, values: Json) {
  if (!param.visible_if) return true;
  return Object.entries(param.visible_if).every(([k, allowed]) => (allowed as any[]).includes(values[k]));
}

export function PipelineForm({ p }: { p: Json }) {
  const prefill = useStore((s) => s.prefill);
  const defaults = useMemo(() => Object.fromEntries(p.params.map((x: Json) => [x.id, x.default])), [p.id]);
  const [values, setValues] = useState<Json>(defaults);
  const [inputs, setInputs] = useState<Json>(() => (prefill && prefill.pipeline === p.id ? prefill.inputs : {}));
  const [check, setCheck] = useState<Json | null>(null);
  const [busy, setBusy] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  useEffect(() => {
    const t = setTimeout(async () => {
      try {
        setCheck(await api(`/api/pipelines/${p.id}/check`, { method: "POST", body: { inputs, params: values } }));
      } catch (e: any) {
        setCheck({ missing: [], problems: [e.message] });
      }
    }, 250);
    return () => clearTimeout(t);
  }, [inputs, values, p.id]);

  const set = (id: string, v: any) => setValues((s) => ({ ...s, [id]: v }));
  const basic = p.params.filter((x: Json) => !x.advanced && visible(x, values));
  const advanced = p.params.filter((x: Json) => x.advanced && visible(x, values));
  const inputsComplete = p.inputs.every((i: Json) => !i.required || (Array.isArray(inputs[i.id]) ? inputs[i.id].length : inputs[i.id]));
  const canRun = inputsComplete && check && !check.missing.length && !check.problems.length && !busy;

  const submit = async () => {
    setBusy(true);
    try {
      const job = await api("/api/jobs", { method: "POST", body: { pipeline: p.id, inputs, params: values } });
      await refreshJobs();
      setState({ selectedJob: job.id, selectedPipeline: null, prefill: null });
      go("jobs");
      toast("ok", `Started: ${job.title}`);
    } catch (e: any) {
      toast("err", e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div class="topbar">
        <button class="btn ghost small" onClick={() => setState({ selectedPipeline: null, prefill: null })}>← All tools</button>
        <h1>{p.title}</h1>
        {p.experimental && <span class="badge purple">experimental</span>}
      </div>
      <div class="content">
        <div class="form">
          <div class="card pad">
            <p class="muted" style={{ marginTop: 0 }}>{p.description}</p>
            {p.inputs.map((i: Json) => (
              <InputField key={i.id} spec={i} value={inputs[i.id]} onChange={(v) => setInputs((s) => ({ ...s, [i.id]: v }))} />
            ))}
            {basic.map((x: Json) => <ParamField key={x.id} p={x} value={values[x.id]} onChange={(v) => set(x.id, v)} />)}
            {advanced.length > 0 && (
              <details open={showAdvanced} onToggle={(e) => setShowAdvanced((e.target as HTMLDetailsElement).open)}>
                <summary>Advanced settings ({advanced.length})</summary>
                {advanced.map((x: Json) => <ParamField key={x.id} p={x} value={values[x.id]} onChange={(v) => set(x.id, v)} />)}
              </details>
            )}
          </div>
          <div class="col">
            <div class="card pad col">
              <h3>Run</h3>
              {check?.problems?.map((m: string) => <div key={m} class="callout warn">{m}</div>)}
              {check && check.missing?.length > 0 && (
                <div class="callout warn col">
                  <b>Needs setup first:</b>
                  {check.missing.map((m: Json) => <div key={m.label}>• {m.label}</div>)}
                  <button class="btn small blue" onClick={() => go("models")}>Open Models</button>
                </div>
              )}
              {check && !check.missing?.length && !check.problems?.length && inputsComplete && (
                <div class="callout ok">Ready to run.</div>
              )}
              <button class="btn primary" disabled={!canRun} onClick={submit}>
                {busy ? <span class="spin" /> : <Icon name="play" />} Start job
              </button>
            </div>
            <div class="card pad col small">
              <div><span class="muted">Output:</span> {p.outputs}</div>
              {p.notes?.map((n: string) => <div key={n} class="muted">• {n}</div>)}
            </div>
          </div>
        </div>
      </div>
    </>
  );
}

function InputField({ spec, value, onChange }: { spec: Json; value: any; onChange: (v: any) => void }) {
  const [browser, setBrowser] = useState<null | { directory: boolean }>(null);
  const items: string[] = Array.isArray(value) ? value : value ? [value] : [];
  const exts = spec.kinds.flatMap((k: string) => EXT[k] || []);
  const allowFolder = spec.kinds.includes("folder");
  const add = (paths: string[] | null) => {
    if (!paths || !paths.length) return;
    onChange(spec.multiple ? Array.from(new Set([...items, ...paths])) : paths[0]);
  };
  const choose = async (directory: boolean) => {
    const native = await pickPaths({ directory, multiple: spec.multiple, extensions: directory ? undefined : exts, title: spec.label });
    if (native === null) setBrowser({ directory });
    else add(native);
  };
  const remove = (p: string) => onChange(spec.multiple ? items.filter((x) => x !== p) : null);
  return (
    <div class="field">
      <label>{spec.label}{spec.required && <span class="muted">*</span>}</label>
      {spec.help && <div class="help">{spec.help}</div>}
      <div class="files">
        {items.map((p) => (
          <div key={p} class="file-chip"><Icon name="file" size={13} /><span title={p}>{"\u200E" + p + "\u200E"}</span>
            <button class="btn ghost small" onClick={() => remove(p)}><Icon name="x" size={12} /></button></div>
        ))}
      </div>
      <div class="row">
        {(spec.multiple || !items.length) && (
          <>
            <button class="btn small" onClick={() => choose(false)}><Icon name="file" size={13} /> {spec.multiple ? "Add files" : "Choose file"}</button>
            {allowFolder && <button class="btn small" onClick={() => choose(true)}><Icon name="folder" size={13} /> Add folder</button>}
          </>
        )}
        <span class="muted small">{spec.kinds.filter((k: string) => k !== "folder").join(" / ")}</span>
      </div>
      {browser && (
        <FsBrowser multiple={spec.multiple} directory={browser.directory} kinds={spec.kinds}
          onDone={(paths) => { setBrowser(null); add(paths); }} />
      )}
    </div>
  );
}

function ParamField({ p, value, onChange }: { p: Json; value: any; onChange: (v: any) => void }) {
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
      ) : p.type === "text" ? (
        <input type="text" value={value ?? ""} onInput={(e) => onChange((e.target as HTMLInputElement).value)} />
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
