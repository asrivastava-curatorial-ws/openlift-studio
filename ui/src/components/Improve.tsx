// ✨ Improve: a local language model rewrites the prompt; the result lands in the form, where it can be changed or undone.
import { useEffect, useState } from "preact/hooks";
import { api, Json } from "../api";
import { getState, go, refreshJobs, setState, toast, useStore } from "../store";
import { Icon } from "./Icon";

/** What the prompt is for; two tools need another kind of text depending on a setting. */
function kindFor(p: Json, values: Json): string {
  if (p.enhance === "image" && String(values.ratio) === "360") return "place";
  if (p.enhance === "place" && values.view === "flat") return "image";
  if (p.enhance === "svg" && values.model === "omnisvg") return "svg-shapes";
  return p.enhance;
}

const FROM_FORM = ["language", "duration", "mode", "lyrics", "bpm", "key", "time_signature", "style", "seconds"];

export function ImproveRow({ p, param, values, inputs, setValues, known }: { p: Json; param: Json | null; values: Json; inputs: Json;
  setValues: (f: (s: Json) => Json) => void; known: (x?: Json) => Json }) {
  const tools = useStore((s) => s.pipelines);
  const jobs = useStore((s) => s.jobs);
  const [jobId, setJobId] = useState<string | null>(null);
  const [before, setBefore] = useState<Json | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const tool = tools.find((x) => x.id === "improve_prompt");
  const job = jobId ? jobs[jobId] : null;
  const ready = tool && !tool.missing?.length;

  useEffect(() => {
    if (!job || !["succeeded", "failed", "cancelled", "interrupted"].includes(job.status)) return;
    setJobId(null);
    const better = job.outputs?.enhanced;
    if (job.status !== "succeeded" || !better?.fields) {
      if (job.status === "failed") toast("err", job.error || "The prompt could not be improved.");
      return;
    }
    const fields = known(better.fields);
    // already improved: the tool need not do it again
    setBefore(Object.fromEntries([...Object.keys(fields), "enhance"].map((k) => [k, values[k]])));
    setNotes(better.notes || []);
    setValues((s) => ({ ...s, ...fields, ...("enhance" in s ? { enhance: false } : {}) }));
  }, [job?.status]);

  const run = async () => {
    if (!ready) {
      toast("info", "Install a local language model first (Engines → Language models).");
      go("engines");
      return;
    }
    const allowed = new Set((tool!.params || []).map((x: Json) => x.id));
    const params: Json = { enhance_kind: kindFor(p, values), prompt: values.prompt, enhance_seed: Math.floor(Math.random() * 1e9) };
    for (const k of FROM_FORM) if (k in values && allowed.has(k)) params[k] = values[k];
    if (values.llm_model) params.llm_model = values.llm_model;
    const picture = p.enhance === "video" ? inputs.image : null;
    try {
      const j = await api("/api/jobs", { method: "POST", body: { pipeline: "improve_prompt",
        inputs: picture ? { image: Array.isArray(picture) ? picture[0] : picture } : {}, params } });
      await refreshJobs();
      setBefore(null);
      setNotes([]);
      setJobId(j.id);
    } catch (e: any) { toast("err", e.message); }
  };
  // off until ticked; the choice is kept for this tool
  const always = async (on: boolean) => {
    setValues((s) => ({ ...s, enhance: on }));
    const others = ((getState().settings?.improve as string[]) || []).filter((x) => x !== p.id);
    try { await api("/api/settings", { method: "PUT", body: { improve: on ? [...others, p.id] : others } }); }
    catch (e: any) { toast("err", e.message); }
  };
  const undo = () => { const b = before!; setValues((s) => ({ ...s, ...b })); setBefore(null); setNotes([]); };
  const short = String(values.prompt || "").trim().length < 3 && !(p.enhance === "video" && inputs.image);
  return (
    <div class="improve">
      <div class="row">
        <button class="btn small" disabled={!!jobId || short} title="A local AI writes a detailed version into the box above; you can change it before you start" onClick={run}>
          {jobId ? <span class="spin" /> : <Icon name="sparkles" size={13} />} {jobId ? "Improving…" : "Improve now"}</button>
        {jobId && <button class="btn small ghost" onClick={() => { api(`/api/jobs/${jobId}/cancel`, { method: "POST" }).catch(() => {}); }}>Cancel</button>}
        {jobId && job && <span class="muted small ellipsis" style={{ cursor: "pointer" }} title="Show this job"
          onClick={() => { setState({ selectedJob: jobId }); go("jobs"); }}>{job.message}</span>}
        {before && !jobId && <button class="btn small ghost" onClick={undo}><Icon name="undo" size={13} /> My own words again</button>}
      </div>
      {param && !before && (
        <label class="check small" title={param.help}>
          <input type="checkbox" checked={!!values.enhance} onChange={(e) => always((e.target as HTMLInputElement).checked)} />
          <span>{param.label}, every time I start{param.recommended ? " (recommended)" : ""}</span></label>
      )}
      {notes.map((n) => <div key={n} class="muted small">• {n}</div>)}
    </div>
  );
}
