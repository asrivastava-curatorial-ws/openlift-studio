// A workspace: its tools as tabs; inputs on the left, the result (or the tool's overview) in the
// centre, settings and Start on the right, and this tool's history along the bottom.
import { useEffect, useMemo, useState } from "preact/hooks";
import { api, fmtDuration, Json } from "../api";
import { go, refreshJobs, setState, toast, useStore } from "../store";
import { CompatBadge, Empty, inputKind, LicenceBadge, testedLine, testedWith, WORKSPACES } from "./common";
import { ImproveRow } from "./Improve";
import { InputField, ParamField, visible } from "./fields";
import { Icon } from "./Icon";
import { JobDetail, Progress, StatusBadge } from "./JobsPage";

const short = (t: string) => t.replace(/\s*\([^)]*\)\s*$/, "");

export function WorkspacePage() {
  const wsId = useStore((s) => s.workspace);
  const pipelines = useStore((s) => s.pipelines);
  const toolTab = useStore((s) => s.toolTab);
  const selected = useStore((s) => s.selectedPipeline);
  const ws = WORKSPACES.find((w) => w.id === wsId) || WORKSPACES[0];
  const tools = pipelines.filter((p) => p.workspace === ws.id);
  const current = tools.find((p) => p.id === selected) || tools.find((p) => p.id === toolTab[ws.id]) || tools[0];
  const pick = (id: string) => setState((s) => ({ selectedPipeline: id, toolTab: { ...s.toolTab, [ws.id]: id }, prefill: null }));
  return (
    <>
      <div class="topbar ws-top">
        <span class="ws-icon"><Icon name={ws.icon} /></span>
        <div class="col" style={{ gap: 0, minWidth: 0 }}>
          <h1>{ws.label}</h1>
          <span class="muted small ellipsis">{ws.blurb}</span>
        </div>
      </div>
      <div class="subbar">
        <div class="seg" role="tablist">
          {tools.map((p) => (
            <div key={p.id} role="tab" class={`seg-item ${current?.id === p.id ? "active" : ""}`} title={p.description} onClick={() => pick(p.id)}>
              <Icon name={p.icon} size={14} /> {short(p.title)}
              {p.experimental && <span class="badge purple tiny">beta</span>}
            </div>
          ))}
        </div>
      </div>
      {current ? <Tool key={current.id} p={current} /> : <div class="content"><Empty icon={ws.icon} title="No tools here yet" /></div>}
    </>
  );
}

function Tool({ p }: { p: Json }) {
  const prefill = useStore((s) => s.prefill);
  const jobs = useStore((s) => s.jobs);
  const shownJob = useStore((s) => s.toolJob[p.id] ?? null);
  const defaults = useMemo(() => Object.fromEntries(p.params.map((x: Json) => [x.id, x.default])), [p.id]);
  const known = (params?: Json) => Object.fromEntries(Object.entries(params || {}).filter(([k]) => k in defaults));
  const fromPrefill = prefill && prefill.pipeline === p.id ? prefill : null;
  const [values, setValues] = useState<Json>({ ...defaults, ...known(fromPrefill?.params) });
  const [inputs, setInputs] = useState<Json>(() => fromPrefill?.inputs || {});
  const [check, setCheck] = useState<Json | null>(null);
  const [busy, setBusy] = useState(false);

  // "Send to…" from elsewhere while this tool is already open
  useEffect(() => {
    if (!fromPrefill) return;
    setInputs(fromPrefill.inputs || {});
    if (fromPrefill.params) setValues({ ...defaults, ...known(fromPrefill.params) });
    setState({ prefill: null });
  }, [prefill]);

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

  // files dropped on the window go to the first input that takes them
  useEffect(() => {
    const onDrop = (e: Event) => {
      const paths: string[] = (e as CustomEvent).detail || [];
      const placed: [Json, string][] = [];
      for (const path of paths) {
        let k = inputKind(path);
        if (k === "unknown" && !/\.[^./\\]+$/.test(path)) k = "folder";
        const spec = p.inputs.find((i: Json) => i.kinds.includes(k) || i.kinds.includes("any")
          || (k === "mesh" && /\.ply$/i.test(path) && i.kinds.includes("splat")));
        if (spec) placed.push([spec, path]);
      }
      const used = placed.length;
      if (used) {
        e.preventDefault();
        // on top of the form as it is now: two drops in a row must not lose the first
        setInputs((cur: Json) => {
          const next: Json = { ...cur };
          for (const [spec, path] of placed) {
            if (spec.multiple) next[spec.id] = Array.from(new Set([...(next[spec.id] || []), path]));
            else next[spec.id] = path;
          }
          return next;
        });
        setState((s) => ({ toolJob: { ...s.toolJob, [p.id]: null } }));
        toast("info", `Added ${used} file${used === 1 ? "" : "s"} to ${short(p.title)}`);
      }
    };
    window.addEventListener("openlift-drop", onDrop);
    return () => window.removeEventListener("openlift-drop", onDrop);
  }, [p.id, inputs]);

  const set = (id: string, v: any) => setValues((s) => ({ ...s, [id]: v }));
  const textParams = p.params.filter((x: Json) => x.type === "text" && x.multiline && visible(x, values));
  // the prompt improver sits under the prompt, not among the settings
  const improver = p.enhance ? p.params.find((x: Json) => x.id === "enhance") : null;
  const basic = p.params.filter((x: Json) => !x.advanced && !(x.type === "text" && x.multiline) && visible(x, values) && x !== improver);
  const setInput = (id: string, v: any) => setInputs((s) => {
    const next = { ...s, [id]: v };
    // what was painted belongs to the picture it was painted on
    for (const i of p.inputs) if (i.paint === id && s[id] !== v) next[i.id] = null;
    return next;
  });
  const first = (v: any): string | undefined => (Array.isArray(v) ? v[0] : v) || undefined;
  const advanced = p.params.filter((x: Json) => x.advanced && visible(x, values));
  const inputsComplete = p.inputs.every((i: Json) => !i.required || (Array.isArray(inputs[i.id]) ? inputs[i.id].length : inputs[i.id]));
  const canRun = inputsComplete && check && !check.missing.length && !check.problems.length && !busy;
  const job = shownJob ? jobs[shownJob] : undefined;
  const history = Object.values(jobs).filter((j) => j.kind === "pipeline" && j.pipeline === p.id).sort((a, b) => b.created - a.created).slice(0, 24);
  const compatBad = p.compat && p.compat.level !== "ok";

  const submit = async () => {
    if (p.compat?.level === "err" && !confirm(`${p.compat.label}: ${(p.compat.reasons || []).join(" ")}\n\nStart anyway?`)) return;
    setBusy(true);
    try {
      const j = await api("/api/jobs", { method: "POST", body: { pipeline: p.id, inputs, params: values } });
      await refreshJobs();
      setState((s) => ({ toolJob: { ...s.toolJob, [p.id]: j.id } }));
      toast("ok", `Started: ${j.title}`);
    } catch (e: any) {
      toast("err", e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div class="ws">
      <div class="ws-left panel">
        <div class="panel-title"><Icon name="upload" size={14} /> Input</div>
        <div class="panel-body">
          {p.inputs.length === 0 && textParams.length === 0 && <div class="muted small">This tool needs no input files.</div>}
          {p.inputs.map((i: Json) => (
            <InputField key={i.id} spec={i} value={inputs[i.id]} labels={i.order_labels?.[values[i.order_by]] || i.order_labels?.[""]} over={i.paint ? first(inputs[i.paint]) : undefined} onChange={(v) => setInput(i.id, v)} />
          ))}
          {textParams.map((x: Json) => (
            <div key={x.id}>
              <ParamField p={x} value={values[x.id]} onChange={(v) => set(x.id, v)} />
              {p.enhance && x.id === "prompt" && visible(improver || {}, values) && (
                <ImproveRow p={p} param={improver} values={values} inputs={inputs} setValues={setValues} known={known} />)}
            </div>
          ))}
        </div>
      </div>

      <div class="ws-center">
        {job ? <JobDetail id={job.id} /> : <ToolIntro p={p} />}
      </div>

      <div class="ws-right panel">
        <div class="panel-title"><Icon name="sliders" size={14} /> Settings</div>
        <div class="panel-body">
          {check && check.missing?.length > 0 && (
            <div class="callout warn col" style={{ marginBottom: 12 }}>
              <b>Install first:</b>
              {check.missing.map((m: Json) => <div key={m.label} class="small">• {m.label}</div>)}
              <button class="btn small blue" onClick={() => go("engines")}><Icon name="download" size={13} /> Open Engines</button>
            </div>
          )}
          {compatBad && (
            <div class={`callout ${p.compat.level === "err" ? "err" : p.compat.level === "warn" ? "warn" : ""}`} style={{ marginBottom: 12 }}>
              <b>{p.compat.label}</b>{p.compat.engine ? ` (${p.compat.engine})` : ""}
              {(p.compat.reasons || []).slice(0, 2).map((r: string) => <div key={r} class="small">{r}</div>)}
            </div>
          )}
          {basic.map((x: Json) => <ParamField key={x.id} p={x} value={values[x.id]} onChange={(v) => set(x.id, v)} />)}
          {advanced.length > 0 && (
            <details>
              <summary>Advanced ({advanced.length})</summary>
              {advanced.map((x: Json) => <ParamField key={x.id} p={x} value={values[x.id]} onChange={(v) => set(x.id, v)} />)}
            </details>
          )}
        </div>
        <div class="run-box">
          {inputsComplete && check?.problems?.map((m: string) => <div key={m} class="callout warn small">{m}</div>)}
          <button class="btn primary big" disabled={!canRun} onClick={submit}>
            {busy ? <span class="spin" /> : <Icon name="play" />} Start
          </button>
          <div class="muted small center-text">{!inputsComplete ? "Add the input on the left to start."
            : testedLine(testedWith(p), p.id)}</div>
        </div>
      </div>

      <div class="ws-history panel">
        <div class="hist-head">
          <Icon name="clock" size={14} /> <b>History</b> <span class="muted small">{history.length ? `${history.length} run${history.length === 1 ? "" : "s"}` : "no runs yet"}</span>
          {job && <button class="btn small right" onClick={() => setState((s) => ({ toolJob: { ...s.toolJob, [p.id]: null } }))}>
            <Icon name="plus" size={13} /> New run</button>}
        </div>
        <div class="hist-strip">
          {history.length === 0 && <div class="muted small" style={{ padding: "6px 2px" }}>Each run of this tool appears here; click one to see its results.</div>}
          {history.map((j) => (
            <div key={j.id} class={`hcard ${shownJob === j.id ? "active" : ""}`} onClick={() => setState((s) => ({ toolJob: { ...s.toolJob, [p.id]: j.id } }))}>
              <div class="row" style={{ flexWrap: "nowrap" }}>
                <StatusBadge s={j.status} />
                <span class="muted small right">{ago(j.created)}</span>
              </div>
              <div class="t" title={j.title}>{j.title.split(" · ").slice(1).join(" · ") || j.title}</div>
              {j.status === "running" ? <Progress value={j.progress} status={j.status} />
                : <div class="muted small">{j.ended && j.started ? fmtDuration(j.ended - j.started) : ""}</div>}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function ToolIntro({ p }: { p: Json }) {
  return (
    <div class="intro panel">
      <div class="intro-icon"><Icon name={p.icon} size={30} /></div>
      <h2>{p.task || p.title}</h2>
      <p class="muted">{p.description}</p>
      <div class="intro-grid">
        <div>
          <div class="section-title">Produces</div>
          <div>{p.outputs}</div>
        </div>
        <div>
          <div class="section-title">Engines</div>
          {(p.engines || []).map((e: Json) => (
            <div key={e.id} class="row small" style={{ marginBottom: 4 }}>
              <span>{e.title}</span><LicenceBadge cls={e.licence_class} />
            </div>
          ))}
          {p.compat && <div style={{ marginTop: 6 }}><CompatBadge c={p.compat} /></div>}
        </div>
      </div>
      {p.notes?.length > 0 && <div class="notes">{p.notes.map((n: string) => <div key={n} class="muted small">• {n}</div>)}</div>}
      {p.inputs.length > 0 && <div class="hint"><Icon name="upload" size={14} /> Tip: drop files anywhere in the window to use them here.</div>}
    </div>
  );
}

export function ago(t: number): string {
  const s = Date.now() / 1000 - t;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(t * 1000).toLocaleDateString();
}
