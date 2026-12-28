import { useEffect, useState } from "preact/hooks";
import { api, Json } from "./api";

export type Page = "home" | "workspace" | "library" | "jobs" | "viewer" | "batch" | "engines" | "settings" | "about";

export interface Toast {
  id: number;
  kind: "ok" | "err" | "warn" | "info";
  text: string;
}

export interface ViewTarget {
  path: string;
  kind: string;
  label?: string;
  up?: string;
  inside?: boolean;       // a scene to stand in: start at its origin
  before?: string;        // the picture this one was made from, for before / after
}

export interface Prefill {
  pipeline: string;
  inputs: Json;
  params?: Json;
}

export interface State {
  page: Page;
  workspace: string;                       // id of the open workspace (3d, reconstruction, video, cad, character)
  connected: boolean;
  system: Json | null;
  profile: Json | null;                    // hardware profile (tier, GPUs, RAM, backends…)
  settings: Json | null;
  backends: Json[];
  pipelines: Json[];
  jobs: Record<string, Json>;
  assets: Json[];
  voices: Json[];
  assetsLoaded: boolean;
  selectedJob: string | null;
  selectedPipeline: string | null;
  toolTab: Record<string, string>;         // last tool used in each workspace
  toolJob: Record<string, string | null>;  // job shown in a tool's centre panel
  prefill: Prefill | null;
  view: ViewTarget | null;
  palette: boolean;
  dropped: string[] | null;                // files dropped outside a tool: ask what to do
  toasts: Toast[];
}

let state: State = {
  page: "home",
  workspace: "3d",
  connected: false,
  system: null,
  profile: null,
  settings: null,
  backends: [],
  pipelines: [],
  jobs: {},
  assets: [],
  voices: [],
  assetsLoaded: false,
  selectedJob: null,
  selectedPipeline: null,
  toolTab: {},
  toolJob: {},
  prefill: null,
  view: null,
  palette: false,
  dropped: null,
  toasts: [],
};

const listeners = new Set<() => void>();

export function getState(): State {
  return state;
}

export function setState(patch: Partial<State> | ((s: State) => Partial<State>)) {
  const p = typeof patch === "function" ? patch(state) : patch;
  state = { ...state, ...p };
  listeners.forEach((l) => l());
}

export function useStore<T>(select: (s: State) => T): T {
  const [, force] = useState(0);
  useEffect(() => {
    const l = () => force((n) => n + 1);
    listeners.add(l);
    return () => {
      listeners.delete(l);
    };
  }, []);
  return select(state);
}

let toastId = 0;
export function toast(kind: Toast["kind"], text: string, ms = 6000) {
  const id = ++toastId;
  setState((s) => ({ toasts: [...s.toasts, { id, kind, text }] }));
  setTimeout(() => setState((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })), ms);
}

export function go(page: Page) {
  setState({ page, palette: false });
}

export function openWorkspace(id: string) {
  setState({ page: "workspace", workspace: id, palette: false });
}

/** Open a tool in its workspace, optionally with inputs/parameters filled in. */
export function openTool(pipelineId: string, prefill?: Prefill | null) {
  const p = state.pipelines.find((x) => x.id === pipelineId);
  const ws = p?.workspace || state.workspace;
  setState((s) => ({
    page: "workspace", workspace: ws, selectedPipeline: pipelineId, palette: false, dropped: null,
    toolTab: { ...s.toolTab, [ws]: pipelineId },
    toolJob: { ...s.toolJob, [pipelineId]: null },
    prefill: prefill ?? null,
  }));
}

// ---------------------------------------------------------------- loaders
export async function refreshBackends() {
  const backends = await api<Json[]>("/api/backends");
  setState({ backends });
}
export async function refreshPipelines() {
  const pipelines = await api<Json[]>("/api/pipelines");
  setState({ pipelines });
}
export async function refreshJobs() {
  const list = await api<Json[]>("/api/jobs");
  const jobs: Record<string, Json> = {};
  list.forEach((j) => (jobs[j.id] = j));
  setState({ jobs });
}
export async function refreshSettings() {
  const [settings, system] = await Promise.all([api("/api/settings"), api("/api/system")]);
  setState({ settings, system });
}
export async function refreshProfile(refresh = false) {
  const profile = await api(`/api/system/profile${refresh ? "?refresh=true" : ""}`);
  setState({ profile });
}
export async function refreshAssets() {
  const assets = await api<Json[]>("/api/assets");
  setState({ assets, assetsLoaded: true });
}
/** My voices (Audio → Clone a voice makes them; narration and the voice changer use them). */
export async function refreshVoices() {
  const voices = await api<Json[]>("/api/voices");
  setState({ voices });
}
export async function loadAll() {
  await Promise.all([refreshSettings(), refreshBackends(), refreshPipelines(), refreshJobs(),
    refreshProfile().catch(() => {}), refreshVoices().catch(() => {})]);
}

let pending: number | null = null;
let assetTimer: number | null = null;
export function onEvent(kind: string, data: any) {
  if (kind === "job") {
    const before = state.jobs[data.id];
    setState((s) => ({ jobs: { ...s.jobs, [data.id]: data } }));
    if ((data.kind === "install" || data.kind === "maintenance") && ["succeeded", "failed", "cancelled"].includes(data.status)) {
      scheduleRefresh();
    }
    if (data.kind === "pipeline" && before?.status !== data.status && ["succeeded", "failed", "cancelled"].includes(data.status)) {
      scheduleAssets();
      if (data.pipeline === "clone_voice" && data.status === "succeeded") refreshVoices().catch(() => {});
      if (data.pipeline === "improve_prompt") return;       // its result appears in the form that asked for it
      if (data.status === "succeeded") toast("ok", `Finished: ${data.title}`);
      else if (data.status === "failed") toast("err", `Failed: ${data.title}`);
    }
  } else if (kind === "job.deleted") {
    setState((s) => {
      const jobs = { ...s.jobs };
      delete jobs[data.id];
      return { jobs, selectedJob: s.selectedJob === data.id ? null : s.selectedJob };
    });
    scheduleAssets();
  } else if (kind === "voices.changed") {
    refreshVoices().catch(() => {});
  } else if (kind === "backends.changed" || kind === "settings") {
    scheduleRefresh();
  } else if (kind === "storage.changed") {
    scheduleRefresh();
    refreshJobs().catch(() => {});
    scheduleAssets();
  }
}

function scheduleRefresh() {
  if (pending) return;
  pending = window.setTimeout(async () => {
    pending = null;
    try {
      await Promise.all([refreshBackends(), refreshPipelines(), refreshSettings()]);
    } catch {
      /* worker restarting */
    }
  }, 300);
}

function scheduleAssets() {
  if (!state.assetsLoaded || assetTimer) return;
  assetTimer = window.setTimeout(() => {
    assetTimer = null;
    refreshAssets().catch(() => {});
  }, 500);
}

/** What the Viewer needs to know about a result (a job's artifact or a Library item). */
export function viewOf(a: Json): ViewTarget {
  return { path: a.path, kind: a.kind, label: a.label, up: a.up, inside: a.inside, before: a.before };
}

export function openInViewer(t: ViewTarget) {
  setState({ view: t, page: "viewer", palette: false, dropped: null });
}

export function useAsInput(pipeline: string, inputs: Json, params?: Json) {
  openTool(pipeline, { pipeline, inputs, params });
}
