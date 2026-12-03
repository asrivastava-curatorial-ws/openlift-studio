import { useEffect, useState } from "preact/hooks";
import { api, Json } from "./api";

export type Page = "create" | "jobs" | "viewer" | "models" | "settings" | "about";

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
}

export interface State {
  page: Page;
  connected: boolean;
  system: Json | null;
  settings: Json | null;
  backends: Json[];
  pipelines: Json[];
  jobs: Record<string, Json>;
  selectedJob: string | null;
  selectedPipeline: string | null;
  prefill: { pipeline: string; inputs: Json } | null;
  view: ViewTarget | null;
  toasts: Toast[];
}

let state: State = {
  page: "create",
  connected: false,
  system: null,
  settings: null,
  backends: [],
  pipelines: [],
  jobs: {},
  selectedJob: null,
  selectedPipeline: null,
  prefill: null,
  view: null,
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
  setState({ page });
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
export async function loadAll() {
  await Promise.all([refreshSettings(), refreshBackends(), refreshPipelines(), refreshJobs()]);
}

let pending: number | null = null;
export function onEvent(kind: string, data: any) {
  if (kind === "job") {
    setState((s) => ({ jobs: { ...s.jobs, [data.id]: data } }));
    if ((data.kind === "install" || data.kind === "maintenance") && ["succeeded", "failed", "cancelled"].includes(data.status)) {
      scheduleRefresh();
    }
  } else if (kind === "job.deleted") {
    setState((s) => {
      const jobs = { ...s.jobs };
      delete jobs[data.id];
      return { jobs, selectedJob: s.selectedJob === data.id ? null : s.selectedJob };
    });
  } else if (kind === "backends.changed" || kind === "settings") {
    scheduleRefresh();
  } else if (kind === "storage.changed") {
    scheduleRefresh();
    refreshJobs().catch(() => {});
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

export function openInViewer(t: ViewTarget) {
  setState({ view: t, page: "viewer" });
}

export function useAsInput(pipeline: string, inputs: Json) {
  setState({ prefill: { pipeline, inputs }, selectedPipeline: pipeline, page: "create" });
}
