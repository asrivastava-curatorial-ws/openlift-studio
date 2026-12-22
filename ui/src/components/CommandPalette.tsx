// Ctrl+K: jump to any page, tool, template, recent job or result by typing.
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { Json, pickPaths } from "../api";
import { go, openInViewer, openTool, openWorkspace, Page, refreshProfile, setState, toast, useStore } from "../store";
import { inputKind, WORKSPACES } from "./common";
import { startTemplate, TEMPLATES } from "./HomePage";
import { Icon } from "./Icon";

interface Item { group: string; icon: string; title: string; sub?: string; run: () => void; text: string }

const PAGES: [Page, string, string][] = [["home", "Home", "home"], ["library", "Library", "grid"], ["jobs", "Jobs", "list"],
  ["viewer", "Viewer", "eye"], ["engines", "Engines", "box"], ["settings", "Settings", "gear"], ["about", "About", "info"]];

export function CommandPalette() {
  const open = useStore((s) => s.palette);
  const pipelines = useStore((s) => s.pipelines);
  const jobs = useStore((s) => s.jobs);
  const assets = useStore((s) => s.assets);
  const backends = useStore((s) => s.backends);
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => { if (open) { setQ(""); setSel(0); setTimeout(() => input.current?.focus(), 0); } }, [open]);

  const items = useMemo<Item[]>(() => {
    const out: Item[] = [];
    PAGES.forEach(([id, label, icon]) => out.push({ group: "Go to", icon, title: label, run: () => go(id), text: label }));
    WORKSPACES.forEach((w) => out.push({ group: "Go to", icon: w.icon, title: w.label, sub: w.blurb, run: () => openWorkspace(w.id), text: `${w.label} workspace ${w.blurb}` }));
    pipelines.forEach((p) => out.push({ group: "Tools", icon: p.icon, title: p.task || p.title, sub: p.title, run: () => openTool(p.id),
      text: `${p.task} ${p.title} ${(p.keywords || []).join(" ")}` }));
    TEMPLATES.filter((t) => pipelines.some((p) => p.id === t.pipeline)).forEach((t) => out.push({ group: "Templates", icon: t.icon, title: t.title,
      sub: t.text, run: () => startTemplate(t, pipelines), text: `template ${t.title} ${t.text}` }));
    out.push({ group: "Actions", icon: "eye", title: "Open a file in the Viewer…", run: async () => {
      setState({ palette: false });
      const r = await pickPaths({ title: "Open in the Viewer" });
      if (r === null) go("viewer");
      else if (r.length) openInViewer({ path: r[0], kind: inputKind(r[0]) === "image" ? "image" : "file" });
    }, text: "open file viewer view" });
    out.push({ group: "Actions", icon: "refresh", title: "Check hardware again", run: async () => {
      setState({ palette: false });
      try { await refreshProfile(true); toast("ok", "Hardware checked again"); } catch (e: any) { toast("err", e.message); }
    }, text: "hardware gpu detect check" });
    backends.filter((b) => !["installed", "ready"].includes(b.status.state) && !b.external).forEach((b) => out.push({
      group: "Engines", icon: "download", title: `Install ${b.title}`, sub: b.compat?.label, run: () => go("engines"), text: `install engine ${b.title} ${b.summary}` }));
    Object.values(jobs).filter((j: Json) => j.kind === "pipeline").sort((a: Json, b: Json) => b.created - a.created).slice(0, 12).forEach((j: Json) =>
      out.push({ group: "Recent jobs", icon: "list", title: j.title, sub: j.status, run: () => { setState({ selectedJob: j.id }); go("jobs"); }, text: `job ${j.title}` }));
    assets.filter((a) => a.exists).slice(0, 12).forEach((a) => out.push({ group: "Recent results", icon: "eye", title: a.label, sub: a.source?.job_title || a.name,
      run: () => openInViewer({ path: a.path, kind: a.kind, label: a.label, up: a.up }), text: `result ${a.label} ${a.name} ${a.source?.job_title || ""}` }));
    return out;
  }, [pipelines, jobs, assets, backends]);

  if (!open) return null;
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const shown = items.filter((it) => words.every((w) => it.text.toLowerCase().includes(w) || it.title.toLowerCase().includes(w))).slice(0, 60);
  const choose = (it?: Item) => { if (!it) return; setState({ palette: false }); it.run(); };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setSel((n) => Math.min(shown.length - 1, n + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setSel((n) => Math.max(0, n - 1)); }
    else if (e.key === "Enter") { e.preventDefault(); choose(shown[sel]); }
    else if (e.key === "Escape") { e.preventDefault(); setState({ palette: false }); }
  };
  let last = "";
  return (
    <div class="palette-bg" onMouseDown={(e) => { if (e.target === e.currentTarget) setState({ palette: false }); }}>
      <div class="palette card" role="dialog" aria-label="Search">
        <div class="palette-input"><Icon name="search" size={16} />
          <input ref={input} type="text" value={q} placeholder="Type a tool, page, template, job or file…" onKeyDown={onKey}
            onInput={(e) => { setQ((e.target as HTMLInputElement).value); setSel(0); }} />
          <span class="kbd">Esc</span></div>
        <div class="palette-list">
          {shown.length === 0 && <div class="muted small" style={{ padding: 14 }}>Nothing matches.</div>}
          {shown.map((it, i) => {
            const head = it.group !== last ? <div class="palette-group">{it.group}</div> : null;
            last = it.group;
            return (
              <div key={`${it.group}-${it.title}-${i}`}>
                {head}
                <div class={`palette-item ${i === sel ? "sel" : ""}`} onMouseEnter={() => setSel(i)} onClick={() => choose(it)}>
                  <Icon name={it.icon} size={15} />
                  <div class="col" style={{ gap: 0, minWidth: 0 }}>
                    <span class="ellipsis">{it.title}</span>
                    {it.sub && <span class="muted small ellipsis">{it.sub}</span>}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
