// Paint over a part of a picture. The result is a black and white PNG (white = the part), kept by the worker
// and used as an input of the tool.
import { useEffect, useRef, useState } from "preact/hooks";
import { api, fileUrl } from "../api";
import { toast } from "../store";
import { Icon } from "./Icon";

interface Stroke { tool: "brush" | "rubber" | "box"; size: number; pts: [number, number][] }
const PINK = "rgb(255, 64, 129)";

export function MaskPainter({ image, mask, onDone }: { image: string; mask?: string | null; onDone: (path: string | null) => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const area = useRef<HTMLDivElement>(null);
  const ring = useRef<HTMLDivElement>(null);
  const strokes = useRef<Stroke[]>([]);
  const base = useRef<HTMLCanvasElement | null>(null);     // an earlier painted part, to go on with
  const [dims, setDims] = useState<{ w: number; h: number; cw: number; ch: number } | null>(null);
  const [tool, setTool] = useState<Stroke["tool"]>("brush");
  const [size, setSize] = useState(60);
  const [count, setCount] = useState(0);
  const [busy, setBusy] = useState(false);

  const redraw = () => {
    const c = canvas.current;
    const g = c?.getContext("2d");
    if (!c || !g) return;
    g.globalCompositeOperation = "source-over";
    g.clearRect(0, 0, c.width, c.height);
    if (base.current) g.drawImage(base.current, 0, 0, c.width, c.height);
    for (const s of strokes.current) draw(g, s);
  };
  const draw = (g: CanvasRenderingContext2D, s: Stroke) => {
    g.globalCompositeOperation = s.tool === "rubber" ? "destination-out" : "source-over";
    g.fillStyle = g.strokeStyle = PINK;
    if (s.tool === "box") {
      const [a, b] = [s.pts[0], s.pts[s.pts.length - 1]];
      g.fillRect(Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
      return;
    }
    g.lineCap = g.lineJoin = "round";
    g.lineWidth = s.size;
    g.beginPath();
    g.moveTo(s.pts[0][0], s.pts[0][1]);
    if (s.pts.length === 1) g.lineTo(s.pts[0][0] + 0.01, s.pts[0][1]);
    for (const p of s.pts.slice(1)) g.lineTo(p[0], p[1]);
    g.stroke();
  };

  // the picture's size decides the canvas; the longer side of the mask is at most 2048 px, plenty for an outline
  const loaded = (img: HTMLImageElement) => {
    const w = img.naturalWidth, h = img.naturalHeight, el = area.current;
    if (!w || !el) return;
    const k = Math.min(1, 2048 / Math.max(w, h));
    const fit = Math.min((el.clientWidth - 4) / w, (el.clientHeight - 4) / h);
    setDims({ w: Math.max(1, Math.round(w * k)), h: Math.max(1, Math.round(h * k)), cw: Math.round(w * fit), ch: Math.round(h * fit) });
    setSize(Math.max(6, Math.round(Math.max(w, h) * k * 0.04)));
  };
  useEffect(() => {
    if (!dims) return;
    if (!mask) { redraw(); return; }
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => {
      const c = document.createElement("canvas");
      c.width = dims.w;
      c.height = dims.h;
      const g = c.getContext("2d")!;
      g.drawImage(im, 0, 0, c.width, c.height);
      const d = g.getImageData(0, 0, c.width, c.height);
      for (let i = 0; i < d.data.length; i += 4) {
        const on = d.data[i] > 127;
        d.data[i] = 255; d.data[i + 1] = 64; d.data[i + 2] = 129; d.data[i + 3] = on ? 255 : 0;
      }
      g.putImageData(d, 0, 0);
      base.current = c;
      setCount((n) => n + 1);
      redraw();
    };
    im.src = fileUrl(mask);
  }, [dims, mask]);

  const undo = () => { strokes.current.pop(); setCount((n) => n + 1); redraw(); };
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") onDone(null);
      else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); }
      else if (e.key === "[") setSize((s) => Math.max(4, Math.round(s / 1.25)));
      else if (e.key === "]") setSize((s) => Math.min(600, Math.round(s * 1.25)));
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const at = (e: PointerEvent): [number, number] => {
    const c = canvas.current!, r = c.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * c.width, ((e.clientY - r.top) / r.height) * c.height];
  };
  const down = (e: PointerEvent) => {
    if (e.button !== 0) return;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    strokes.current.push({ tool, size, pts: [at(e)] });
    setCount((n) => n + 1);
    redraw();
  };
  const move = (e: PointerEvent) => {
    const c = canvas.current, el = ring.current;
    if (c && el) {
      const r = c.getBoundingClientRect(), px = (size / c.width) * r.width;
      el.style.display = tool === "box" ? "none" : "block";
      el.style.width = el.style.height = `${px}px`;
      el.style.left = `${e.clientX - r.left - px / 2}px`;
      el.style.top = `${e.clientY - r.top - px / 2}px`;
    }
    if (e.buttons !== 1 || !strokes.current.length) return;
    strokes.current[strokes.current.length - 1].pts.push(at(e));
    redraw();
  };

  const save = async () => {
    const c = canvas.current!;
    const out = document.createElement("canvas");
    out.width = c.width;
    out.height = c.height;
    const g = out.getContext("2d")!;
    const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height);
    let any = 0;
    for (let i = 0; i < d.data.length; i += 4) {
      const on = d.data[i + 3] > 127 ? 255 : 0;
      any += on ? 1 : 0;
      d.data[i] = d.data[i + 1] = d.data[i + 2] = on;
      d.data[i + 3] = 255;
    }
    if (!any) { toast("warn", "Nothing is painted yet."); return; }
    g.putImageData(d, 0, 0);
    setBusy(true);
    try {
      const r = await api("/api/painted", { method: "POST", body: { data_url: out.toDataURL("image/png") } });
      onDone(r.path);
    } catch (e: any) {
      toast("err", e.message);
      setBusy(false);
    }
  };
  const TOOLS: [Stroke["tool"], string, string][] = [["brush", "Brush", "brush"], ["box", "Rectangle", "stop"], ["rubber", "Rubber", "eraser"]];
  return (
    <div class="modal-bg">
      <div class="card modal painter">
        <div class="card-head">
          <Icon name="brush" /><h2>Paint over the part</h2>
          <div class="row right">
            <div class="seg small">
              {TOOLS.map(([id, label, icon]) => (
                <div key={id} class={`seg-item ${tool === id ? "active" : ""}`} onClick={() => setTool(id)}><Icon name={icon} size={13} /> {label}</div>))}
            </div>
            <label class="check small">Size
              <input type="range" min={4} max={400} value={size} onInput={(e) => setSize(Number((e.target as HTMLInputElement).value))} /></label>
            <button class="btn small" disabled={!strokes.current.length} title="Ctrl+Z" onClick={undo}><Icon name="undo" size={13} /> Undo</button>
            <button class="btn small" disabled={!count} onClick={() => { strokes.current = []; base.current = null; setCount(0); redraw(); }}>Clear</button>
          </div>
        </div>
        <div class="painter-area" ref={area}>
          <div class="painter-stage" style={dims ? { width: dims.cw, height: dims.ch } : { visibility: "hidden" }}>
            <img src={fileUrl(image)} alt="" draggable={false} onLoad={(e) => loaded(e.target as HTMLImageElement)} />
            {dims && <canvas ref={canvas} width={dims.w} height={dims.h} onPointerDown={down} onPointerMove={move}
              onPointerLeave={() => { if (ring.current) ring.current.style.display = "none"; }} />}
            <div class="ring" ref={ring} />
          </div>
        </div>
        <div class="card-foot row">
          <button class="btn primary" disabled={busy || !count} onClick={save}>{busy ? <span class="spin" /> : <Icon name="check" size={14} />} Use it</button>
          <button class="btn" onClick={() => onDone(null)}>Cancel</button>
          <span class="muted small">A little over the edge is better than too little. [ and ] change the size.</span>
        </div>
      </div>
    </div>
  );
}
