// OpenLift exhibit viewer: an offline touch-screen / web / WebXR exhibit for one model or Gaussian splat.
// The packager embeds exhibit.json (and, for the one-file version, every asset as base64) into this page.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import dracoWrapper from "three/examples/jsm/libs/draco/draco_wasm_wrapper.js?raw";
import dracoWasm from "three/examples/jsm/libs/draco/draco_decoder.wasm?url";
import latin400 from "@fontsource/noto-sans/files/noto-sans-latin-400-normal.woff2?url";
import latin600 from "@fontsource/noto-sans/files/noto-sans-latin-600-normal.woff2?url";
import deva400 from "@fontsource/noto-sans-devanagari/files/noto-sans-devanagari-devanagari-400-normal.woff2?url";
import deva600 from "@fontsource/noto-sans-devanagari/files/noto-sans-devanagari-devanagari-600-normal.woff2?url";
import kan400 from "@fontsource/noto-sans-kannada/files/noto-sans-kannada-kannada-400-normal.woff2?url";
import kan600 from "@fontsource/noto-sans-kannada/files/noto-sans-kannada-kannada-600-normal.woff2?url";
import "./style.css";

type Texts = Record<string, string>;
type View = { position: number[]; target: number[] };
type Hotspot = { id: string; position: number[]; normal: number[] | null; view: View | null; title: Texts; text: Texts; audio: Texts };
interface Exhibit {
  format: string; title: Texts; description: Texts; credit?: string; languages: string[]; language_names?: Texts;
  default_language: string; model: { type: "mesh" | "splat"; file: string; up?: string; scale_mm_per_unit?: number | null; home_view?: View | null;
    /** A scene to stand in: seen from its origin, which is this far above its floor (metres). */
    inside?: boolean; eye_height?: number };
  hotspots: Hotspot[]; narration: Texts; kiosk: { idle_seconds: number; auto_rotate: boolean; attract: boolean; background: string };
  xr: { mode: "ar" | "vr" | "off" };
}

const UI: Record<string, Texts> = {
  touch: { en: "Touch to explore", hi: "देखने के लिए छुएँ", kn: "ಅನ್ವೇಷಿಸಲು ಸ್ಪರ್ಶಿಸಿ" },
  listen: { en: "▶  Listen", hi: "▶  सुनें", kn: "▶  ಆಲಿಸಿ" },
  stop: { en: "■  Stop", hi: "■  रोकें", kn: "■  ನಿಲ್ಲಿಸಿ" },
  ar: { en: "View in your room", hi: "अपने कमरे में देखें", kn: "ನಿಮ್ಮ ಕೋಣೆಯಲ್ಲಿ ನೋಡಿ" },
  vr: { en: "View in VR", hi: "VR में देखें", kn: "VR ನಲ್ಲಿ ನೋಡಿ" },
  exit: { en: "Exit", hi: "बाहर निकलें", kn: "ನಿರ್ಗಮಿಸಿ" },
  loading: { en: "Loading…", hi: "लोड हो रहा है…", kn: "ಲೋಡ್ ಆಗುತ್ತಿದೆ…" },
};
const NAMES: Texts = { en: "English", hi: "हिन्दी", kn: "ಕನ್ನಡ" };
const UP_ROTATION: Record<string, number> = { "+Y": 0, "-Y": Math.PI, "+Z": -Math.PI / 2, "-Z": Math.PI / 2 };
const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const status: Record<string, unknown> = { state: "loading" };
(window as any).__exhibit = status;

// ------------------------------------------------------------------ fonts (embedded: works offline everywhere)
for (const [family, url, weight] of [["Noto Sans", latin400, "400"], ["Noto Sans", latin600, "600"],
  ["Noto Sans Devanagari", deva400, "400"], ["Noto Sans Devanagari", deva600, "600"],
  ["Noto Sans Kannada", kan400, "400"], ["Noto Sans Kannada", kan600, "600"]]) {
  try { const f = new FontFace(family, `url(${url}) format("woff2")`, { weight }); document.fonts.add(f); f.load().catch(() => {}); } catch { /* old browser */ }
}

// ------------------------------------------------------------------ assets: embedded (one-file) or next to the page
function inline(path: string): string | null {
  const el = document.getElementById("asset:" + path);
  return el ? (el.textContent || "").trim() : null;
}
async function bytes(path: string, onProgress?: (f: number) => void): Promise<ArrayBuffer> {
  const b64 = inline(path);
  if (b64 !== null) return (await fetch("data:application/octet-stream;base64," + b64)).arrayBuffer();
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status} ${r.statusText}`);
  const total = Number(r.headers.get("content-length") || 0);
  if (!r.body || !total || !onProgress) return r.arrayBuffer();
  const reader = r.body.getReader();
  const out = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, got);
    got += value.length;
    onProgress(got / total);
  }
  return out.buffer;
}
const MIME: Record<string, string> = { mp3: "audio/mpeg", wav: "audio/wav", ogg: "audio/ogg", m4a: "audio/mp4", opus: "audio/ogg", flac: "audio/flac" };
const audioUrls = new Map<string, string>();
async function audioUrl(path: string): Promise<string> {
  if (audioUrls.has(path)) return audioUrls.get(path)!;
  let url = path;
  if (inline(path) !== null) {
    const ext = path.split(".").pop()!.toLowerCase();
    url = URL.createObjectURL(new Blob([await bytes(path)], { type: MIME[ext] || "audio/mpeg" }));
  }
  audioUrls.set(path, url);
  return url;
}

async function loadExhibit(): Promise<Exhibit> {
  const text = document.getElementById("openlift-exhibit")?.textContent || "{}";
  let ex = JSON.parse(text);
  if (!ex.format) ex = await (await fetch("exhibit.json")).json();
  if (!String(ex.format || "").startsWith("openlift-exhibit/")) throw new Error("This is not an OpenLift exhibit (exhibit.json missing).");
  return ex as Exhibit;
}

// ------------------------------------------------------------------ the app
async function main() {
  const ex = await loadExhibit();
  const q = new URLSearchParams(location.search);
  const idleSeconds = Number(q.get("idle")) || ex.kiosk.idle_seconds || 90;
  let lang = q.get("lang") && ex.languages.includes(q.get("lang")!) ? q.get("lang")! : ex.default_language || ex.languages[0] || "en";
  const t = (o: Texts | undefined) => (o ? o[lang] || o[ex.default_language] || o.en || Object.values(o)[0] || "" : "");
  const bg = new THREE.Color(ex.kiosk.background || "#0d1117");
  document.documentElement.style.setProperty("--bg", "#" + bg.getHexString());
  if (bg.r * 0.299 + bg.g * 0.587 + bg.b * 0.114 > 0.6) document.documentElement.classList.add("light");
  $("#loading .msg").textContent = t(UI.loading);
  const bar = document.createElement("div");
  bar.className = "bar";
  bar.innerHTML = "<div></div>";
  $("#loading").appendChild(bar);
  const setLoad = (f: number) => { (bar.firstChild as HTMLElement).style.width = `${Math.round(f * 100)}%`; };

  // renderer and scene
  const host = $("#stage");
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.xr.enabled = true;
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = bg;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.9;
  const sun = new THREE.DirectionalLight(0xffffff, 0.8);
  sun.position.set(3, 5, 4);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 2000);
  const root = new THREE.Group();        // up-axis correction (and the XR placement)
  const content = new THREE.Group();     // the model, in its file's own coordinates
  root.rotation.x = UP_ROTATION[(ex.model.up || "+Y").toUpperCase()] ?? 0;
  root.add(content);
  scene.add(root);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;
  controls.rotateSpeed = 0.7;
  controls.autoRotateSpeed = 0.8;

  // model
  let box = new THREE.Box3();
  let mixer: THREE.AnimationMixer | null = null;          // an animated GLB (e.g. Video → animated 3D) plays in a loop
  const buf = await bytes(ex.model.file, (f) => setLoad(f * 0.9));
  setLoad(0.95);
  const ext = ex.model.file.split(".").pop()!.toLowerCase();
  if (ex.model.type === "splat") {
    const spark = new SparkRenderer({ renderer });
    scene.add(spark);
    const mesh = new SplatMesh({ fileBytes: buf, fileName: ex.model.file.split("/").pop() });
    await mesh.initialized;
    content.add(mesh);
    box = splatBox(mesh);
  } else {
    let obj: THREE.Object3D;
    if (ext === "glb" || ext === "gltf") {
      const manager = new THREE.LoadingManager();
      const wrapperUrl = URL.createObjectURL(new Blob([dracoWrapper], { type: "text/javascript" }));
      manager.setURLModifier((u) => (u.endsWith("draco_wasm_wrapper.js") ? wrapperUrl : u.endsWith("draco_decoder.wasm") ? dracoWasm : u));
      const draco = new DRACOLoader(manager).setDecoderPath("inline/");
      const loader = new GLTFLoader(manager).setDRACOLoader(draco).setMeshoptDecoder(MeshoptDecoder);
      const gltf = await loader.parseAsync(buf, "");
      obj = gltf.scene;
      draco.dispose();
      if (gltf.animations?.length) {
        mixer = new THREE.AnimationMixer(obj);
        for (const clip of gltf.animations) mixer.clipAction(clip).play();
      }
    } else if (ext === "obj") {
      obj = new OBJLoader().parse(new TextDecoder().decode(buf));
    } else {
      const g = ext === "stl" ? new STLLoader().parse(buf) : new PLYLoader().parse(buf);
      if (!g.attributes.normal) g.computeVertexNormals();
      const color = !!g.attributes.color;
      obj = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: color ? 0xffffff : 0xc8ccd2, vertexColors: color, roughness: 0.8 }));
    }
    content.add(obj);
    content.updateMatrixWorld(true);
    box = new THREE.Box3().setFromObject(content);   // content has no transform of its own: these are file units
  }
  const size = box.getSize(new THREE.Vector3());
  const radius = Math.max(1e-3, size.length() / 2);

  // views
  const v3 = (a: number[]) => new THREE.Vector3(a[0], a[1], a[2]);
  const toWorld = (a: number[]) => { root.updateMatrixWorld(true); return v3(a).applyMatrix4(content.matrixWorld); };
  const inside = !!ex.model.inside;
  const autoView = (): { position: THREE.Vector3; target: THREE.Vector3 } => {
    root.updateMatrixWorld(true);
    if (inside) return { position: toWorld([0, 0, 0]), target: toWorld([0, 0, -0.02]) };
    const wb = box.clone().applyMatrix4(content.matrixWorld);
    const c = wb.getCenter(new THREE.Vector3());
    const d = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.05;
    return { position: c.clone().addScaledVector(new THREE.Vector3(0.45, 0.32, 1).normalize(), d), target: c };
  };
  const home = () => (ex.model.home_view ? { position: toWorld(ex.model.home_view.position), target: toWorld(ex.model.home_view.target) } : autoView());
  const setCam = (v: { position: THREE.Vector3; target: THREE.Vector3 }) => {
    camera.position.copy(v.position);
    controls.target.copy(v.target);
    const d = v.position.distanceTo(v.target);
    camera.near = inside ? 0.02 : Math.max(1e-4, d / 1000);
    camera.far = inside ? Math.max(5000, radius * 50) : Math.max(d * 200, radius * 50);
    camera.updateProjectionMatrix();
    controls.update();
  };
  let fly: { from: [THREE.Vector3, THREE.Vector3]; to: [THREE.Vector3, THREE.Vector3]; t0: number; ms: number } | null = null;
  const flyTo = (v: { position: THREE.Vector3; target: THREE.Vector3 }, ms = 900) => {
    fly = { from: [camera.position.clone(), controls.target.clone()], to: [v.position.clone(), v.target.clone()], t0: performance.now(), ms };
  };
  if (inside) {
    // dragging turns the head, the wheel or two fingers zoom, moving along is not possible
    camera.fov = 70;
    controls.rotateSpeed = -0.35;
    controls.enableDamping = controls.enablePan = controls.enableZoom = false;
    controls.autoRotateSpeed = 0.35;
    const lens = (k: number) => { camera.fov = THREE.MathUtils.clamp(camera.fov * k, 20, 95); camera.updateProjectionMatrix(); };
    host.addEventListener("wheel", (e) => { e.preventDefault(); lens(Math.exp(e.deltaY * 0.001)); }, { passive: false });
    let apart = 0;
    host.addEventListener("touchmove", (e) => {
      if (e.touches.length !== 2) { apart = 0; return; }
      const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
      if (apart) lens(apart / d);
      apart = d;
    }, { passive: true });
    setCam(home());
  } else {
    setCam(home());
    controls.minDistance = radius * 0.08;
    controls.maxDistance = radius * 8;
  }

  // header, languages, about
  const langs = $("#langs");
  const renderTexts = () => {
    document.documentElement.lang = lang;
    $("#title").textContent = t(ex.title);
    $("#credit").textContent = ex.credit || "";
    document.title = t(ex.title) || "Exhibit";
    langs.querySelectorAll("button").forEach((b) => b.classList.toggle("on", (b as HTMLElement).dataset.lang === lang));
    $("#attract .hint").textContent = ex.languages.map((l) => UI.touch[l] || UI.touch.en).join("  ·  ");
    const about = $("#about");
    about.querySelector("h2")!.textContent = t(ex.title);
    (about.querySelector(".text") as HTMLElement).textContent = t(ex.description);
    if (openSpot) showCard(openSpot);
    updateListen();
    xrButton();
  };
  if (ex.languages.length > 1) {
    for (const l of ex.languages) {
      const b = document.createElement("button");
      b.textContent = (ex.language_names || NAMES)[l] || l;
      b.dataset.lang = l;
      b.onclick = () => { lang = l; stopAudio(); renderTexts(); };
      langs.appendChild(b);
    }
  }
  $("#btn-info").hidden = !Object.keys(ex.description || {}).length && !Object.keys(ex.narration || {}).length;
  $("#btn-info").onclick = () => { closeCard(); $("#about").hidden = !$("#about").hidden; updateListen(); };
  $("#about .close").onclick = () => { $("#about").hidden = true; stopAudio(); };
  $("#btn-home").onclick = () => { closeCard(); flyTo(home()); };

  // narration
  let audio: HTMLAudioElement | null = null;
  let playingKey = "";
  const stopAudio = () => { if (audio) { audio.pause(); audio = null; } playingKey = ""; updateListen(); };
  const play = async (key: string, path: string) => {
    stopAudio();
    audio = new Audio(await audioUrl(path));
    playingKey = key;
    audio.onended = () => { playingKey = ""; audio = null; updateListen(); };
    audio.play().catch(() => { playingKey = ""; updateListen(); });
    updateListen();
  };
  const listenButton = (el: HTMLElement, key: string, path: string | undefined) => {
    const b = el.querySelector(".listen") as HTMLButtonElement;
    b.hidden = !path;
    b.textContent = playingKey === key ? t(UI.stop) : t(UI.listen);
    b.classList.toggle("playing", playingKey === key);
    b.onclick = () => (playingKey === key ? stopAudio() : path && play(key, path));
  };
  function updateListen() {
    listenButton($("#about"), `intro:${lang}`, ex.narration?.[lang]);
    if (openSpot) listenButton($("#card"), `${openSpot.id}:${lang}`, openSpot.audio?.[lang]);
  }

  // hotspots
  let openSpot: Hotspot | null = null;
  const pinEls = new Map<string, HTMLElement>();
  ex.hotspots.forEach((h, i) => {
    const el = document.createElement("button");
    el.className = "pin";
    el.textContent = String(i + 1);
    el.setAttribute("aria-label", t(h.title) || `Hotspot ${i + 1}`);
    el.onclick = (e) => { e.stopPropagation(); active(); openSpot?.id === h.id ? closeCard() : showCard(h, true); };
    $("#pins").appendChild(el);
    pinEls.set(h.id, el);
  });
  function showCard(h: Hotspot, flyThere = false) {
    openSpot = h;
    $("#about").hidden = true;
    const card = $("#card");
    card.hidden = false;
    card.querySelector("h2")!.textContent = t(h.title);
    (card.querySelector(".text") as HTMLElement).textContent = t(h.text);
    pinEls.forEach((el, id) => el.classList.toggle("on", id === h.id));
    if (flyThere && h.view) flyTo({ position: toWorld(h.view.position), target: toWorld(h.view.target) });
    updateListen();
  }
  function closeCard() {
    openSpot = null;
    $("#card").hidden = true;
    pinEls.forEach((el) => el.classList.remove("on"));
    stopAudio();
  }
  $("#card .close").onclick = closeCard;

  // idle: back to the start, attract loop
  let last = performance.now();
  let idle = false;
  const attract = $("#attract");
  const active = () => {
    last = performance.now();
    if (idle) { idle = false; attract.hidden = true; controls.autoRotate = false; }
  };
  for (const ev of ["pointerdown", "wheel", "keydown", "touchstart"]) window.addEventListener(ev, active, { passive: true });
  const goIdle = () => {
    idle = true;
    closeCard();
    $("#about").hidden = true;
    stopAudio();
    if (lang !== ex.default_language && ex.languages.includes(ex.default_language)) { lang = ex.default_language; renderTexts(); }
    flyTo(home(), 1400);
    controls.autoRotate = !!ex.kiosk.auto_rotate;
    attract.hidden = !ex.kiosk.attract;
  };
  setInterval(() => { if (!idle && !renderer.xr.isPresenting && performance.now() - last > idleSeconds * 1000) goIdle(); }, 1000);

  // WebXR: place the object at real size (AR passthrough) or in VR
  const xrMode = (inside && ex.xr?.mode !== "off") || ex.xr?.mode === "vr" ? "immersive-vr" : ex.xr?.mode === "ar" ? "immersive-ar" : null;
  let xrSupported = false;
  if (xrMode && (navigator as any).xr) {
    try { xrSupported = await (navigator as any).xr.isSessionSupported(xrMode); } catch { xrSupported = false; }
  }
  function xrButton() {
    const b = $("#btn-xr") as HTMLButtonElement;
    b.hidden = !xrSupported;
    b.textContent = renderer.xr.isPresenting ? t(UI.exit) : t(xrMode === "immersive-vr" ? UI.vr : UI.ar);
  }
  const metresPerUnit = inside ? 1 : ex.model.scale_mm_per_unit ? ex.model.scale_mm_per_unit / 1000 : 0.6 / Math.max(size.x, size.y, size.z, 1e-6);
  $("#btn-xr").onclick = async () => {
    if (renderer.xr.isPresenting) { await renderer.xr.getSession()?.end(); return; }
    const session = await (navigator as any).xr.requestSession(xrMode, { requiredFeatures: ["local-floor"], optionalFeatures: ["hit-test"] });
    const saved = { bg: scene.background, scale: root.scale.clone(), pos: root.position.clone() };
    renderer.xr.setReferenceSpaceType("local-floor");
    await renderer.xr.setSession(session);
    controls.enabled = false;
    if (xrMode === "immersive-ar") scene.background = null;
    root.scale.setScalar(metresPerUnit);
    root.position.set(0, 0, 0);
    root.updateMatrixWorld(true);
    const wb = box.clone().applyMatrix4(content.matrixWorld);
    const c = wb.getCenter(new THREE.Vector3());
    if (inside) root.position.set(0, ex.model.eye_height || 1.6, 0);      // standing where the picture was taken, its floor on ours
    else root.position.set(-c.x, -wb.min.y, -c.z - 1.2);       // on the floor, 1.2 m in front
    // tap a surface (hit test) to put it there
    let hitSource: any = null;
    const viewer = await session.requestReferenceSpace("viewer");
    if (session.requestHitTestSource && !inside) hitSource = await session.requestHitTestSource({ space: viewer }).catch(() => null);
    session.addEventListener("select", (e: any) => {
      if (!hitSource) return;
      const res = e.frame.getHitTestResults(hitSource);
      const pose = res[0]?.getPose(renderer.xr.getReferenceSpace());
      if (!pose) return;
      const p = pose.transform.position;
      root.updateMatrixWorld(true);
      const nb = box.clone().applyMatrix4(content.matrixWorld);
      const nc = nb.getCenter(new THREE.Vector3());
      root.position.x += p.x - nc.x;
      root.position.z += p.z - nc.z;
      root.position.y += p.y - nb.min.y;
    });
    session.addEventListener("end", () => {
      scene.background = saved.bg;
      root.scale.copy(saved.scale);
      root.position.copy(saved.pos);
      controls.enabled = true;
      setCam(home());
      xrButton();
    });
    xrButton();
  };

  // render loop
  const resize = () => {
    const w = host.clientWidth || window.innerWidth, h = host.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  window.addEventListener("resize", resize);
  resize();
  const tmp = new THREE.Vector3();
  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta();
    if (mixer) mixer.update(Math.min(dt, 0.1));
    if (fly) {
      const k = Math.min(1, (performance.now() - fly.t0) / fly.ms);
      const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      camera.position.lerpVectors(fly.from[0], fly.to[0], e);
      controls.target.lerpVectors(fly.from[1], fly.to[1], e);
      if (k >= 1) fly = null;
    }
    if (!renderer.xr.isPresenting) controls.update();
    renderer.render(scene, camera);
    if (renderer.xr.isPresenting) { pinEls.forEach((el) => { el.style.display = "none"; }); return; }
    const W = renderer.domElement.clientWidth, H = renderer.domElement.clientHeight;
    for (const h of ex.hotspots) {
      const el = pinEls.get(h.id)!;
      const w = toWorld(h.position);
      tmp.copy(w).project(camera);
      el.style.display = tmp.z > 1 ? "none" : "";
      el.style.transform = `translate(${(tmp.x + 1) / 2 * W}px, ${(1 - tmp.y) / 2 * H}px)`;
      if (h.normal) {
        const n = v3(h.normal).transformDirection(content.matrixWorld);
        el.classList.toggle("away", n.dot(camera.position.clone().sub(w)) < 0);
      }
    }
  });

  renderTexts();
  $("#loading").classList.add("done");
  Object.assign(status, { state: "ready", kind: ex.model.type, hotspots: ex.hotspots.length, languages: ex.languages,
    lang: () => lang, idle: () => idle, xr: xrSupported, openSpot: () => openSpot?.id || null,
    clips: mixer ? (mixer as any)._actions.length : 0, playing: () => (mixer ? mixer.time : 0),
    camera: () => camera.position.toArray().map((x) => Math.round(x * 1000) / 1000) });
}

function splatBox(mesh: SplatMesh): THREE.Box3 {
  const count = (mesh as any).splats?.getNumSplats?.() ?? (mesh as any).packedSplats?.numSplats ?? 0;
  const step = Math.max(1, Math.floor(count / 150000));
  const xs: number[] = [], ys: number[] = [], zs: number[] = [];
  mesh.forEachSplat((i, c) => { if (i % step === 0) { xs.push(c.x); ys.push(c.y); zs.push(c.z); } });
  if (!xs.length) return new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
  const q = (a: number[], f: number) => { a.sort((x, y) => x - y); return a[Math.floor(f * (a.length - 1))]; };
  return new THREE.Box3(new THREE.Vector3(q(xs, 0.02), q(ys, 0.02), q(zs, 0.02)), new THREE.Vector3(q(xs, 0.98), q(ys, 0.98), q(zs, 0.98)));
}

main().catch((e) => {
  console.error(e);
  status.state = "error";
  status.error = String(e?.message || e);
  const l = $("#loading");
  l.classList.add("error");
  $("#loading .msg").textContent = "This exhibit could not start: " + (e?.message || e);
});
