// three.js + Spark scene used by the Viewer page. Loaded lazily (it is the heaviest part of the UI).
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { BVHLoader } from "three/examples/jsm/loaders/BVHLoader.js";
import { ColladaLoader } from "three/examples/jsm/loaders/ColladaLoader.js";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import { FBXLoader } from "three/examples/jsm/loaders/FBXLoader.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { KTX2Loader } from "three/examples/jsm/loaders/KTX2Loader.js";
import { MTLLoader } from "three/examples/jsm/loaders/MTLLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { ThreeMFLoader } from "three/examples/jsm/loaders/3MFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

export type Up = "+Y" | "-Y" | "+Z" | "-Z";
export type ContentKind = "splat" | "splat4d" | "mesh" | "points" | "motion";
export type Progress = (fraction: number, text: string) => void;
/** Maps a file name referenced by the loaded file (textures, .bin, .mtl) to a URL, or null. */
export type Resolve = (relative: string) => string | null;

export interface Loaded {
  kind: ContentKind;
  info: [string, string][];
  frames?: number;
  fps?: number;
  hasBones?: boolean;
  hasCollision?: boolean;
  lods?: number;
  cameras?: number;
  /** Seconds of the animation that plays, and the names of all clips in the file. */
  duration?: number;
  clips?: string[];
}

/** Map a stored up-axis label ("+Y", "COLMAP (-Y)", …) to one of ours. */
export function normUp(up?: string | null): Up | null {
  if (!up) return null;
  const m = /([+-])\s*([YZ])/i.exec(up);
  return m ? ((m[1] + m[2].toUpperCase()) as Up) : null;
}

/** Up axis to assume when a file carries none: glTF is +Y by spec, CAD/printing STL is +Z,
 *  3DGS splats and COLMAP point clouds use the camera convention (−Y). */
export function defaultUp(path: string, kind?: string): Up {
  const ext = path.toLowerCase().split(".").pop() || "";
  if (ext === "stl" || ext === "3mf" || kind === "cad") return "+Z";
  if (kind === "splat" || kind === "splat4d" || kind === "pointcloud" || ["splat", "spz", "ksplat", "sog"].includes(ext)) return "-Y";
  return "+Y";
}

const UP_ROTATION: Record<Up, number> = { "+Y": 0, "-Y": Math.PI, "+Z": -Math.PI / 2, "-Z": Math.PI / 2 };

/** Loading manager that fetches files referenced by the loaded file (textures, .bin buffers) through
 *  the worker: the main file arrives as bytes, so relative names are resolved next to its path. */
function resourceManager(resolve?: Resolve): THREE.LoadingManager {
  const manager = new THREE.LoadingManager();
  manager.setURLModifier((url) => {
    if (!resolve || /^(data:|blob:|https?:|tauri:|ipc:)/i.test(url)) return url;
    let rel = url;
    try { rel = decodeURIComponent(url); } catch { /* keep as is */ }
    return resolve(rel.replace(/^\.\//, "")) ?? url;
  });
  return manager;
}

export async function fetchBytes(url: string, onProgress?: (got: number, total: number) => void, signal?: AbortSignal): Promise<ArrayBuffer> {
  const res = await fetch(url, { signal });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not json */ }
    throw new Error(`Could not read the file (${res.status}): ${detail}`);
  }
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !onProgress) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

/** True when a PLY header describes 3D Gaussians rather than a mesh / point cloud. */
export function isSplatPly(buf: ArrayBuffer): boolean {
  const head = new TextDecoder("latin1").decode(new Uint8Array(buf, 0, Math.min(buf.byteLength, 65536)));
  const end = head.indexOf("end_header");
  const h = end > 0 ? head.slice(0, end) : head;
  return /property\s+\w+\s+f_dc_0\b/.test(h) || /packed_position/.test(h) || (/\bscale_0\b/.test(h) && /\brot_0\b/.test(h));
}

const COLLISION_RE = /(-convcolonly|-colonly|-convcol|-col$|^UCX_|_Collider\d*$|collision)/i;
const LOD_RE = /_LOD(\d+)$/i;

function percentileBox(xs: Float32Array, ys: Float32Array, zs: Float32Array, lo = 0.02, hi = 0.98): THREE.Box3 {
  const q = (a: Float32Array, f: number) => a[Math.min(a.length - 1, Math.max(0, Math.floor(f * (a.length - 1))))];
  [xs, ys, zs].forEach((a) => a.sort());
  return new THREE.Box3(new THREE.Vector3(q(xs, lo), q(ys, lo), q(zs, lo)), new THREE.Vector3(q(xs, hi), q(ys, hi), q(zs, hi)));
}

function splatBox(mesh: SplatMesh, count: number): THREE.Box3 {
  const step = Math.max(1, Math.floor(count / 150000));
  const n = Math.ceil(count / step);
  const xs = new Float32Array(n), ys = new Float32Array(n), zs = new Float32Array(n);
  let k = 0;
  mesh.forEachSplat((i, c) => {
    if (i % step === 0 && k < n) { xs[k] = c.x; ys[k] = c.y; zs[k] = c.z; k++; }
  });
  if (k === 0) return new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
  return percentileBox(xs.subarray(0, k), ys.subarray(0, k), zs.subarray(0, k));
}

function splatCount(mesh: SplatMesh): number {
  return mesh.splats?.getNumSplats?.() ?? mesh.packedSplats?.numSplats ?? 0;
}

interface CameraPose { position: THREE.Vector3; quaternion: THREE.Quaternion; fov: number; name: string }

export class Stage {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(50, 1, 0.01, 2000);
  readonly controls: OrbitControls;
  private root = new THREE.Group();     // up-axis correction
  private content = new THREE.Group();  // loaded objects
  private grid: THREE.GridHelper | null = null;
  private spark: SparkRenderer | null = null;
  private splats: SplatMesh[] = [];
  private frames: THREE.Object3D[] = [];
  private frame = 0;
  private lastFrameAt = 0;
  private skeleton: THREE.SkeletonHelper | null = null;
  private localBox = new THREE.Box3();
  private cameras: CameraPose[] = [];
  private ro: ResizeObserver;
  private disposed = false;
  private pmrem: THREE.PMREMGenerator;
  private clock = new THREE.Clock();
  private mixer: THREE.AnimationMixer | null = null;
  private clips: THREE.AnimationClip[] = [];
  private action: THREE.AnimationAction | null = null;
  private joints: { mesh: THREE.InstancedMesh; bones: THREE.Object3D[] } | null = null;
  private inside = false;
  /** Called while an animation plays, with its time in seconds. */
  onTime?: (t: number) => void;
  kind: ContentKind = "mesh";
  playing = false;
  fps = 15;
  onFrame?: (index: number) => void;
  /** Called after every rendered frame (the Viewer moves its hotspot pins here). */
  onRender?: () => void;
  private marks = new THREE.Group();     // measurement line and points, in the file's coordinates
  private raycaster = new THREE.Raycaster();

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    // Neutral tone mapping keeps mesh highlights from clipping; Spark's splat shader ignores it,
    // so splat colours stay exactly as trained.
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    host.appendChild(this.renderer.domElement);
    this.scene.background = new THREE.Color(0x0d1117);
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = this.pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.85;
    const sun = new THREE.DirectionalLight(0xffffff, 0.9);
    sun.position.set(3, 5, 4);
    this.scene.add(sun);
    this.root.add(this.content);
    this.scene.add(this.root);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = true;
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
    this.renderer.setAnimationLoop(() => this.tick());
  }

  private resize() {
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private tick() {
    if (this.disposed) return;
    const dt = Math.min(0.1, this.clock.getDelta());
    if (this.mixer && this.action && !this.action.paused) {
      this.mixer.update(dt);
      this.onTime?.(this.action.time);
    }
    this.placeJoints();
    if (this.playing && this.frames.length > 1) {
      const now = performance.now();
      if (now - this.lastFrameAt >= 1000 / this.fps) {
        this.lastFrameAt = now;
        this.setFrame((this.frame + 1) % this.frames.length);
      }
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.onRender?.();
  }

  private ensureSpark() {
    if (!this.spark) {
      this.spark = new SparkRenderer({ renderer: this.renderer });
      this.scene.add(this.spark);
    }
  }

  // ------------------------------------------------------------------ loading
  async load(url: string, name: string, hint: { kind?: string; resolve?: Resolve }, progress: Progress, signal: AbortSignal): Promise<Loaded> {
    const ext = name.toLowerCase().split(".").pop() || "";
    const pct = (got: number, total: number) => progress(total ? got / total : 0, total
      ? `Reading ${(got / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB` : `Reading ${(got / 1048576).toFixed(1)} MB`);
    if (hint.kind === "splat4d" || (ext === "json" && /sequence\.json$/i.test(name))) return this.loadSequence(url, name, progress, signal);
    const buf = await fetchBytes(url, pct, signal);
    if (signal.aborted) throw new DOMException("aborted", "AbortError");
    progress(1, "Preparing…");
    if (["splat", "spz", "ksplat", "sog"].includes(ext) || (ext === "ply" && isSplatPly(buf))) return this.addSplat(buf, name);
    const manager = resourceManager(hint.resolve);
    if (ext === "glb" || ext === "gltf" || ext === "vrm") return this.addGltf(buf, manager);
    if (ext === "obj") return this.addObj(buf, manager, hint.resolve);
    if (ext === "fbx") {
      const obj = new FBXLoader(manager).parse(buf, "");
      return this.addObject(obj, (obj as any).animations || []);
    }
    if (ext === "dae") {
      const dae = new ColladaLoader(manager).parse(new TextDecoder().decode(buf), "");
      if (!dae?.scene) throw new Error("This Collada file has no scene");
      return this.addObject(dae.scene, (dae.scene as any).animations || []);
    }
    if (ext === "bvh") return this.addMotion(new TextDecoder().decode(buf));
    if (ext === "3mf") return this.addObject(new ThreeMFLoader(manager).parse(buf), []);
    if (ext === "stl") return this.addGeometry(new STLLoader().parse(buf), "STL");
    if (ext === "ply") return this.addGeometry(new PLYLoader().parse(buf), "PLY");
    throw new Error(`.${ext} files can't be shown in the 3D viewer`);
  }

  private async addSplat(buf: ArrayBuffer, name: string): Promise<Loaded> {
    this.ensureSpark();
    const mesh = new SplatMesh({ fileBytes: buf, fileName: name });
    await mesh.initialized;
    if (this.disposed) { mesh.dispose(); throw new DOMException("disposed", "AbortError"); }
    this.content.add(mesh);
    this.splats.push(mesh);
    this.kind = "splat";
    const n = splatCount(mesh);
    this.localBox = splatBox(mesh, n);
    return { kind: "splat", info: [["Gaussians", n.toLocaleString("en-US")], ["Size", this.sizeText()]] };
  }

  private async loadSequence(url: string, name: string, progress: Progress, signal: AbortSignal): Promise<Loaded> {
    const seq = JSON.parse(new TextDecoder().decode(await fetchBytes(url, undefined, signal)));
    const names: string[] = seq.frames || [];
    if (!names.length) throw new Error("This 4D sequence has no frames");
    const dir = decodeURIComponent(/[?&]path=([^&]+)/.exec(url)![1]).replace(/[\\/][^\\/]*$/, "");
    const sep = dir.includes("\\") && !dir.includes("/") ? "\\" : "/";
    this.ensureSpark();
    this.fps = Math.max(1, Math.min(60, Number(seq.fps) || 15));
    let total = 0;
    for (let i = 0; i < names.length; i++) {
      if (signal.aborted || this.disposed) throw new DOMException("aborted", "AbortError");
      progress(i / names.length, `Loading frame ${i + 1} of ${names.length}`);
      const frameUrl = url.replace(/([?&]path=)[^&]+/, `$1${encodeURIComponent(dir + sep + names[i])}`);
      const buf = await fetchBytes(frameUrl, undefined, signal);
      const mesh = new SplatMesh({ fileBytes: buf, fileName: names[i] });
      await mesh.initialized;
      mesh.visible = i === 0;
      this.content.add(mesh);
      this.splats.push(mesh);
      this.frames.push(mesh);
      if (i === 0) { this.localBox = splatBox(mesh, splatCount(mesh)); this.frameView(); }
      total += splatCount(mesh);
    }
    this.kind = "splat4d";
    this.frame = 0;
    this.playing = true;
    void name;
    return { kind: "splat4d", frames: names.length, fps: this.fps,
      info: [["Frames", String(names.length)], ["Gaussians / frame", Math.round(total / names.length).toLocaleString("en-US")], ["Source", seq.source || "4D"]] };
  }

  private async addGltf(buf: ArrayBuffer, manager: THREE.LoadingManager): Promise<Loaded> {
    // Compressed glTF from other tools: Draco / meshopt geometry and KTX2 (Basis) textures. The decoders
    // ship with the app (public/draco, public/basis), so this works offline.
    const loader = new GLTFLoader(manager);
    const draco = new DRACOLoader(manager).setDecoderPath("draco/");
    const ktx2 = new KTX2Loader(manager).setTranscoderPath("basis/");
    loader.setDRACOLoader(draco).setMeshoptDecoder(MeshoptDecoder);
    try { loader.setKTX2Loader(ktx2.detectSupport(this.renderer)); } catch { /* KTX2 unsupported here */ }
    let gltf;
    try {
      gltf = await loader.parseAsync(buf, "");
    } finally {
      draco.dispose();
      ktx2.dispose();
    }
    const obj = gltf.scene;
    let tris = 0, meshes = 0, collision = 0, maxLod = -1, bones = false, textured = false;
    const hullMat = new THREE.MeshBasicMaterial({ color: 0x3fb950, wireframe: true, transparent: true, opacity: 0.6, depthWrite: false });
    obj.traverse((o: any) => {
      if (o.userData.collision) return;
      if (COLLISION_RE.test(o.name)) {
        collision++;
        o.visible = false;
        o.traverse((c: any) => { c.userData.collision = true; if (c.isMesh) c.material = hullMat; });
        return;
      }
      const lod = LOD_RE.exec(o.name);
      if (lod) { o.userData.lod = Number(lod[1]); maxLod = Math.max(maxLod, o.userData.lod); o.visible = o.userData.lod === 0; }
      if (o.isSkinnedMesh) bones = true;
      if (o.isMesh) {
        meshes++;
        const g = o.geometry as THREE.BufferGeometry;
        tris += (g.index ? g.index.count : g.attributes.position.count) / 3;
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        if (mats.some((m: any) => m?.map)) textured = true;
        const noNormals = !g.attributes.normal;
        if (noNormals) g.computeVertexNormals();
        for (const m of mats) {
          if (!m) continue;
          if (noNormals) { m.flatShading = false; m.needsUpdate = true; }
          // glTF's default material (used when a file has none) is fully metallic, which renders
          // plain or vertex-coloured meshes as dark chrome; show them as a matte surface instead.
          if (m.isMeshStandardMaterial && !m.name && !m.map && m.metalness === 1 && m.roughness === 1) {
            m.metalness = 0;
            m.roughness = 0.85;
            m.side = THREE.DoubleSide;
          }
        }
      }
    });
    this.content.add(obj);
    if (bones) {
      this.skeleton = new THREE.SkeletonHelper(obj);
      this.skeleton.visible = false;
      this.scene.add(this.skeleton);
    }
    this.startClips(obj, gltf.animations || []);
    this.kind = "mesh";
    this.localBox = this.visibleBox();
    const info: [string, string][] = [["Triangles", Math.round(this.countVisibleTris()).toLocaleString("en-US")], ["Meshes", String(meshes)],
      ["Textures", textured ? "yes" : "no (vertex colours or plain)"], ["Size", this.sizeText()]];
    if (maxLod > 0) info.push(["LODs", String(maxLod + 1)]);
    if (collision) info.push(["Collision hulls", String(collision)]);
    if (bones) info.push(["Skeleton", "yes"]);
    if (gltf.animations?.length) info.push(["Animations", String(gltf.animations.length)]);
    void tris;
    return { kind: "mesh", info, hasBones: bones, hasCollision: collision > 0, lods: maxLod + 1, ...this.clipInfo() };
  }

  private async addObj(buf: ArrayBuffer, manager: THREE.LoadingManager, resolve?: Resolve): Promise<Loaded> {
    const text = new TextDecoder().decode(buf);
    const loader = new OBJLoader(manager);
    // Materials and textures from the .mtl next to the file, when there is one.
    const lib = /^\s*mtllib\s+(.+?)\s*$/m.exec(text)?.[1];
    let withMtl = false;
    if (lib && resolve) {
      const url = resolve(lib);
      try {
        const res = url ? await fetch(url) : null;
        if (res?.ok) {
          const mtl = new MTLLoader(manager).parse(await res.text(), "");
          mtl.side = THREE.DoubleSide;
          mtl.preload();
          loader.setMaterials(mtl);
          withMtl = true;
        }
      } catch { /* no usable .mtl: plain material below */ }
    }
    const obj = loader.parse(text);
    obj.traverse((o: any) => {
      if (o.isMesh && withMtl) {
        if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
        if (o.geometry.attributes.color) {
          for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
            if (m && !m.map) { m.vertexColors = true; m.needsUpdate = true; }
          }
        }
      } else if (o.isMesh) {
        const hasColor = !!o.geometry.attributes.color;
        if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
        o.material = new THREE.MeshStandardMaterial({ color: hasColor ? 0xffffff : 0xb1bac4, vertexColors: hasColor, roughness: 0.7, metalness: 0.05, side: THREE.DoubleSide });
      }
    });
    this.content.add(obj);
    this.kind = "mesh";
    this.localBox = this.visibleBox();
    return { kind: "mesh", info: [["Triangles", Math.round(this.countVisibleTris()).toLocaleString("en-US")], ["Size", this.sizeText()]] };
  }

  /** FBX, Collada and 3MF scenes (three.js loaders; no tool install needed). */
  private addObject(obj: THREE.Object3D, animations: THREE.AnimationClip[]): Loaded {
    let meshes = 0, bones = false, textured = false;
    obj.traverse((o: any) => {
      if (o.isSkinnedMesh) bones = true;
      if (!o.isMesh) return;
      meshes++;
      const g = o.geometry as THREE.BufferGeometry;
      if (!g.attributes.normal) g.computeVertexNormals();
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mats) {
        if (!m) continue;
        if (m.map) textured = true;
        m.side = THREE.DoubleSide;
      }
    });
    if (!meshes) throw new Error("No meshes were found in this file");
    this.content.add(obj);
    if (bones) {
      this.skeleton = new THREE.SkeletonHelper(obj);
      this.skeleton.visible = false;
      this.scene.add(this.skeleton);
    }
    this.startClips(obj, animations);
    this.kind = "mesh";
    this.localBox = this.visibleBox();
    const info: [string, string][] = [["Triangles", Math.round(this.countVisibleTris()).toLocaleString("en-US")], ["Meshes", String(meshes)],
      ["Textures", textured ? "yes" : "no"], ["Size", this.sizeText()]];
    if (bones) info.push(["Skeleton", "yes"]);
    if (animations.length) info.push(["Animations", String(animations.length)]);
    return { kind: "mesh", info, hasBones: bones, ...this.clipInfo() };
  }

  // ------------------------------------------------------------------ animations
  private startClips(obj: THREE.Object3D, clips: THREE.AnimationClip[]) {
    this.clips = clips.filter((c) => c.duration > 0.02);
    if (!this.clips.length) return;
    this.mixer = new THREE.AnimationMixer(obj);
    this.playClip(0);
  }

  private clipInfo(): Partial<Loaded> {
    return this.clips.length ? { duration: this.clips[0].duration, clips: this.clips.map((c, i) => c.name || `Motion ${i + 1}`) } : {};
  }

  /** Play one of the file's clips; returns its length in seconds. */
  playClip(i: number): number {
    const clip = this.clips[i];
    if (!this.mixer || !clip) return 0;
    this.mixer.stopAllAction();
    this.action = this.mixer.clipAction(clip);
    this.action.reset().play();
    return clip.duration;
  }

  setAnimationPaused(on: boolean) { if (this.action) this.action.paused = on; }

  seek(t: number) {
    if (!this.mixer || !this.action) return;
    this.action.time = t;
    this.mixer.update(0);
    this.onTime?.(t);
  }

  /** A motion file (BVH): the skeleton as bones and joints, moving. */
  private addMotion(text: string): Loaded {
    const { skeleton, clip } = new BVHLoader().parse(text);
    if (!skeleton?.bones?.length) throw new Error("This BVH file has no skeleton");
    const rootBone = skeleton.bones[0];
    const holder = new THREE.Group();
    holder.add(rootBone);
    this.content.add(holder);
    this.skeleton = new THREE.SkeletonHelper(rootBone);
    const mat = this.skeleton.material as THREE.LineBasicMaterial;
    mat.vertexColors = false;
    mat.color.set(0x58a6ff);
    this.scene.add(this.skeleton);
    this.startClips(rootBone, clip ? [clip] : []);
    // the space the whole movement takes
    const box = new THREE.Box3();
    const n = this.clips.length ? 24 : 1;
    for (let i = 0; i < n; i++) {
      if (this.clips.length) this.seek((this.clips[0].duration * i) / n);
      holder.updateMatrixWorld(true);
      for (const b of skeleton.bones) box.expandByPoint(new THREE.Vector3().setFromMatrixPosition(b.matrixWorld));
    }
    if (this.clips.length) this.seek(0);
    // the group sits inside the up-axis rotation: back to the file's own coordinates
    this.localBox = box.applyMatrix4(this.content.matrixWorld.clone().invert());
    const size = this.localBox.getSize(new THREE.Vector3());
    const bones = skeleton.bones.filter((b) => b.name !== "ENDSITE");
    const ball = new THREE.InstancedMesh(new THREE.SphereGeometry(Math.max(1e-4, size.y * 0.011), 12, 8),
      new THREE.MeshStandardMaterial({ color: 0xe6edf3, roughness: 0.5 }), bones.length);
    ball.frustumCulled = false;
    this.scene.add(ball);
    this.joints = { mesh: ball, bones };
    this.kind = "motion";
    const frames = clip?.tracks?.[0]?.times?.length || 0;
    const secs = this.clips[0]?.duration || 0;
    return { kind: "motion", hasBones: true, ...this.clipInfo(),
      info: [["Joints", String(bones.length)], ["Length", `${secs.toFixed(1)} s`], ["Frames", String(frames)], ["Size", this.sizeText()]] };
  }

  private placeJoints() {
    if (!this.joints) return;
    this.content.updateMatrixWorld();      // the bones as they are in this frame, like the lines between them
    const m = new THREE.Matrix4(), v = new THREE.Vector3();
    this.joints.bones.forEach((b, i) => {
      v.setFromMatrixPosition(b.matrixWorld);
      this.joints!.mesh.setMatrixAt(i, m.makeTranslation(v.x, v.y, v.z));
    });
    this.joints.mesh.instanceMatrix.needsUpdate = true;
  }

  private addGeometry(g: THREE.BufferGeometry, label: string): Loaded {
    const hasColor = !!g.attributes.color;
    const isMesh = !!g.index || label === "STL";
    if (isMesh) {
      if (!g.attributes.normal) g.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({ color: hasColor ? 0xffffff : 0xb1bac4, vertexColors: hasColor, roughness: 0.65, metalness: 0.05, side: THREE.DoubleSide });
      this.content.add(new THREE.Mesh(g, mat));
      this.kind = "mesh";
    } else {
      const mat = new THREE.PointsMaterial({ size: 2, sizeAttenuation: false, vertexColors: hasColor, color: hasColor ? 0xffffff : 0x58a6ff });
      this.content.add(new THREE.Points(g, mat));
      this.kind = "points";
    }
    g.computeBoundingBox();
    if (this.kind === "points") {
      const p = g.attributes.position;
      const xs = new Float32Array(p.count), ys = new Float32Array(p.count), zs = new Float32Array(p.count);
      for (let i = 0; i < p.count; i++) { xs[i] = p.getX(i); ys[i] = p.getY(i); zs[i] = p.getZ(i); }
      this.localBox = p.count > 20 ? percentileBox(xs, ys, zs) : g.boundingBox!.clone();
    } else this.localBox = g.boundingBox!.clone();
    const n = isMesh ? (g.index ? g.index.count : g.attributes.position.count) / 3 : g.attributes.position.count;
    return { kind: this.kind, info: [[isMesh ? "Triangles" : "Points", Math.round(n).toLocaleString("en-US")], ["Size", this.sizeText()]] };
  }

  /** Training-camera poses (cameras.json written next to a splat by OpenLift). */
  setCameras(json: any) {
    this.cameras = [];
    for (const c of json?.cameras || []) {
      const m = c.c2w as number[][];
      if (!m) continue;
      const rot = new THREE.Matrix4().set(
        m[0][0], -m[0][1], -m[0][2], 0,
        m[1][0], -m[1][1], -m[1][2], 0,
        m[2][0], -m[2][1], -m[2][2], 0,
        0, 0, 0, 1); // OpenCV (y down, z forward) → three.js (y up, looks down −z)
      const fy = c.K?.[1]?.[1] || c.height;
      this.cameras.push({ position: new THREE.Vector3(m[0][3], m[1][3], m[2][3]), quaternion: new THREE.Quaternion().setFromRotationMatrix(rot),
        fov: THREE.MathUtils.radToDeg(2 * Math.atan(c.height / (2 * fy))), name: c.name });
    }
    this.cameras.sort((a, b) => a.name.localeCompare(b.name));
    return this.cameras.length;
  }

  goToCamera(i: number) {
    const c = this.cameras[i];
    if (!c) return;
    this.root.updateMatrixWorld(true);
    const m = this.root.matrixWorld;
    const pos = c.position.clone().applyMatrix4(m);
    const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().extractRotation(m)).multiply(c.quaternion);
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(q);
    const centre = this.worldBox().getCenter(new THREE.Vector3());
    const dist = Math.max(0.2, centre.clone().sub(pos).dot(fwd));
    this.camera.fov = THREE.MathUtils.clamp(c.fov, 20, 100);
    this.camera.position.copy(pos);
    this.camera.quaternion.copy(q);
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(pos.clone().addScaledVector(fwd, dist));
    this.controls.update();
  }

  // ------------------------------------------------------------------ view options
  private worldBox(): THREE.Box3 {
    this.root.updateMatrixWorld(true);
    return this.localBox.clone().applyMatrix4(this.content.matrixWorld);
  }

  private visibleBox(): THREE.Box3 {
    const box = new THREE.Box3();
    this.content.updateMatrixWorld(true);
    this.content.traverseVisible((o: any) => {
      if (o.isMesh && !o.userData.collision) {
        o.geometry.computeBoundingBox();
        box.union(o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld));
      }
    });
    // back to content space
    return box.isEmpty() ? new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1))
      : box.applyMatrix4(this.content.matrixWorld.clone().invert());
  }

  private countVisibleTris(): number {
    let n = 0;
    this.content.traverseVisible((o: any) => {
      if (o.isMesh && !o.userData.collision) n += (o.geometry.index ? o.geometry.index.count : o.geometry.attributes.position.count) / 3;
    });
    return n;
  }

  private sizeText(): string {
    const s = this.localBox.getSize(new THREE.Vector3());
    const f = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(2) : v.toPrecision(2));
    return `${f(s.x)} × ${f(s.y)} × ${f(s.z)} units`;
  }

  setUp(up: Up) {
    this.root.rotation.set(UP_ROTATION[up], 0, 0);
    this.root.updateMatrixWorld(true);
    this.placeGrid();
  }

  /** Scenes made from one picture are looked at from the point it was taken from: dragging turns the head, the wheel
   *  zooms, right-dragging leans. */
  setInside(on: boolean) {
    if (on === this.inside) return;
    this.inside = on;
    this.controls.rotateSpeed = on ? -0.35 : 1;
    this.controls.panSpeed = on ? 60 : 1;
    this.controls.enableZoom = !on;
    this.controls.enableDamping = !on;
    const el = this.renderer.domElement;
    if (on) el.addEventListener("wheel", this.zoomLens, { passive: false });
    else el.removeEventListener("wheel", this.zoomLens);
    this.frameView();
  }

  private zoomLens = (e: WheelEvent) => {
    e.preventDefault();
    this.camera.fov = THREE.MathUtils.clamp(this.camera.fov * Math.exp(e.deltaY * 0.001), 20, 100);
    this.camera.updateProjectionMatrix();
  };

  frameView() {
    if (this.inside) {
      this.camera.fov = 70;
      this.camera.near = 0.02;
      this.camera.far = 5000;
      this.camera.position.set(0, 0, 0);
      this.controls.target.set(0, 0, -0.02);
      this.camera.updateProjectionMatrix();
      this.controls.update();
      return;
    }
    const box = this.worldBox();
    const centre = box.getCenter(new THREE.Vector3());
    const radius = Math.max(1e-3, box.getSize(new THREE.Vector3()).length() / 2);
    this.camera.fov = 50;
    const dist = radius / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * (this.kind === "mesh" ? 1.05 : 0.9);
    const dir = new THREE.Vector3(0.55, 0.42, 1).normalize();
    this.camera.position.copy(centre).addScaledVector(dir, dist);
    this.camera.near = Math.max(1e-4, dist / 1000);
    this.camera.far = dist * 100;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(centre);
    this.controls.update();
  }

  private placeGrid() {
    const visible = this.grid?.visible ?? (this.kind === "mesh" || this.kind === "motion");
    if (this.grid) { this.scene.remove(this.grid); this.grid.geometry.dispose(); (this.grid.material as THREE.Material).dispose(); }
    const box = this.worldBox();
    const size = box.getSize(new THREE.Vector3());
    const span = Math.max(size.x, size.z, 1e-3) * 2.5;
    const step = Math.pow(10, Math.floor(Math.log10(span / 10)));
    const divisions = Math.min(200, Math.max(4, Math.round(span / step)));
    this.grid = new THREE.GridHelper(divisions * step, divisions, 0x30363d, 0x21262d);
    this.grid.position.set(box.getCenter(new THREE.Vector3()).x, box.min.y, box.getCenter(new THREE.Vector3()).z);
    this.grid.visible = visible;
    this.scene.add(this.grid);
  }

  setGrid(on: boolean) { if (this.grid) this.grid.visible = on; }
  setAutoRotate(on: boolean) { this.controls.autoRotate = on; this.controls.autoRotateSpeed = 1.2; }
  setBones(on: boolean) { if (this.skeleton) this.skeleton.visible = on; }

  setWireframe(on: boolean) {
    this.content.traverse((o: any) => {
      if (o.isMesh) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m: any) => { if (m && "wireframe" in m) m.wireframe = on; });
    });
  }

  setCollision(on: boolean) { this.content.traverse((o: any) => { if (o.userData.collision) o.visible = on; }); }

  setLod(level: number) {
    this.content.traverse((o: any) => { if (o.userData.lod !== undefined) o.visible = o.userData.lod === level; });
    return Math.round(this.countVisibleTris());
  }

  setPointSize(px: number) {
    this.content.traverse((o: any) => { if (o.isPoints) (o.material as THREE.PointsMaterial).size = px; });
  }

  setFrame(i: number) {
    if (!this.frames.length) return;
    this.frames[this.frame].visible = false;
    this.frame = ((i % this.frames.length) + this.frames.length) % this.frames.length;
    this.frames[this.frame].visible = true;
    this.onFrame?.(this.frame);
  }

  // ------------------------------------------------------------------ picking, views and marks
  // Everything below works in the file's own coordinates ("local": inside the up-axis rotation), so
  // hotspots and measurements stay valid whichever up axis is shown and in tools that keep coordinates.
  private v3 = (a: number[]) => new THREE.Vector3(a[0], a[1], a[2]);
  private arr = (v: THREE.Vector3) => [v.x, v.y, v.z].map((x) => Math.round(x * 1e6) / 1e6);

  /** The surface point under a screen position (client px), with its normal; null when nothing is hit. */
  pick(clientX: number, clientY: number): { point: number[]; normal: number[] | null } | null {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    (this.raycaster.params as any).Points = { threshold: this.localBox.getSize(new THREE.Vector3()).length() / 400 };
    const targets: THREE.Object3D[] = [];
    this.content.traverseVisible((o: any) => {
      if (o === this.marks || o.userData.collision || o.isSkeletonHelper) return;
      if (o.isMesh || o.isPoints || o instanceof SplatMesh) targets.push(o);
    });
    const hits = this.raycaster.intersectObjects(targets, false).filter((h: any) => !h.object.userData.collision);
    if (!hits.length) return null;
    const hit: any = hits[0];
    const inv = this.content.matrixWorld.clone().invert();
    const local = hit.point.clone().applyMatrix4(inv);
    let n: THREE.Vector3;
    if (hit.face?.normal) n = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
    else n = this.raycaster.ray.direction.clone().negate();
    if (n.dot(this.raycaster.ray.direction) > 0) n.negate();   // face the viewer
    n.transformDirection(inv);
    return { point: this.arr(local), normal: this.arr(n.normalize()) };
  }

  /** Screen position (CSS px inside the viewer) of a local point; facing = its normal looks at the camera. */
  toScreen(p: number[], normal?: number[] | null): { x: number; y: number; behind: boolean; facing: boolean } {
    const w = this.v3(p).applyMatrix4(this.content.matrixWorld);
    const v = w.clone().project(this.camera);
    const r = this.renderer.domElement;
    let facing = true;
    if (normal) {
      const nw = this.v3(normal).transformDirection(this.content.matrixWorld);
      facing = nw.dot(this.camera.position.clone().sub(w)) > 0;
    }
    return { x: (v.x + 1) / 2 * r.clientWidth, y: (1 - v.y) / 2 * r.clientHeight, behind: v.z > 1, facing };
  }

  getView(): { position: number[]; target: number[] } {
    const inv = this.content.matrixWorld.clone().invert();
    return { position: this.arr(this.camera.position.clone().applyMatrix4(inv)),
             target: this.arr(this.controls.target.clone().applyMatrix4(inv)) };
  }

  setView(v: { position: number[]; target: number[] }) {
    this.content.updateMatrixWorld(true);
    this.camera.position.copy(this.v3(v.position).applyMatrix4(this.content.matrixWorld));
    this.controls.target.copy(this.v3(v.target).applyMatrix4(this.content.matrixWorld));
    const d = this.camera.position.distanceTo(this.controls.target);
    this.camera.near = Math.max(1e-4, d / 1000);
    this.camera.far = Math.max(d * 100, this.camera.far);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  /** Size of the model in its own units (for "this is 120 mm" scale setting and marker sizes). */
  modelSize(): number { return this.localBox.getSize(new THREE.Vector3()).length(); }

  /** Draw (or clear, with null) the measurement: a line between two local points and two dots. */
  setMeasure(a: number[] | null, b: number[] | null) {
    this.marks.children.slice().forEach((c: any) => { this.marks.remove(c); c.geometry?.dispose(); c.material?.dispose(); });
    if (!this.marks.parent) this.content.add(this.marks);
    const r = this.modelSize() / 220;
    const dot = (p: number[]) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 8), new THREE.MeshBasicMaterial({ color: 0xf0b72f, depthTest: false }));
      m.position.copy(this.v3(p));
      m.renderOrder = 999;
      this.marks.add(m);
    };
    if (a) dot(a);
    if (b) dot(b);
    if (a && b) {
      const g = new THREE.BufferGeometry().setFromPoints([this.v3(a), this.v3(b)]);
      const line = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xf0b72f, depthTest: false }));
      line.renderOrder = 999;
      this.marks.add(line);
    }
  }

  screenshot(): string {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL("image/png");
  }

  dispose() {
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    this.ro.disconnect();
    this.controls.dispose();
    this.splats.forEach((s) => s.dispose());
    this.content.traverse((o: any) => {
      if (o.geometry) o.geometry.dispose?.();
      (Array.isArray(o.material) ? o.material : o.material ? [o.material] : []).forEach((m: any) => {
        Object.values(m).forEach((v: any) => v?.isTexture && v.dispose());
        m.dispose?.();
      });
    });
    this.scene.environment?.dispose();
    this.pmrem.dispose();
    (this.spark as any)?.dispose?.();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}
