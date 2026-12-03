"""Pipeline catalogue: UI schema (inputs/params) + how each pipeline expands into steps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .jobs import StepError, StepSpec

IMAGE_EXT = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"]
VIDEO_EXT = [".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts"]
MESH_EXT = [".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".fbx", ".vrm"]
TRIMESH_EXT = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off"}


@dataclass
class Param:
    id: str
    label: str
    type: str                       # int | float | bool | choice | text
    default: Any
    help: str = ""
    choices: list[dict] | None = None   # [{"value":..., "label":...}]
    min: float | None = None
    max: float | None = None
    step: float | None = None
    advanced: bool = False
    visible_if: dict | None = None      # {"param_id": [allowed values]}
    unit: str = ""


@dataclass
class InputSpec:
    id: str
    label: str
    kinds: list[str]                # image | video | mesh | folder
    multiple: bool = False
    required: bool = True
    help: str = ""


@dataclass
class Pipeline:
    id: str
    title: str
    group: str
    description: str
    inputs: list[InputSpec]
    params: list[Param]
    outputs: str
    notes: list[str] = field(default_factory=list)
    icon: str = "cube"
    experimental: bool = False
    _build: Callable | None = None
    _requirements: Callable | None = None
    _validate: Callable | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("_build", "_requirements", "_validate"):
            d.pop(k, None)
        return d

    def resolve_params(self, params: dict | None) -> dict:
        out = {}
        params = params or {}
        for p in self.params:
            v = params.get(p.id, p.default)
            if v is None:
                v = p.default
            try:
                if p.type == "int":
                    v = int(v)
                elif p.type == "float":
                    v = float(v)
                elif p.type == "bool":
                    v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
                elif p.type == "choice":
                    allowed = [c["value"] for c in (p.choices or [])]
                    match = [a for a in allowed if str(a) == str(v)]
                    if not match:
                        raise StepError(f"{p.label}: {v!r} is not one of {allowed}")
                    v = match[0]
                else:
                    v = str(v)
            except (TypeError, ValueError):
                raise StepError(f"{p.label}: invalid value {v!r}")
            if p.type in ("int", "float"):
                if p.min is not None and v < p.min:
                    raise StepError(f"{p.label} must be ≥ {p.min}")
                if p.max is not None and v > p.max:
                    raise StepError(f"{p.label} must be ≤ {p.max}")
            out[p.id] = v
        return out

    def validate(self, inputs: dict, params: dict) -> None:
        for spec in self.inputs:
            val = inputs.get(spec.id)
            items = val if isinstance(val, list) else ([val] if val else [])
            if spec.required and not items:
                raise StepError(f"{spec.label} is required")
            if not spec.multiple and len(items) > 1:
                raise StepError(f"{spec.label}: choose a single item")
            for it in items:
                p = Path(it)
                if not p.exists():
                    raise StepError(f"Input not found: {it}")
                kind = classify(p)
                if kind not in spec.kinds:
                    raise StepError(f"{p.name}: expected {', '.join(spec.kinds)}, got {kind}")
        if self._validate:
            self._validate(inputs, params)

    def build(self, inputs: dict, params: dict) -> list[StepSpec]:
        assert self._build is not None
        return self._build(inputs, params)

    def requirements(self, inputs: dict, params: dict) -> list[tuple[str, list[str]]]:
        return self._requirements(inputs, params) if self._requirements else []

    def job_title(self, inputs: dict, params: dict) -> str:
        names = []
        for spec in self.inputs:
            v = inputs.get(spec.id)
            for it in (v if isinstance(v, list) else ([v] if v else [])):
                names.append(Path(it).name)
        if not names:
            return self.title
        label = names[0] if len(names) == 1 else f"{names[0]} +{len(names) - 1}"
        return f"{self.title.split(' (')[0]} · {label}"


def classify(p: Path) -> str:
    if p.is_dir():
        return "folder"
    ext = p.suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    if ext in MESH_EXT:
        return "mesh"
    return "unknown"


def _items(inputs: dict, key: str) -> list[str]:
    v = inputs.get(key)
    return v if isinstance(v, list) else ([v] if v else [])


def C(*pairs: tuple[Any, str]) -> list[dict]:
    return [{"value": v, "label": l} for v, l in pairs]


# ------------------------------------------------------------------ shared params
def cad_params(prefix_visible: dict | None = None) -> list[Param]:
    return [
        Param("target_size_mm", "Real size", "float", 0.0, min=0, max=1e6, step=1, unit="mm",
              help="Scale the result so the chosen axis measures this many millimetres (0 = keep model units). "
                   "Photos carry no absolute scale, so measure one dimension of the real object.",
              visible_if=prefix_visible),
        Param("size_axis", "Measured axis", "choice", "max",
              choices=C(("max", "Longest side"), ("x", "Width (X)"), ("y", "Depth (Y)"), ("z", "Height (Z)")),
              visible_if=prefix_visible),
    ]


ENGINES = C(("godot", "Godot 4 (GLB, collision hints)"), ("unity", "Unity (GLB + FBX, LOD Group)"),
            ("unreal", "Unreal Engine 5 (FBX, UCX collision)"), ("generic", "Generic glTF + OBJ"))


def game_params(visible: dict | None = None, default_on: bool = False) -> list[Param]:
    on = {"game_ready": [True]}
    return [
        Param("game_ready", "Also make a game-ready asset", "bool", default_on, visible_if=visible,
              help="Real-world scale, pivot at the base, LODs, collision and baked textures for game engines."),
        Param("game_engine", "Game engine", "choice", "godot", choices=ENGINES, visible_if=on),
        Param("real_size_m", "Real height/size", "float", 0.0, min=0, max=10000, step=0.05, unit="m", visible_if=on,
              help="Scale so the chosen axis measures this many metres (0 = keep)."),
        Param("game_size_axis", "Measured axis", "choice", "max", visible_if=on,
              choices=C(("max", "Longest side"), ("y", "Height (Y)"), ("x", "Width (X)"), ("z", "Depth (Z)"))),
        Param("max_triangles", "LOD0 triangle budget", "int", 60_000, min=1_000, max=2_000_000, step=1_000, visible_if=on,
              advanced=True),
        Param("collision", "Collision", "choice", "convex", visible_if=on, advanced=True,
              choices=C(("convex", "Single convex hull"), ("decompose", "Convex decomposition (CoACD)"), ("none", "None"))),
        Param("fbx", "Also export FBX (+ USDZ) via Blender", "bool", False, visible_if=on,
              help="Needs the ‘Engine exporter (Blender bpy)’ backend. Unity/Unreal users want this."),
    ]


def game_steps(params: dict) -> list[StepSpec]:
    if not params.get("game_ready"):
        return []
    gp = {"engine": params["game_engine"], "real_size_m": params.get("real_size_m", 0.0),
          "size_axis": {"y": "y", "x": "x", "z": "z"}.get(params.get("game_size_axis", "max"), "max"),
          "max_triangles": params.get("max_triangles", 60_000), "collision": params.get("collision", "convex"),
          "lods": params.get("lods", 2), "texture_size": params.get("texture_size", 2048)}
    steps = [StepSpec("game", f"Game-ready export ({params['game_engine'].title()})", "cad", "game_export", gp, weight=1)]
    if params.get("fbx") or params.get("usdz"):
        steps.append(StepSpec("fbx", "Export FBX/USDZ (Blender)", "blender", "blender_export",
                              {"engine": params["game_engine"], "usdz": params.get("usdz", params.get("fbx", False))}, weight=0.5))
    return steps


def game_reqs(params: dict) -> list[tuple[str, list[str]]]:
    if not params.get("game_ready"):
        return []
    req = [("cad", [])]
    if params.get("fbx") or params.get("usdz"):
        req.append(("blender", []))
    return req


def _no_fbx_input(inputs: dict, params: dict, key: str = "mesh") -> None:
    for it in _items(inputs, key):
        if Path(it).suffix.lower() not in TRIMESH_EXT:
            raise StepError(f"{Path(it).name}: use GLB, glTF, OBJ, STL or PLY here (FBX/VRM are accepted by Auto-rig).")


# ------------------------------------------------------------------ 1. photos/video -> splat
QUALITY = {
    "preview": {"iters": 7000, "max_images": 120, "max_size": 1280},
    "standard": {"iters": 30000, "max_images": 250, "max_size": 1600},
    "high": {"iters": 30000, "max_images": 400, "max_size": 2400},
}


def _photos_build(inputs: dict, params: dict) -> list[StepSpec]:
    q = QUALITY[params["quality"]]
    common = {"max_images": params["max_images"] or q["max_images"], "max_size": params["max_size"] or q["max_size"]}
    steps = [
        StepSpec("prepare", "Prepare images / extract video frames", "sfm", "prepare_images", common, weight=1),
        StepSpec("solve", "Solve cameras (COLMAP)", "sfm", "sfm", {"matcher": params["matcher"]}, weight=3),
    ]
    iters = params["iterations"] or q["iters"]
    if params["engine"] == "lichtfeld":
        steps.append(StepSpec("train", "Train splat (LichtFeld Studio)", "lichtfeld", "lichtfeld_train",
                              {"iterations": iters}, weight=8))
    else:
        steps.append(StepSpec("train", "Train splat (gsplat)", "gsplat", "gsplat_train", {"iterations": iters}, weight=8))
    if params["extract_mesh"]:
        steps.append(StepSpec("mesh", "Extract mesh from splat", "gsplat", "splat_mesh", {}, weight=2))
        if params["export_cad"]:
            steps.append(StepSpec("cad", "Export CAD files", "cad", "mesh_to_cad", {"source_output": "mesh_path"}, weight=0.5))
        steps += game_steps(params)
    return steps


def _photos_req(inputs: dict, params: dict) -> list[tuple[str, list[str]]]:
    req = [("sfm", [])]
    req.append(("lichtfeld" if params["engine"] == "lichtfeld" else "gsplat", []))
    if params["extract_mesh"]:
        req.append(("gsplat", []))
        if params["export_cad"]:
            req.append(("cad", []))
        req += game_reqs(params)
    return req


def _photos_validate(inputs: dict, params: dict) -> None:
    items = [Path(i) for i in _items(inputs, "media")]
    kinds = {classify(p) for p in items}
    if "video" in kinds and kinds - {"video"}:
        raise StepError("Use either videos or photos in one job, not both.")
    n_images = 0
    for p in items:
        if p.is_dir():
            n_images += sum(1 for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        elif classify(p) == "image":
            n_images += 1
    if "video" not in kinds and n_images < 3:
        raise StepError("At least 3 overlapping photos are needed (20–300 recommended).")


PHOTOS_TO_SPLAT = Pipeline(
    id="photos_to_splat", title="Photos / video → Gaussian splat", group="Capture → 3D", icon="camera",
    description="Walk around an object or room, then turn the photos or video into a photoreal 3D Gaussian splat. "
                "Cameras are solved with COLMAP; training uses gsplat (or your LichtFeld Studio).",
    inputs=[InputSpec("media", "Photos (folder or files) or walk-around video(s)", ["folder", "image", "video"], multiple=True,
                      help="20–300 sharp, overlapping photos, or a slow 30–120 s video.")],
    params=[
        Param("quality", "Quality", "choice", "standard",
              choices=C(("preview", "Preview (7k iterations, fast)"), ("standard", "Standard (30k iterations)"),
                        ("high", "High (30k, larger images)"))),
        Param("engine", "Training engine", "choice", "gsplat",
              choices=C(("gsplat", "gsplat (built-in)"), ("lichtfeld", "LichtFeld Studio (external)"))),
        Param("strategy", "Densification", "choice", "mcmc",
              choices=C(("mcmc", "MCMC (fixed splat budget, VRAM-safe)"), ("default", "Classic adaptive (3DGS)"),
                        ("mrnf", "MRNF (LichtFeld only)"), ("igs+", "IGS+ (LichtFeld only)")),
              help="MCMC keeps the splat count under the budget below — the safe choice for 12–16 GB GPUs."),
        Param("max_gaussians", "Splat budget", "int", 1_000_000, min=50_000, max=6_000_000, step=50_000,
              help="Upper limit of Gaussians (MCMC). 1M ≈ 250 MB file, fits 12 GB VRAM."),
        Param("extract_mesh", "Also extract a mesh", "bool", False,
              help="Builds a coloured mesh (GLB/STL/OBJ) by fusing rendered depth maps (TSDF). Needs gsplat."),
        Param("export_cad", "…and export CAD files (STEP/STL)", "bool", False, visible_if={"extract_mesh": [True]}),
        *cad_params({"export_cad": [True]}),
        *game_params({"extract_mesh": [True]}),
        Param("matcher", "Image matching", "choice", "auto", advanced=True,
              choices=C(("auto", "Auto (sequential for video)"), ("sequential", "Sequential (video frames)"),
                        ("exhaustive", "Exhaustive (unordered photos)"))),
        Param("iterations", "Iterations override", "int", 0, min=0, max=200_000, step=1000, advanced=True,
              help="0 = use the quality preset."),
        Param("max_images", "Max images override", "int", 0, min=0, max=2000, advanced=True,
              help="0 = preset. Video frames are picked by sharpness."),
        Param("max_size", "Max image size override", "int", 0, min=0, max=8000, unit="px", advanced=True),
        Param("sh_degree", "Colour detail (SH degree)", "int", 3, min=0, max=3, advanced=True),
        Param("antialiased", "Anti-aliased rasterization", "bool", True, advanced=True),
        Param("mesh_detail", "Mesh detail", "choice", "medium", advanced=True,
              choices=C(("coarse", "Coarse"), ("medium", "Medium"), ("fine", "Fine")),
              visible_if={"extract_mesh": [True]}),
    ],
    outputs="scene.ply (3DGS), optional mesh.glb / .stl / .obj and CAD files",
    notes=["No real-world scale: set ‘Real size’ for CAD output.", "Moving objects and reflective surfaces reconstruct poorly."],
    _build=_photos_build, _requirements=_photos_req, _validate=_photos_validate,
)


# ------------------------------------------------------------------ 2. image -> mesh (TRELLIS.2)
def _trellis_models(params: dict) -> list[str]:
    models = ["trellis2-4b", "trellis-ss-decoder", "dinov3-vitl16"]
    if params.get("background") == "rmbg2":
        models.append("rmbg2")
    elif params.get("background") == "birefnet":
        models.append("birefnet")
    else:
        models.append("birefnet")  # pipeline constructor always loads a matting model
    return models


def _mesh_build(inputs: dict, params: dict) -> list[StepSpec]:
    steps = [StepSpec("generate", "Generate textured mesh (TRELLIS.2)", "trellis2", "trellis2_mesh", {},
                      weight=6, models=_trellis_models(params))]
    if params["export_cad"]:
        steps.append(StepSpec("cad", "Export CAD files", "cad", "mesh_to_cad", {"source_output": "mesh_path"}, weight=0.5))
    return steps + game_steps(params)


def _mesh_req(inputs, params):
    req = [("trellis2", _trellis_models(params))]
    if params["export_cad"]:
        req.append(("cad", []))
    return req + game_reqs(params)


IMAGE_TO_MESH = Pipeline(
    id="image_to_mesh", title="Image → textured 3D mesh (TRELLIS.2)", group="Generate from one image", icon="shapes",
    description="Generates a PBR-textured 3D model (GLB) from a single photo or drawing. The hidden sides are imagined "
                "by the model, so use it for props, replicas and visualisation rather than measurement.",
    inputs=[InputSpec("image", "Image", ["image"], help="One object, plain background works best. PNG with transparency is used as-is.")],
    params=[
        Param("resolution", "Resolution", "choice", "512",
              choices=C(("512", "512³ — fits 12–16 GB (recommended)"), ("1024_cascade", "1024³ cascade — needs ~24 GB"),
                        ("1536_cascade", "1536³ cascade — needs 40 GB+"))),
        Param("texture_size", "Texture size", "choice", 2048, choices=C((1024, "1024"), (2048, "2048"), (4096, "4096"))),
        Param("faces", "Target triangle count", "int", 300_000, min=5_000, max=2_000_000, step=5_000),
        Param("background", "Background removal", "choice", "birefnet",
              choices=C(("birefnet", "BiRefNet (open licence)"), ("rmbg2", "RMBG-2.0 (gated, non-commercial)"),
                        ("none", "None — image already has transparency"))),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
        Param("export_cad", "Also export CAD files (STEP/STL)", "bool", False),
        *cad_params({"export_cad": [True]}),
        *game_params(),
    ],
    outputs="model.glb (PBR), optional STL/OBJ/STEP and game-engine package",
    notes=["Linux only. Officially tested on 24 GB GPUs; 512³ runs in low-VRAM mode on 12–16 GB."],
    _build=_mesh_build, _requirements=_mesh_req,
)


# ------------------------------------------------------------------ 3. image -> splat (TripoSplat)
IMAGE_TO_SPLAT = Pipeline(
    id="image_to_splat", title="Image → Gaussian splat (TripoSplat)", group="Generate from one image", icon="sparkles",
    description="Turns one image into a 3D Gaussian splat with a chosen splat count. Fast and light (~10 GB VRAM).",
    inputs=[InputSpec("image", "Image", ["image"])],
    params=[
        Param("num_gaussians", "Splat count", "choice", 131072,
              choices=C((32768, "32k (light, web)"), (65536, "65k"), (131072, "131k (balanced)"), (262144, "262k (max detail)"))),
        Param("steps", "Sampling steps", "int", 20, min=5, max=50),
        Param("guidance_scale", "Guidance", "float", 3.0, min=1.0, max=10.0, step=0.5, advanced=True),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
    ],
    outputs="splat.ply + splat.splat",
    _build=lambda inputs, params: [StepSpec("generate", "Generate splat (TripoSplat)", "triposplat", "triposplat_run", {},
                                            weight=3, models=["triposplat"])],
    _requirements=lambda inputs, params: [("triposplat", ["triposplat"])],
)


# ------------------------------------------------------------------ 4. stereo (iw3)
DEPTH_MODEL_TO_PREFETCH = {"Any_V2_S": "iw3-any-v2-s", "VDA_S": "iw3-vda-s", "ZoeD_N": "iw3-zoed-n"}


def _stereo_models(params: dict) -> list[str]:
    models = [DEPTH_MODEL_TO_PREFETCH[params["depth_model"]]]
    if params["method"].startswith("row_flow"):
        models.insert(0, "iw3-stereo")
    return models

STEREO = Pipeline(
    id="stereo", title="2D video / photo → stereo 3D (iw3)", group="Stereo for VR", icon="glasses",
    description="Converts ordinary videos or photos into side-by-side 3D for VR headsets (Quest), 3D TVs or "
                "red-cyan glasses, using AI depth estimation.",
    inputs=[InputSpec("media", "Videos or images", ["video", "image", "folder"], multiple=True)],
    params=[
        Param("output_format", "Output format", "choice", "full_sbs",
              choices=C(("full_sbs", "Full SBS (Quest, best quality)"), ("half_sbs", "Half SBS (3D TVs)"),
                        ("vr180", "VR180 (equirectangular)"), ("anaglyph", "Anaglyph (red-cyan glasses)"))),
        Param("depth_model", "Depth model", "choice", "VDA_S",
              choices=C(("VDA_S", "Video Depth Anything S — stable for video"), ("Any_V2_S", "Depth Anything V2 S — photos"),
                        ("ZoeD_N", "ZoeDepth N — indoor, larger"))),
        Param("method", "View synthesis", "choice", "row_flow_v3",
              choices=C(("row_flow_v3", "row_flow v3 (default)"), ("row_flow_v3_sym", "row_flow v3 symmetric"),
                        ("forward_fill", "forward fill (no model)"))),
        Param("divergence", "3D strength", "float", 2.0, min=0.0, max=6.0, step=0.25,
              help="Higher = stronger depth but more artefacts at edges."),
        Param("convergence", "Screen distance", "float", 0.5, min=0.0, max=1.0, step=0.05,
              help="0 = everything pops out, 1 = everything behind the screen."),
        Param("max_fps", "Max frame rate", "int", 30, min=5, max=120, advanced=True),
        Param("preserve_screen_border", "Keep frame edges flat", "bool", True, advanced=True),
        Param("video_codec", "Video codec", "choice", "libx264", advanced=True,
              choices=C(("libx264", "H.264 (most compatible)"), ("libx265", "H.265 (smaller)"))),
        Param("crf", "Video quality (CRF)", "int", 20, min=10, max=35, advanced=True),
    ],
    outputs="*_LRF_Full_SBS.mp4 / images",
    _build=lambda inputs, params: [StepSpec("convert", "Convert to stereo (iw3)", "iw3", "iw3_stereo", {}, weight=5,
                                            models=_stereo_models(params))],
    _requirements=lambda inputs, params: [("iw3", _stereo_models(params))],
)


# ------------------------------------------------------------------ 5. video -> 4D (4DGaussians)
def _fourd_validate(inputs, params):
    vids = _items(inputs, "videos")
    if len(vids) == 1 and params["mode"] == "multiview":
        raise StepError("Multi-camera mode needs at least 2 synchronized videos.")


FOURD = Pipeline(
    id="video_to_4d", title="Video → 4D Gaussian splat (4DGaussians)", group="Capture → 3D", icon="film",
    experimental=True,
    description="Reconstructs a moving scene (a demonstration, a machine in motion) as a 4D splat you can play back "
                "and orbit. Several synchronized, fixed cameras give the best results; one moving camera is experimental.",
    inputs=[InputSpec("videos", "Video(s) — one per camera, same length", ["video"], multiple=True)],
    params=[
        Param("mode", "Capture type", "choice", "auto",
              choices=C(("auto", "Auto (≥2 videos = multi-camera)"), ("multiview", "Multi-camera rig"),
                        ("monocular", "Single moving camera (experimental)"))),
        Param("max_frames", "Frames to use", "int", 150, min=20, max=600, help="Per camera, evenly spaced."),
        Param("max_size", "Frame size", "int", 960, min=320, max=1920, unit="px"),
        Param("quality", "Training length", "choice", "standard",
              choices=C(("fast", "Fast (3k + 7k iterations)"), ("standard", "Standard (3k + 14k)"))),
        Param("export_frames", "Exported time steps", "int", 60, min=10, max=300,
              help="How many frames of the 4D splat to export for playback."),
        Param("sh0_only", "Compact export (base colour only)", "bool", True, advanced=True,
              help="Drops view-dependent colour to make playback files ~4× smaller."),
    ],
    outputs="frames/time_*.ply + sequence.json (played in the viewer)",
    notes=["Linux only. The rasterizer is under Inria's non-commercial licence."],
    _build=lambda inputs, params: [
        StepSpec("prepare", "Extract frames and solve cameras", "sfm", "fourdgs_prepare", {}, weight=2),
        StepSpec("train", "Train 4D Gaussians", "fourdgs", "fourdgs_train", {}, weight=10),
        StepSpec("export", "Export 4D playback frames", "fourdgs", "fourdgs_export", {}, weight=1),
    ],
    _requirements=lambda inputs, params: [("sfm", []), ("fourdgs", [])],
    _validate=_fourd_validate,
)


# ------------------------------------------------------------------ 6. mesh -> CAD
MESH_TO_CAD = Pipeline(
    id="mesh_to_cad", title="Mesh → CAD files (STEP / STL / OBJ)", group="CAD", icon="ruler",
    description="Scales a mesh to real dimensions, repairs and simplifies it, and exports STEP (faceted solid), STL and OBJ "
                "for FreeCAD, Fusion, SolidWorks or 3D printing. Works for any shape.",
    inputs=[InputSpec("mesh", "Mesh", ["mesh"], help="GLB, OBJ, STL, PLY or OFF")],
    params=[
        *cad_params(),
        Param("up_axis", "Source up-axis", "choice", "auto",
              choices=C(("auto", "Auto (GLB/glTF = Y-up)"), ("y", "Y-up"), ("z", "Z-up (no change)"))),
        Param("faces", "Max triangles in STEP", "int", 40_000, min=500, max=200_000, step=500,
              help="STEP stores every triangle as a face; keep this modest so CAD tools stay responsive."),
        Param("repair", "Repair (fill holes, fix normals)", "bool", True),
        Param("center", "Center on origin, sit on Z=0", "bool", True),
        Param("colors", "Keep colours in STEP", "bool", True,
              help="STEP cannot store image textures; each facet gets the texture colour under it instead."),
    ],
    outputs="part.step (with colours), part.stl, part.obj + report.json",
    _build=lambda inputs, params: [StepSpec("cad", "Export CAD files", "cad", "mesh_to_cad", {}, weight=1)],
    _requirements=lambda inputs, params: [("cad", [])],
    _validate=lambda inputs, params: _no_fbx_input(inputs, params),
)


# ------------------------------------------------------------------ 7. parametric CAD (cadrille)
def _param_cad_build(inputs, params):
    steps = []
    src = _items(inputs, "source")
    if src and classify(Path(src[0])) == "image":
        steps.append(StepSpec("mesh", "Image → mesh (TRELLIS.2, geometry for CAD)", "trellis2", "trellis2_mesh",
                              {"resolution": "512", "texture_size": 1024, "faces": 200_000, "background": "birefnet",
                               "seed": params["seed"]}, weight=5, models=_trellis_models({"background": "birefnet"})))
    steps.append(StepSpec("generate", "Generate CadQuery code (cadrille)", "cadrille", "cadrille_generate",
                          {}, weight=3, models=["cadrille-rl", "qwen2-vl-processor"]))
    steps.append(StepSpec("build", "Build, score and export the CAD model", "cad", "cad_execute", {}, weight=1))
    return steps


def _param_cad_req(inputs, params):
    req = [("cadrille", ["cadrille-rl", "qwen2-vl-processor"]), ("cad", [])]
    src = _items(inputs, "source")
    if src and classify(Path(src[0])) == "image":
        req.insert(0, ("trellis2", _trellis_models({"background": "birefnet"})))
    return req


PARAMETRIC_CAD = Pipeline(
    id="parametric_cad", title="Parametric CAD from image or mesh (cadrille)", group="CAD", icon="code",
    experimental=True,
    description="Writes editable CadQuery Python code (sketches, extrusions, holes) that rebuilds a mechanical part, "
                "plus STEP/STL. From an image, TRELLIS.2 first makes a mesh. Works for simple engineered parts, "
                "not for organic shapes.",
    inputs=[InputSpec("source", "Mesh or image of the part", ["mesh", "image"])],
    params=[
        Param("candidates", "Candidates to try", "int", 4, min=1, max=12,
              help="Several programs are sampled; the one whose solid best matches the input shape is kept."),
        Param("temperature", "Sampling temperature", "float", 0.6, min=0.1, max=1.5, step=0.1, advanced=True),
        *cad_params(),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
    ],
    outputs="part.py (CadQuery), part.step, part.stl, candidates/ + scores",
    notes=["cadrille weights are CC BY-NC 4.0 (non-commercial)."],
    _build=_param_cad_build, _requirements=_param_cad_req,
)


# ------------------------------------------------------------------ 8. image -> mesh (TripoSG, by Tripo)
def _tripo_models_tex() -> list[str]:
    return ["trellis2-4b", "trellis-ss-decoder", "dinov3-vitl16", "birefnet", "trellis2-texturing"]


def _tripo_build(inputs, params):
    steps = [StepSpec("shape", "Generate detailed shape (TripoSG)", "triposg", "triposg_mesh", {}, weight=3,
                      models=["triposg", "rmbg14"])]
    if params["texture"] == "trellis2":
        steps.append(StepSpec("texture", "Paint PBR texture (TRELLIS.2)", "trellis2", "trellis2_texture", {}, weight=3,
                              models=_tripo_models_tex()))
    if params["export_cad"]:
        steps.append(StepSpec("cad", "Export CAD files", "cad", "mesh_to_cad", {"source_output": "mesh_path"}, weight=0.5))
    return steps + game_steps(params)


def _tripo_req(inputs, params):
    req = [("triposg", ["triposg", "rmbg14"])]
    if params["texture"] == "trellis2":
        req.append(("trellis2", _tripo_models_tex()))
    if params["export_cad"]:
        req.append(("cad", []))
    return req + game_reqs(params)


IMAGE_TO_MESH_TRIPO = Pipeline(
    id="image_to_mesh_tripo", title="Image → detailed mesh (TripoSG, by Tripo)", group="Generate from one image",
    icon="diamond",
    description="Tripo's open-source TripoSG model: crisp, high-detail geometry from one image (8 GB VRAM). "
                "Optionally painted with PBR textures by TRELLIS.2, exported to CAD or packaged for game engines.",
    inputs=[InputSpec("image", "Image", ["image"], help="One object; transparent PNGs skip background removal.")],
    params=[
        Param("tsg_faces", "Max triangles", "int", 200_000, min=2_000, max=2_000_000, step=2_000),
        Param("texture", "Texture", "choice", "none",
              choices=C(("none", "None — geometry only (best for printing/CAD)"), ("trellis2", "PBR texture by TRELLIS.2"))),
        Param("texture_size", "Texture size", "choice", 2048, choices=C((1024, "1024"), (2048, "2048"), (4096, "4096")),
              visible_if={"texture": ["trellis2"]}),
        Param("texture_resolution", "Texturing resolution", "choice", 512, visible_if={"texture": ["trellis2"]},
              choices=C((512, "512 — fits 12–16 GB"), (1024, "1024 — needs ~24 GB"))),
        Param("steps", "Sampling steps", "int", 50, min=10, max=100, advanced=True),
        Param("guidance_scale", "Guidance", "float", 7.0, min=1.0, max=15.0, step=0.5, advanced=True),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
        Param("export_cad", "Also export CAD files (STEP/STL)", "bool", False),
        *cad_params({"export_cad": [True]}),
        *game_params(),
    ],
    outputs="mesh.glb (+ textured.glb), optional CAD files and game package",
    notes=["Linux only (needs a CUDA compiler once for the diso extension)."],
    _build=_tripo_build, _requirements=_tripo_req,
)


# ------------------------------------------------------------------ 9. auto-rig (UniRig, by Tripo)
def _rig_build(inputs, params):
    return [StepSpec("rig", "Auto-rig (UniRig)", "unirig", "unirig_rig", {}, weight=4, models=["unirig", "opt350m-config"])] + game_steps(params)


AUTO_RIG = Pipeline(
    id="auto_rig", title="Auto-rig a character (UniRig, by Tripo)", group="Games & engines", icon="bone",
    experimental=True,
    description="Predicts a skeleton and skinning weights so a character, creature or articulated object can be "
                "animated in Godot, Unity, Unreal or Blender. Works best on a single figure in a T- or A-pose.",
    inputs=[InputSpec("mesh", "Character mesh", ["mesh"], help="GLB, OBJ, FBX or VRM (one figure, no ground plane)")],
    params=[Param("seed", "Seed (try another for a different skeleton)", "int", 12345, min=0, max=2**31 - 1),
            *game_params(default_on=False)],
    outputs="*_rigged.glb (skeleton + skin weights), skin.fbx",
    notes=["Linux, Ampere or newer GPU."],
    _build=_rig_build, _requirements=lambda inputs, params: [("unirig", ["unirig", "opt350m-config"])] + game_reqs(params),
)


# ------------------------------------------------------------------ 10. game-ready export
def _game_build(inputs, params):
    p = dict(params)
    p["game_ready"] = True
    return game_steps(p)


GAME_READY = Pipeline(
    id="game_ready", title="Mesh → game-ready asset (Godot / Unity / Unreal)", group="Games & engines", icon="gamepad",
    description="Packages any mesh for a game engine: metres, Y-up, pivot at the base, LODs, collision hulls named "
                "for the engine's importer, and textures baked from vertex colours when needed.",
    inputs=[InputSpec("mesh", "Mesh", ["mesh"], help="GLB, glTF, OBJ, STL or PLY")],
    params=[replace(p_, visible_if=None) for p_ in game_params(default_on=True) if p_.id != "game_ready"] + [
        Param("lods", "Extra LODs (Unity/generic)", "int", 2, min=0, max=4, advanced=True),
        Param("texture_size", "Baked texture size", "choice", 2048, choices=C((512, "512"), (1024, "1024"), (2048, "2048"), (4096, "4096")),
              advanced=True),
        Param("usdz", "Also export USDZ (Apple AR)", "bool", False, advanced=True),
    ],
    outputs="<name>/<name>.glb, .obj, colliders, textures, README for the engine (+ .fbx/.usdz)",
    _build=_game_build,
    _requirements=lambda inputs, params: game_reqs({**params, "game_ready": True}),
    _validate=lambda inputs, params: _no_fbx_input(inputs, params),
)


CATALOG: dict[str, Pipeline] = {p.id: p for p in (PHOTOS_TO_SPLAT, IMAGE_TO_MESH, IMAGE_TO_MESH_TRIPO, IMAGE_TO_SPLAT,
                                                   STEREO, FOURD, MESH_TO_CAD, PARAMETRIC_CAD, GAME_READY, AUTO_RIG)}
