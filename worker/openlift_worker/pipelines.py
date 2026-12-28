"""Pipeline catalogue: UI schema (inputs/params) + how each pipeline expands into steps."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .jobs import StepError, StepSpec

IMAGE_EXT = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"]
VIDEO_EXT = [".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts"]
MESH_EXT = [".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".fbx", ".vrm"]
TRIMESH_EXT = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off"}
SPLAT_EXT = [".spz", ".splat"]
AUDIO_EXT = [".mp3", ".wav", ".ogg", ".m4a", ".flac", ".opus"]
CAD_EXT = [".step", ".stp", ".iges", ".igs", ".brep", ".brp"]
SUBTITLE_EXT = [".lrc", ".srt", ".vtt"]
MOTION_EXT = [".bvh"]


def is_splat_ply(p: Path) -> bool:
    """A .ply holding 3D Gaussians (f_dc_0 / opacity properties) rather than a mesh or point cloud."""
    try:
        with open(p, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    end = head.find(b"end_header")
    text = head[: end if end > 0 else len(head)]
    return b"f_dc_0" in text and b"opacity" in text


def glb_animated(p: Path) -> bool:
    """A GLB with animations (skins or morph targets that move), which simplifying would break."""
    try:
        with open(p, "rb") as f:
            head = f.read(20)
            if head[:4] != b"glTF":
                return False
            return bool(json.loads(f.read(int.from_bytes(head[12:16], "little"))).get("animations"))
    except (OSError, ValueError):
        return False


def same_choice(a: Any, v: Any) -> bool:
    """Is v the choice a? Numbers count as equal however they are written: a browser sends 1.0 as 1."""
    if str(a) == str(v):
        return True
    try:
        return isinstance(a, (int, float)) and not isinstance(a, bool) and not isinstance(v, bool) and float(a) == float(v)
    except (TypeError, ValueError):
        return False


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
    multiline: bool = False             # text: a multi-line box (prompts, descriptions)
    placeholder: str = ""
    auto_on: str = ""                   # bool: on by default once this engine is installed with a model
    recommended: bool = False           # bool: worth switching on, said next to it; it stays off until ticked


@dataclass
class InputSpec:
    id: str
    label: str
    kinds: list[str]                # image | video | mesh | folder
    multiple: bool = False
    required: bool = True
    help: str = ""
    paint: str = ""                 # this picture can be painted over that other input ("Paint the part")
    # the order matters: what each place shows, by the value of the parameter ``order_by`` ("" = always this list)
    order_by: str = ""
    order_labels: dict = field(default_factory=dict)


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
    workspace: str = "3d"               # 3d | reconstruction | video | cad | character (UI grouping)
    task: str = ""                      # plain-language task for the Home page
    keywords: list[str] = field(default_factory=list)
    enhance: str = ""                   # kind of prompt the enhancer can improve for this tool ("song", "cad", …)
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
                    match = [a for a in allowed if same_choice(a, v)]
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
                if "any" not in spec.kinds and kind not in spec.kinds:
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
        prompt = " ".join(str(params.get("prompt") or "").split())
        if prompt and (not names or all(not spec.required for spec in self.inputs)):
            return f"{self.title.split(' (')[0]} · {prompt[:48]}{'…' if len(prompt) > 48 else ''}"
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
    if ext == ".ply" and is_splat_ply(p):
        return "splat"
    if ext in MESH_EXT:
        return "mesh"
    if ext in SPLAT_EXT:
        return "splat"
    if ext in AUDIO_EXT:
        return "audio"
    if ext in CAD_EXT:
        return "cad"
    if ext in SUBTITLE_EXT:
        return "subtitles"
    if ext in MOTION_EXT:
        return "motion"
    return "unknown"


def _items(inputs: dict, key: str) -> list[str]:
    v = inputs.get(key)
    return v if isinstance(v, list) else ([v] if v else [])


def C(*pairs: tuple[Any, str]) -> list[dict]:
    return [{"value": v, "label": l} for v, l in pairs]


# ------------------------------------------------------------------ local language models and the prompt enhancer
LLM_FOR = {  # best first; "Automatic" uses the first one that is downloaded
    "code": ["qwen36-35b", "gemma4-12b", "qwen25-coder-14b", "qwen25-coder-7b"],
    "write": ["gemma4-12b", "qwen36-35b", "qwen25-coder-14b", "qwen25-coder-7b"],
}
LLM_CHOICES = C(("auto", "Automatic: the best one downloaded"),
                ("gemma4-12b", "Gemma 4 12B: all-rounder, fits 12–16 GB GPUs"),
                ("qwen36-35b", "Qwen3.6 35B: best for CAD and drawings, 16 GB GPU + 32 GB RAM"),
                ("qwen25-coder-14b", "Qwen2.5-Coder 14B (older)"), ("qwen25-coder-7b", "Qwen2.5-Coder 7B (older, small)"))


def llm_models(choice: str | None, skill: str) -> list[str]:
    """Models a step needs: the chosen one, or for "auto" any one of the skill's list."""
    return ["|".join(LLM_FOR[skill])] if choice in (None, "", "auto") else [choice]


def enhance_params(what: str, recommended: bool = False, own_model: bool = False) -> list[Param]:
    """‘Improve my prompt first’, for every tool that takes a description. Off until ticked; the tick is remembered."""
    out = [Param("enhance", "Improve my prompt first", "bool", False, recommended=recommended,
                 help=f"Optional. Before anything is made, a local AI turns your words into {what}. "
                      + ("Recommended for short descriptions. " if recommended else "")
                      + "You can read the result with the other files, or use ✨ Improve now to see and change it first.")]
    if not own_model:
        out.append(Param("llm_model", "Writing model", "choice", "auto", choices=LLM_CHOICES, advanced=True,
                         visible_if={"enhance": [True]}))
    return out


def enhance_steps(kind: str, params: dict, title: str = "Improve the prompt (local AI)") -> list[StepSpec]:
    if not params.get("enhance"):
        return []
    choice = params.get("llm_model") or params.get("model") or "auto"
    if choice not in {c["value"] for c in LLM_CHOICES}:
        choice = "auto"
    return [StepSpec("enhance", title, "llm", "enhance_prompt", {"enhance_kind": kind, "llm_model": choice}, weight=0.6,
                     models=llm_models(choice, "code" if kind in ("cad", "svg") else "write"))]


def enhance_reqs(kind: str, params: dict) -> list[tuple[str, list[str]]]:
    return [("llm", s.models) for s in enhance_steps(kind, params)]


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
    ] + ([Param("cad_faces", "Max triangles in STEP", "int", CAD_STEP_FACES, min=500, max=200_000, step=500, advanced=True,
                visible_if=prefix_visible,
                help="STEP stores every triangle as a face, so the mesh is simplified to this many first; the STL and "
                     "OBJ keep full resolution.")] if prefix_visible else [])


CAD_STEP_FACES = 40_000


def cad_step(params: dict) -> "StepSpec":
    """The optional 'Export CAD files' step of a generator: its own STEP triangle budget, never the generator's
    triangle count (TRELLIS.2's 'faces' used to reach the CAD tool and left 280k-facet STEP files unsimplified)."""
    return StepSpec("cad", "Export CAD files", "cad", "mesh_to_cad",
                    {"source_output": "mesh_path", "faces": int(params.get("cad_faces") or CAD_STEP_FACES)}, weight=0.5)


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
    steps = [StepSpec("prepare", "Prepare images / extract video frames", "sfm", "prepare_images", common, weight=1)]
    if params["background"] != "keep":
        ai = params["background"] == "ai"
        steps.append(StepSpec("mask", "Remove the background" + (" (AI)" if ai else " (plain backdrop)"),
                              "segment" if ai else "sfm", "mask_images", {"method": params["background"]},
                              weight=2 if ai else 1, models=[MASK_MODEL] if ai else []))
    steps.append(StepSpec("solve", "Solve cameras (COLMAP)", "sfm", "sfm", {"matcher": params["matcher"]}, weight=3))
    iters = params["iterations"] or q["iters"]
    if params["engine"] == "lichtfeld":
        steps.append(StepSpec("train", "Train splat (LichtFeld Studio)", "lichtfeld", "lichtfeld_train",
                              {"iterations": iters}, weight=8))
    else:
        steps.append(StepSpec("train", "Train splat (gsplat)", "gsplat", "gsplat_train", {"iterations": iters}, weight=8))
    if params["extract_mesh"]:
        steps.append(StepSpec("mesh", "Extract mesh from splat", "gsplat", "splat_mesh", {}, weight=2))
        if params["export_cad"]:
            steps.append(cad_step(params))
        steps += game_steps(params)
    return steps


MASK_MODEL = "isnet-general"


def _photos_req(inputs: dict, params: dict) -> list[tuple[str, list[str]]]:
    req = [("sfm", [])]
    if params.get("background") == "ai":
        req.append(("segment", [MASK_MODEL]))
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
    workspace='reconstruction', task='Turn photos or a walk-around video into a 3D scene', keywords=['splat', 'gaussian', 'photogrammetry', 'scan', 'colmap', 'reconstruct'],
    id="photos_to_splat", title="Photos / video → Gaussian splat", group="Capture → 3D", icon="camera",
    description="Walk around an object or room, then turn the photos or video into a photoreal 3D Gaussian splat. "
                "Cameras are solved with COLMAP; training uses gsplat (or your LichtFeld Studio).",
    inputs=[InputSpec("media", "Photos (folder or files) or walk-around video(s)", ["folder", "image", "video"], multiple=True,
                      help="20–300 sharp, overlapping photos, or a slow 30–120 s video.")],
    params=[
        Param("quality", "Quality", "choice", "standard",
              choices=C(("preview", "Preview (7k iterations, fast)"), ("standard", "Standard (30k iterations)"),
                        ("high", "High (30k, larger images)"))),
        Param("background", "Background", "choice", "keep",
              choices=C(("keep", "Keep (rooms, buildings, scenes)"),
                        ("backdrop", "Remove a plain backdrop (turntable, photo tent)"),
                        ("ai", "Remove any background (AI)")),
              help="For objects: only the object is solved and trained, so a turntable capture works and nothing "
                   "of the room ends up in the splat. A backdrop and turntable in one plain colour work best."),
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


# ------------------------------------------------------------------ one object out of a busy photo, for every image → 3D tool
PICK = Param("pick", "Which object", "text", "", placeholder="only for busy photos, e.g. the brass lamp",
             help="Leave it empty when the picture shows one object. Otherwise write its name: it is found and cut out first "
                  "(needs the Image and video studio).")


def pick_first(params: dict) -> list[StepSpec]:
    if not str(params.get("pick") or "").strip():
        return []
    return [StepSpec("pick", "Cut the object out", "diffusion", "object_cutout", {}, weight=0.6,
                     models=["grounding-dino", "sam2", "birefnet-general"])]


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
    steps = pick_first(params) + [StepSpec("generate", "Generate textured mesh (TRELLIS.2)", "trellis2", "trellis2_mesh", {},
                                           weight=6, models=_trellis_models(params))]
    if params["export_cad"]:
        steps.append(cad_step(params))
    return steps + game_steps(params)


def _mesh_req(inputs, params):
    req = reqs_of(pick_first(params)) + [("trellis2", _trellis_models(params))]
    if params["export_cad"]:
        req.append(("cad", []))
    return req + game_reqs(params)


IMAGE_TO_MESH = Pipeline(
    workspace='3d', task='Make a textured 3D model from one picture', keywords=['image to 3d', 'trellis', 'mesh', 'pbr', 'texture', 'model'],
    id="image_to_mesh", title="Image → textured 3D mesh (TRELLIS.2)", group="Generate from one image", icon="shapes",
    description="Generates a PBR-textured 3D model (GLB) from a single photo or drawing. The hidden sides are imagined "
                "by the model, so use it for props, replicas and visualisation rather than measurement.",
    inputs=[InputSpec("image", "Image", ["image"], help="One object, plain background works best. PNG with transparency is used as-is. This engine works from one picture. Several photos of the same object: Image → 3D, true to the picture (Pixal3D) takes up to four; Capture & Reconstruct → Photos / video → Gaussian splat takes 20 or more.")],
    params=[
        PICK,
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
    workspace='3d', task='Make a 3D splat from one picture', keywords=['splat', 'triposplat', 'gaussian'],
    id="image_to_splat", title="Image → Gaussian splat (TripoSplat)", group="Generate from one image", icon="sparkles",
    description="Turns one image into a 3D Gaussian splat with a chosen splat count. Fast and light (~10 GB VRAM).",
    inputs=[InputSpec("image", "Image", ["image"], help="This engine works from one picture. Several photos of the same object: Image → 3D, true to the picture (Pixal3D) takes up to four; Capture & Reconstruct → Photos / video → Gaussian splat takes 20 or more.")],
    params=[
        PICK,
        Param("num_gaussians", "Splat count", "choice", 131072,
              choices=C((32768, "32k (light, web)"), (65536, "65k"), (131072, "131k (balanced)"), (262144, "262k (max detail)"))),
        Param("steps", "Sampling steps", "int", 20, min=5, max=50),
        Param("guidance_scale", "Guidance", "float", 3.0, min=1.0, max=10.0, step=0.5, advanced=True),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
    ],
    outputs="splat.ply + splat.splat",
    _build=lambda inputs, params: pick_first(params) + [
        StepSpec("generate", "Generate splat (TripoSplat)", "triposplat", "triposplat_run", {}, weight=3, models=["triposplat"])],
    _requirements=lambda inputs, params: reqs_of(pick_first(params)) + [("triposplat", ["triposplat"])],
)


# ------------------------------------------------------------------ 4. stereo (iw3)
DEPTH_MODEL_TO_PREFETCH = {"Any_V2_S": "iw3-any-v2-s", "VDA_S": "iw3-vda-s", "ZoeD_N": "iw3-zoed-n"}


def _stereo_models(params: dict) -> list[str]:
    models = [DEPTH_MODEL_TO_PREFETCH[params["depth_model"]]]
    if params["method"].startswith("row_flow"):
        models.insert(0, "iw3-stereo")
    return models

STEREO = Pipeline(
    workspace='video', task='Convert a 2D video or photo to 3D for VR', keywords=['stereo', 'sbs', 'vr', '3d video', 'iw3', 'depth'],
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
    workspace='reconstruction', task='Capture a moving scene from video in 4D', keywords=['4d', 'dynamic', 'gaussians', 'video'],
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
    workspace='cad', task='Convert a mesh into STEP / STL CAD files', keywords=['step', 'stl', 'cad', 'solid', 'convert'],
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
    workspace='cad', task='Rebuild a scanned part as editable CAD code', keywords=['cadquery', 'parametric', 'reverse engineer', 'cadrille'],
    id="parametric_cad", title="Parametric CAD from image or mesh (cadrille)", group="CAD", icon="code",
    experimental=True,
    description="Writes editable CadQuery Python code (sketches, extrusions, holes) that rebuilds a mechanical part, "
                "plus STEP/STL. From an image, TRELLIS.2 first makes a mesh. Works for simple engineered parts, "
                "not for organic shapes.",
    inputs=[InputSpec("source", "Mesh or image of the part", ["mesh", "image"], help="One mesh or one picture. Several photos or drawings of a part: Text → CAD part reads up to four beside your description.")],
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


def paint_steps(params: dict) -> list[StepSpec]:
    """Colours for a shape-only model, painted by TRELLIS.2 from the same picture."""
    if params.get("texture") != "trellis2":
        return []
    return [StepSpec("texture", "Paint PBR texture (TRELLIS.2)", "trellis2", "trellis2_texture", {}, weight=3, models=_tripo_models_tex())]


PAINT = [
    Param("texture", "Texture", "choice", "none",
          choices=C(("none", "None — geometry only (best for printing/CAD)"), ("trellis2", "PBR texture by TRELLIS.2"))),
    Param("texture_size", "Texture size", "choice", 2048, choices=C((1024, "1024"), (2048, "2048"), (4096, "4096")),
          visible_if={"texture": ["trellis2"]}),
    Param("texture_resolution", "Texturing resolution", "choice", 512, visible_if={"texture": ["trellis2"]},
          choices=C((512, "512 — fits 12–16 GB"), (1024, "1024 — needs ~24 GB"))),
]


def _tripo_build(inputs, params):
    steps = pick_first(params) + [StepSpec("shape", "Generate detailed shape (TripoSG)", "triposg", "triposg_mesh", {}, weight=3,
                                           models=["triposg", "rmbg14"])] + paint_steps(params)
    if params["export_cad"]:
        steps.append(cad_step(params))
    return steps + game_steps(params)


def _tripo_req(inputs, params):
    req = reqs_of(pick_first(params)) + [("triposg", ["triposg", "rmbg14"])] + reqs_of(paint_steps(params))
    if params["export_cad"]:
        req.append(("cad", []))
    return req + game_reqs(params)


IMAGE_TO_MESH_TRIPO = Pipeline(
    workspace='3d', task='Make a detailed 3D shape from one picture', keywords=['triposg', 'mesh', 'print', 'detailed'],
    id="image_to_mesh_tripo", title="Image → detailed mesh (TripoSG, by Tripo)", group="Generate from one image",
    icon="diamond",
    description="Tripo's open-source TripoSG model: crisp, high-detail geometry from one image (8 GB VRAM). "
                "Optionally painted with PBR textures by TRELLIS.2, exported to CAD or packaged for game engines.",
    inputs=[InputSpec("image", "Image", ["image"], help="One object; transparent PNGs skip background removal. This engine works from one picture. Several photos of the same object: Image → 3D, true to the picture (Pixal3D) takes up to four; Capture & Reconstruct → Photos / video → Gaussian splat takes 20 or more.")],
    params=[
        PICK,
        Param("tsg_faces", "Max triangles", "int", 200_000, min=2_000, max=2_000_000, step=2_000),
        *PAINT,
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
    workspace='character', task='Add a skeleton to a character so it can move', keywords=['rig', 'skeleton', 'skin', 'animate', 'unirig'],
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
    workspace='3d', task='Prepare a model for Godot, Unity or Unreal', keywords=['game', 'lod', 'collision', 'godot', 'unity', 'unreal'],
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


# ------------------------------------------------------------------ 11. text -> CAD
def _text_cad_build(inputs, params):
    return enhance_steps("cad", params, "Write a full specification (local AI)") + [
        StepSpec("write", "Write, build and check the CAD program (local AI)", "llm", "text_to_cad", {}, weight=4,
                 models=llm_models(params["model"], "code"))]


def _text_cad_validate(inputs, params):
    refs = inputs.get("references") or []
    if len(refs if isinstance(refs, list) else [refs]) > 4:
        raise StepError("Text → CAD takes up to four reference pictures.")
    if len(str(params.get("prompt") or "").strip()) < 8:
        raise StepError("Describe the part: its shape, main dimensions in millimetres and features such as holes.")


TEXT_TO_CAD = Pipeline(
    workspace="cad", task="Design a mechanical part from a description",
    keywords=["text to cad", "describe", "prompt", "cadquery", "llm", "ai", "design", "part", "bracket"],
    id="text_to_cad", title="Text → CAD part (local AI)", group="CAD", icon="text",
    experimental=True,
    description="Describe a part with its dimensions. A local language model writes an editable CadQuery program; "
                "OpenLift builds it, measures it, compares size, holes and shape with your description, sends what "
                "is wrong back for a fix, and keeps the part that matches best. STEP and STL in millimetres. Best for "
                "engineered parts (plates, brackets, shafts, pulleys, enclosures), not organic shapes.",
    enhance="cad",
    inputs=[InputSpec("references", "Photos or drawings (optional)", ["image"], multiple=True, required=False,
                      help="Up to four photos, sketches or dimensioned drawings of the part. Models that can see (Gemma 4, "
                           "Qwen3.6) read them before writing and compare the finished part with them. Your description "
                           "still decides the sizes.")],
    params=[
        Param("prompt", "Describe the part", "text", "", multiline=True,
              placeholder="e.g. A mounting plate 120 × 80 × 6 mm with a 2 mm chamfer on the outer edges, four 6.5 mm "
                          "holes 10 mm in from each corner and a 40 mm hole in the middle.",
              help="Give the overall shape first, then each feature with its size and position. Millimetres."),
        *enhance_params("a complete specification: every size, position and edge, with the values it had to assume",
                        recommended=True, own_model=True),
        Param("model", "Model", "choice", "auto", choices=LLM_CHOICES,
              help="All run offline. Larger models make clearly better parts: download Qwen3.6 35B in Engines if this "
                   "PC has a 16 GB GPU and 32 GB of RAM."),
        Param("attempts", "Attempts", "int", 4, min=1, max=8,
              help="What fails to build or does not match the description goes back to the model for a fix."),
        Param("verify", "Check the part against the description", "bool", True, advanced=True,
              help="Measures size, holes and round outsides, and lets models with vision look at the part."),
        Param("think", "Let the model reason first", "bool", True, advanced=True,
              help="Slower and more reliable (Gemma 4 and Qwen3.6)."),
        Param("temperature", "Creativity", "float", 0.2, min=0.0, max=1.0, step=0.05, advanced=True,
              help="Low values give steadier, more literal programs."),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
        Param("build_timeout", "Build time limit", "int", 90, min=10, max=600, unit="s", advanced=True),
    ],
    outputs="part.py (CadQuery, editable), part.step, part.stl + the attempts log",
    notes=["Check critical dimensions before manufacturing: the model can misread a description.",
           "‘Match’ in the results says how much of the description was found on the part.",
           "All the models are Apache-2.0; llama.cpp is MIT."],
    _build=_text_cad_build,
    _requirements=lambda inputs, params: [("llm", llm_models(params["model"], "code")), ("cad", [])],
    _validate=_text_cad_validate,
)


# ------------------------------------------------------------------ exhibits and archive
OPT_PRESETS = C(("kiosk", "Kiosk PC (500k triangles, 4K textures)"), ("web", "Web page (250k, 2K, compressed)"),
                ("quest", "Quest / mobile (150k, 2K, compressed)"), ("custom", "Custom"))


def optimise_params(visible: dict | None = None, default: str = "web") -> list[Param]:
    custom = {"preset": ["custom"], **(visible or {})}
    return [
        Param("preset", "Target", "choice", default, choices=OPT_PRESETS, visible_if=visible,
              help="How heavy the result may be. All targets bake the original's detail into a normal map."),
        Param("triangles", "Triangles", "int", 250_000, min=1_000, max=5_000_000, step=1_000, visible_if=custom),
        Param("texture_size", "Texture size", "choice", 2048, choices=C((1024, "1024 px"), (2048, "2048 px"),
                                                                          (4096, "4096 px"), (8192, "8192 px")),
              visible_if=custom),
        Param("image_format", "Texture format", "choice", "jpeg",
              choices=C(("jpeg", "JPEG (works everywhere)"), ("webp", "WebP (smaller; three.js, Blender, Godot)"),
                        ("png", "PNG (lossless, large)")), visible_if=custom),
        Param("draco", "Draco geometry compression", "bool", False, visible_if=custom,
              help="Much smaller files for the web and Quest. Unity needs glTFast; Godot does not read Draco."),
        Param("normal_map", "Bake a normal map", "bool", True, advanced=True, visible_if=visible),
        Param("lods", "Extra levels of detail", "int", 2, min=0, max=2, advanced=True, visible_if=visible,
              help="LOD1 and LOD2 have ¼ and 1/16 of the triangles, with half and quarter-size textures."),
        Param("quality", "JPEG / WebP quality", "int", 88, min=50, max=100, advanced=True, visible_if=visible),
        Param("up_axis", "Up axis", "choice", "keep", advanced=True, visible_if=visible,
              choices=C(("keep", "Keep as it is"), ("z_to_y", "Convert Z-up (photogrammetry, CAD) to glTF Y-up"))),
    ]


SCAN_OPTIMISE = Pipeline(
    workspace="exhibit", task="Make a heavy scan light enough for kiosks, the web and Quest",
    keywords=["optimise", "optimize", "decimate", "normal map", "bake", "lod", "draco", "webp", "photogrammetry",
              "reality capture", "metashape", "quest", "web"],
    id="scan_optimise", title="Scan optimiser (decimate + bake + compress)", group="Exhibits", icon="layers",
    description="Takes a heavy photogrammetry or scan mesh (millions of triangles, big textures) and makes a "
                "real-time version: simplified geometry, a fresh UV atlas, the original's colour and fine detail "
                "baked into textures and a normal map, optional Draco and WebP compression, and two lighter LODs. "
                "Coordinates are kept, so hotspots made on the original still fit.",
    inputs=[InputSpec("mesh", "Scan or model", ["mesh"], help="GLB, OBJ (+MTL and textures), PLY, STL or OFF")],
    params=optimise_params(),
    outputs="<name>_<target>.glb (+ _lod1, _lod2) and optimise_report.json",
    notes=["Baking runs on the CPU: about a minute for a 2K atlas, several for 4K/8K."],
    _build=lambda inputs, params: [StepSpec("optimise", "Simplify, bake and compress", "cad", "scan_optimise", {}, weight=1)],
    _requirements=lambda inputs, params: [("cad", [])],
    _validate=lambda inputs, params: _no_fbx_input(inputs, params),
)


def finish_params(visible: dict | None = None) -> list[Param]:
    return [
        Param("floaters", "Remove floaters", "choice", "normal", visible_if=visible,
              choices=C(("off", "Off"), ("light", "Light"), ("normal", "Normal"), ("strong", "Strong")),
              help="Drops splats and small groups of splats that touch nothing else: haze, specks, bits of sky."),
        Param("remove_plane", "Remove the table / floor", "bool", False, visible_if=visible,
              help="Finds the largest flat surface (turntable, table, floor) and removes it and everything below it."),
        Param("crop", "Crop", "choice", "none", visible_if=visible,
              choices=C(("none", "None"), ("auto", "Automatic (keep the dense core)"), ("sphere", "Sphere around the centre"),
                        ("box", "Box (coordinates)"))),
        Param("crop_radius", "Crop radius", "float", 1.0, min=0.0, max=1e6, step=0.1, unit="units",
              visible_if={**(visible or {}), "crop": ["sphere"]}),
        Param("crop_box", "Crop box (min x,y,z, max x,y,z)", "text", "", visible_if={**(visible or {}), "crop": ["box"]},
              placeholder="-1, -1, -1, 1, 1, 1"),
        Param("min_opacity", "Minimum opacity", "float", 0.02, min=0.0, max=0.5, step=0.01, advanced=True, visible_if=visible),
        Param("giants", "Remove giant splats", "bool", True, advanced=True, visible_if=visible),
        Param("sh_degree", "Colour detail", "choice", "keep", advanced=True, visible_if=visible,
              choices=C(("keep", "Keep (view-dependent shine)"), ("1", "Reduced (smaller)"), ("0", "Base colour only (smallest)"))),
        Param("spz", "Also write a compressed SPZ", "bool", True, advanced=True, visible_if=visible),
    ]


SPLAT_FINISH = Pipeline(
    workspace="exhibit", task="Clean up and compress a Gaussian splat",
    keywords=["splat", "floaters", "crop", "clean", "spz", "compress", "gaussian", "table", "turntable"],
    id="splat_finish", title="Splat finishing (clean, crop, compress)", group="Exhibits", icon="sparkles",
    description="Removes floaters, giant and transparent splats, crops to the object, can remove the table or floor "
                "it stands on, and writes a compressed SPZ about a tenth of the size for the web, Quest and exhibits.",
    inputs=[InputSpec("splat", "Gaussian splat", ["splat"], help="3DGS .ply, .spz or .splat")],
    params=finish_params(),
    outputs="<name>_clean.ply, <name>.spz and finish_report.json",
    _build=lambda inputs, params: [StepSpec("finish", "Clean and compress the splat", "cad", "splat_finish", {}, weight=1)],
    _requirements=lambda inputs, params: [("cad", [])],
)


def _exhibit_kind(inputs: dict) -> str:
    items = _items(inputs, "model")
    return classify(Path(items[0])) if items else "mesh"


def _exhibit_build(inputs: dict, params: dict) -> list[StepSpec]:
    steps = []
    kind = _exhibit_kind(inputs)
    items = _items(inputs, "model")
    moving = kind == "mesh" and bool(items) and glb_animated(Path(items[0]))    # packaged as it is: it plays in a loop
    if params["prepare"] and kind == "mesh" and not moving:
        steps.append(StepSpec("optimise", "Optimise the model", "cad", "scan_optimise", {"lods": 0}, weight=2))
        src = "mesh_path"
    elif params["prepare"] and kind == "splat":
        steps.append(StepSpec("finish", "Clean and compress the splat", "cad", "splat_finish", {"spz": True}, weight=1))
        src = "spz_path"
    else:
        src = ""
    if params.get("narrate", "off") != "off":
        eng = _exhibit_tts(params)
        steps.append(StepSpec("narrate", "Speak the texts", eng, "tts", {"task": "exhibit", "engine": eng},
                              weight=2, models=_tts_models(eng)))
    steps.append(StepSpec("package", "Package the exhibit", "cad", "exhibit_package", {"source_output": src}, weight=1))
    return steps


def _exhibit_tts(params: dict) -> str:
    return "kokoro" if params.get("narrate") == "kokoro" else "parler"


def _exhibit_requirements(inputs: dict, params: dict) -> list:
    req = [("cad", [])]
    if params.get("narrate", "off") != "off":
        eng = _exhibit_tts(params)
        req.append((eng, _tts_models(eng)))
    return req


def _exhibit_validate(inputs: dict, params: dict) -> None:
    items = _items(inputs, "model")
    if items and classify(Path(items[0])) == "mesh":
        _no_fbx_input(inputs, params, "model")


LANG_CHOICES = C(("en", "English"), ("en+hi", "English + हिन्दी"), ("en+kn", "English + ಕನ್ನಡ"),
                 ("en+hi+kn", "English + हिन्दी + ಕನ್ನಡ"), ("hi", "हिन्दी"), ("kn", "ಕನ್ನಡ"))
EXHIBIT_PACKAGE = Pipeline(
    workspace="exhibit", task="Turn a model into a touch-screen, web and Quest exhibit",
    keywords=["exhibit", "kiosk", "touch", "museum", "hotspot", "webxr", "quest", "ar", "vr", "narration",
              "openexhibit", "html"],
    id="exhibit_package", title="Exhibit packager (kiosk · web · Quest)", group="Exhibits", icon="monitor",
    description="Packages a model or splat as an offline exhibit: touch to turn and zoom, hotspots with text and "
                "narration in English, Hindi and Kannada, an attract loop and automatic reset, and WebXR to place "
                "the object at real size on a Meta Quest. One HTML file that opens anywhere, plus a folder for "
                "OpenExhibit Studio and web servers. Add hotspots first in the Viewer (Hotspots button).",
    inputs=[InputSpec("model", "Model or splat", ["mesh", "splat"], help="GLB, OBJ, STL, PLY mesh, or a .ply / .spz splat"),
            InputSpec("audio", "Narration (optional)", ["audio"], multiple=True, required=False,
                      help="name.en.mp3, name.hi.mp3, name.kn.mp3 — the language tag picks the language")],
    params=[
        Param("title_en", "Title (English)", "text", "", placeholder="e.g. Kalaburagi bronze lamp"),
        Param("title_hi", "शीर्षक (हिन्दी)", "text", ""),
        Param("title_kn", "ಶೀರ್ಷಿಕೆ (ಕನ್ನಡ)", "text", ""),
        Param("text_en", "Description (English)", "text", "", multiline=True,
              placeholder="A few sentences visitors read on the info panel."),
        Param("text_hi", "विवरण (हिन्दी)", "text", "", multiline=True),
        Param("text_kn", "ವಿವರಣೆ (ಕನ್ನಡ)", "text", "", multiline=True),
        Param("languages", "Languages", "choice", "en+hi+kn", choices=LANG_CHOICES),
        Param("default_language", "Start in", "choice", "en", choices=C(("en", "English"), ("hi", "हिन्दी"), ("kn", "ಕನ್ನಡ"))),
        Param("credit", "Credit line", "text", "", placeholder="e.g. Visvesvaraya Industrial & Technological Museum"),
        Param("narrate", "Speak the texts", "choice", "off",
              choices=C(("off", "No (use recordings only)"),
                        ("parler", "Indic Parler-TTS: English, Hindi and Kannada (GPU)"),
                        ("kokoro", "Kokoro: English and Hindi (any CPU)")),
              help="Reads the description and every hotspot aloud in each language that has no recording."),
        Param("narrate_voice", "Voice", "choice", "female", choices=C(("female", "Female"), ("male", "Male")),
              visible_if={"narrate": ["parler", "kokoro"]}),
        Param("prepare", "Optimise / clean first", "bool", True,
              help="Meshes go through the Scan optimiser, splats through Splat finishing, before packaging."),
        *[p_ for p_ in optimise_params({"prepare": [True]}, default="kiosk") if p_.id in ("preset", "triangles", "texture_size", "image_format", "draco")],
        Param("idle_seconds", "Reset after (idle)", "int", 90, min=15, max=3600, unit="s",
              help="Without a touch for this long, the exhibit closes panels, stops narration and returns to its start."),
        Param("auto_rotate", "Turn slowly while idle", "bool", True),
        Param("attract", "Show “Touch to explore” while idle", "bool", True),
        Param("xr", "Quest / WebXR", "choice", "ar", choices=C(("ar", "Place in the room (AR passthrough)"),
                                                            ("vr", "VR"), ("off", "Off"))),
        Param("background", "Background", "choice", "#0d1117",
              choices=C(("#0d1117", "Dark"), ("#000000", "Black"), ("#f6f8fa", "Light"), ("#ffffff", "White"))),
        Param("real_mm_per_unit", "Real size: millimetres per model unit", "float", 0.0, min=0.0, max=1e6, step=0.1,
              advanced=True, help="0 = use the scale set in the Viewer (Measure → Set scale). Needed for true-size AR."),
        Param("single_file", "One HTML file", "bool", True, advanced=True),
        Param("single_file_mb", "Largest single file", "int", 200, min=10, max=2000, unit="MB", advanced=True),
        Param("zip", "Also zip the folder", "bool", True, advanced=True),
    ],
    outputs="<title>.html (one file), <title>/ folder (openlift-exhibit/1) and <title>.zip",
    notes=["The HTML file opens offline in any browser and in kiosk mode; WebXR on Quest needs the folder on "
           "https or localhost (see README.txt in the folder)."],
    _build=_exhibit_build,
    _requirements=_exhibit_requirements,
    _validate=_exhibit_validate,
)


ARCHIVE = Pipeline(
    workspace="exhibit", task="Make an archival package with metadata and a digitisation report",
    keywords=["archive", "bagit", "metadata", "paradata", "dublin core", "report", "preservation", "fixity",
              "checksum", "accession"],
    id="archive", title="Archival package (BagIt + report)", group="Exhibits", icon="file",
    description="Collects results into a BagIt package (RFC 8493): glTF and PLY copies of meshes, splats and CAD "
                "files, Dublin Core metadata, paradata recording every processing step, engine version, model "
                "weight and setting, SHA-256 checksums, and a printable digitisation report with views of the object.",
    inputs=[InputSpec("files", "Results to archive", ["any"], multiple=True,
                      help="Meshes, splats, CAD files, images… — from the Library or a job's results")],
    params=[
        Param("title", "Title", "text", "", placeholder="e.g. Bronze Nataraja, 12th century"),
        Param("identifier", "Accession / identifier", "text", "", placeholder="e.g. VITM-2026-0042"),
        Param("description", "Description", "text", "", multiline=True),
        Param("subject", "Subjects (comma separated)", "text", ""),
        Param("creator", "Digitised by", "text", ""),
        Param("institution", "Institution", "text", ""),
        Param("place", "Place", "text", ""),
        Param("date", "Date of the object", "text", "", placeholder="e.g. c. 1150 CE"),
        Param("rights", "Rights statement", "text", "", placeholder="e.g. © Visvesvaraya Industrial & Technological Museum"),
        Param("licence", "Licence", "text", "", placeholder="e.g. CC BY-NC 4.0"),
        Param("include_sources", "Include the capture photos", "bool", False,
              help="Copies the photos or video the result was made from into the package (can be large)."),
        Param("zip", "Also zip the package", "bool", True),
    ],
    outputs="<identifier>/ BagIt folder (data/: model, views, metadata.json, paradata.json, report.html) and .zip",
    _build=lambda inputs, params: [StepSpec("archive", "Build the archival package", "cad", "archive_package", {}, weight=1)],
    _requirements=lambda inputs, params: [("cad", [])],
)


# ------------------------------------------------------------------ graphics
OMNISVG = ["omnisvg-8b", "omnisvg-base"]


def _text_svg_build(inputs: dict, params: dict) -> list[StepSpec]:
    if params["model"] == "omnisvg":
        return enhance_steps("svg", params) + [StepSpec("draw", "Draw the SVG (OmniSVG)", "diffusion", "omnisvg_draw", {}, weight=3,
                                                        models=["safety-check", *OMNISVG])]
    return enhance_steps("svg", params) + [StepSpec("draw", "Draw the SVG", "llm", "text_to_svg", {}, weight=3,
                                                    models=llm_models(params["model"], "code"))]


TEXT_TO_SVG = Pipeline(
    workspace="graphics", task="Draw an editable vector graphic from a description",
    keywords=["svg", "vector", "coreldraw", "corel", "inkscape", "illustrator", "icon", "logo", "sign", "label",
              "diagram", "poster"],
    id="text_to_svg", title="Text → SVG (editable vector)", group="Graphics", icon="text", experimental=True,
    description="Describe a graphic — an icon, a sign, a label, a simple illustration or diagram — and a local "
                "coding model draws it as plain SVG: named groups, real editable text, no effects that "
                "CorelDRAW, Inkscape or Illustrator would drop. Each drawing is checked and repaired automatically.",
    inputs=[],
    params=[
        Param("prompt", "Describe the graphic", "text", "", multiline=True,
              placeholder="e.g. A square icon of a microscope in two blues on a white rounded square, flat style"),
        Param("ratio", "Canvas", "choice", "auto", choices=C(("auto", "Automatic"), ("1:1", "Square 1:1"), ("4:3", "4:3"),
                                                            ("3:4", "3:4 portrait"), ("16:9", "16:9"), ("9:16", "9:16 portrait"),
                                                            ("3:1", "3:1 banner"), ("A4 portrait", "A4 portrait"),
                                                            ("A4 landscape", "A4 landscape"))),
        Param("width_mm", "Print width", "float", 0.0, min=0.0, max=10_000, step=1, unit="mm",
              help="0 = no physical size. With a width and height, CorelDRAW opens it at that size."),
        Param("height_mm", "Print height", "float", 0.0, min=0.0, max=10_000, step=1, unit="mm"),
        *enhance_params("clear drawing instructions with shapes, places and colours", own_model=True),
        Param("model", "Drawn by", "choice", "auto",
              choices=LLM_CHOICES + C(("omnisvg", "OmniSVG 8B: icons and small illustrations as free shapes, no writing"))),
        Param("versions", "Versions", "int", 4, min=1, max=8, visible_if={"model": ["omnisvg"]}),
        Param("attempts", "Attempts", "int", 3, min=1, max=8, advanced=True, visible_if={"model": [c["value"] for c in LLM_CHOICES]}),
        Param("temperature", "Creativity", "float", 0.3, min=0.0, max=1.2, step=0.05, advanced=True,
              visible_if={"model": [c["value"] for c in LLM_CHOICES]}),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
    ],
    outputs="<name>.svg (plain SVG 1.1) + the attempts log",
    notes=["Best for flat graphics: icons, signage, labels, diagrams. For painterly pictures, trace an image with "
           "Image → SVG.", "Text stays text: install the fonts it names (Arial, Noto Sans Devanagari / Kannada) on "
           "the PC that edits it."],
    enhance="svg",
    _build=_text_svg_build, _requirements=lambda inputs, params: reqs_of(_text_svg_build(inputs, params)),
    _validate=lambda inputs, params: _need_prompt(params, 6, "Describe the graphic: what it shows, colours and any text."),
)


def _image_svg_build(inputs: dict, params: dict) -> list[StepSpec]:
    if params["method"] == "redraw":
        return [StepSpec("draw", "Draw it again (OmniSVG)", "diffusion", "omnisvg_draw", {}, weight=3, models=OMNISVG)]
    return [StepSpec("trace", "Trace to SVG", "vector", "image_to_svg", {}, weight=1)]


IMAGE_TO_SVG = Pipeline(
    workspace="graphics", task="Turn a picture into editable vector shapes",
    keywords=["svg", "vector", "trace", "vectorise", "vectorize", "coreldraw", "logo", "scan", "vtracer", "omnisvg", "redraw"],
    id="image_to_svg", title="Image → SVG (trace or redraw)", group="Graphics", icon="wand",
    description="Trace follows logos, scans and drawings exactly (VTracer, any PC). Redraw looks at the picture and draws it again with "
                "a few dozen clean shapes (OmniSVG, GPU), good for icons and simple illustrations. CorelDRAW, Inkscape and Illustrator "
                "open both with every shape editable.",
    inputs=[InputSpec("image", "Pictures", ["image"], multiple=True, help="PNG, JPEG, WebP…")],
    params=[
        Param("method", "How", "choice", "trace",
              choices=C(("trace", "Trace: exact outlines (VTracer)"), ("redraw", "Redraw: few clean shapes (OmniSVG 8B)"))),
        Param("preset", "Style", "choice", "logo", visible_if={"method": ["trace"]},
              choices=C(("logo", "Logo / flat art (few colours)"), ("illustration", "Illustration (more colours)"),
                        ("photo", "Photo (detailed, many shapes)"), ("lineart", "Line art (black and white)"))),
        Param("colors", "Colours (0 = style default)", "int", 0, min=0, max=256, visible_if={"method": ["trace"]}),
        Param("versions", "Versions", "int", 4, min=1, max=8, visible_if={"method": ["redraw"]}, help="The most alike comes first."),
        Param("width_mm", "Print width", "float", 0.0, min=0.0, max=10_000, step=1, unit="mm",
              help="0 = pixel size. With a width, CorelDRAW opens it at that size (height follows the picture)."),
        Param("speckle", "Ignore specks smaller than", "int", 0, min=0, max=128, unit="px", advanced=True, visible_if={"method": ["trace"]},
              help="0 = style default."),
        Param("smooth", "Smooth curves", "bool", True, advanced=True, visible_if={"method": ["trace"]}),
        Param("max_size", "Trace at most", "int", 2000, min=256, max=8000, unit="px", advanced=True, visible_if={"method": ["trace"]}),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True, visible_if={"method": ["redraw"]}),
    ],
    outputs="<name>.svg per picture (Redraw: several versions)",
    notes=["Redraw leaves photos of people alone; Trace works on any picture."],
    _build=_image_svg_build, _requirements=lambda inputs, params: reqs_of(_image_svg_build(inputs, params)),
)


# ------------------------------------------------------------------ audio: songs (ACE-Step 1.5)
# All 50 vocal languages ACE-Step 1.5 lists (acestep/constants.py VALID_LANGUAGES); Indian languages first.
SONG_LANGS = C(("auto", "Automatic"), ("en", "English"), ("hi", "Hindi"), ("ta", "Tamil"), ("te", "Telugu"),
               ("bn", "Bengali"), ("pa", "Punjabi"), ("ur", "Urdu"), ("ne", "Nepali"), ("sa", "Sanskrit"),
               ("ar", "Arabic"), ("az", "Azerbaijani"), ("bg", "Bulgarian"), ("yue", "Cantonese"),
               ("ca", "Catalan"), ("zh", "Chinese (Mandarin)"), ("hr", "Croatian"), ("cs", "Czech"),
               ("da", "Danish"), ("nl", "Dutch"), ("fi", "Finnish"), ("fr", "French"), ("de", "German"),
               ("el", "Greek"), ("ht", "Haitian Creole"), ("he", "Hebrew"), ("hu", "Hungarian"),
               ("is", "Icelandic"), ("id", "Indonesian"), ("it", "Italian"), ("ja", "Japanese"), ("ko", "Korean"),
               ("la", "Latin"), ("lt", "Lithuanian"), ("ms", "Malay"), ("no", "Norwegian"), ("fa", "Persian"),
               ("pl", "Polish"), ("pt", "Portuguese"), ("ro", "Romanian"), ("ru", "Russian"), ("sr", "Serbian"),
               ("sk", "Slovak"), ("es", "Spanish"), ("sw", "Swahili"), ("sv", "Swedish"), ("tl", "Tagalog"),
               ("th", "Thai"), ("tr", "Turkish"), ("uk", "Ukrainian"), ("vi", "Vietnamese"))
LANG_HELP = ("Kannada, Malayalam, Marathi and Gujarati are not in ACE-Step's list: choose Automatic and listen to "
             "the result.")


def song_common(edit: bool = False) -> list[Param]:
    return [
        Param("language", "Vocal language", "choice", "auto", choices=SONG_LANGS, help=LANG_HELP,
              visible_if=None if edit else {"mode": ["describe", "lyrics"]}),
        Param("variants", "Versions", "int", 2, min=1, max=4, help="Made together, to pick the best one."),
        Param("model", "Quality", "choice", "auto",
              choices=C(("auto", "Automatic: the best one downloaded"), ("turbo", "Standard (2B, 8 steps): fast"),
                        ("xl-turbo", "XL turbo (4B, 8 steps): richer sound"),
                        ("xl-sft", "XL SFT (4B, 50 steps): best, several times slower")),
              help="The XL models are extra downloads (about 19 GB each) in Engines → ACE-Step."),
        Param("format", "File", "choice", "wav",
              choices=C(("wav", "WAV 16-bit (for editing)"), ("flac", "FLAC (lossless, smaller)"),
                        ("mp3", "MP3 320 kbps (to share)"))),
        Param("seed", "Seed", "int", -1, min=-1, max=2**31 - 1, advanced=True,
              help="-1 = random. Each version's seed is saved beside it, to make it again."),
        Param("fade_in", "Fade in", "float", 0.0, min=0, max=30, step=0.5, unit="s", advanced=True),
        Param("fade_out", "Fade out", "float", 0.0, min=0, max=30, step=0.5, unit="s", advanced=True,
              help="Handy for music that loops in an exhibit."),
        Param("timings", "Timed lyrics (.lrc)", "bool", True, advanced=True,
              help="Lyric line timings, for karaoke-style display and subtitles."),
    ]


def _song_models(params: dict) -> list[str]:
    return (["acestep-main"] + ([f"acestep-{params['model']}"] if str(params.get("model")).startswith("xl") else [])
            + (["acestep-lm-0.6b"] if params.get("planner") == "small" else [])
            + (["acestep-lm-4b"] if params.get("planner") == "large" else []))


def _song_optional(params: dict) -> list[str]:
    return ["acestep-xl-sft", "acestep-xl-turbo"] if params.get("model") == "auto" else []


def _validate_song(inputs: dict, params: dict) -> None:
    mode = params.get("mode")
    if mode == "describe":
        _need_prompt(params, 10, "Describe the song: what it is about, its mood and style.")
        if params.get("planner") == "off" and not params.get("enhance"):
            raise StepError("A song from a description needs the planner or the prompt enhancer: choose one, or give "
                            "your own lyrics.")
    elif mode == "lyrics":
        if len(str(params.get("lyrics") or "").strip()) < 10:
            raise StepError("Add the lyrics (mark the parts with [Verse], [Chorus]…), or choose another way to make it.")
        _need_prompt(params, 3, "Describe the style: genre, mood, instruments and voice.")
    else:
        _need_prompt(params, 3, "Describe the music: genre, mood and instruments.")


TEXT_TO_SONG = Pipeline(
    workspace="audio", task="Make a song or background music",
    keywords=["music", "song", "suno", "lyrics", "jingle", "soundtrack", "background music", "vocals", "singing",
              "instrumental", "ace-step", "anthem", "lullaby"],
    id="text_to_song", title="Text → Song (ACE-Step 1.5)", group="Audio", icon="music",
    description="Songs with vocals, or instrumentals, made on this PC: describe the song and a local model writes the "
                "lyrics, or give your own lyrics and a style. Several versions to pick from, each with timed lyrics. "
                "ACE-Step 1.5 is MIT-licensed and its makers allow commercial use of the music.",
    inputs=[InputSpec("reference", "Reference track (optional)", ["audio"], required=False,
                      help="Its sound, instruments and mood guide the new song; its melody is not copied"),
            InputSpec("style", "House style (optional)", ["folder"], required=False,
                      help="A style learned with Songs → House style (its folder holds style.json)")],
    enhance="song",
    params=[
        Param("mode", "Make it from", "choice", "describe",
              choices=C(("describe", "A description (a local model writes the lyrics)"),
                        ("lyrics", "My lyrics and a style"), ("instrumental", "A style, instrumental only"))),
        Param("prompt", "Describe the song", "text", "", multiline=True,
              placeholder="e.g. A cheerful Hindi song for children about the planets, with tabla and flute",
              help="From a description: what the song is about, its mood and style. Otherwise the style: genre, mood, "
                   "instruments and voice, e.g. ‘warm acoustic folk, female vocals, fingerpicked guitar’."),
        Param("lyrics", "Lyrics", "text", "", multiline=True, visible_if={"mode": ["lyrics"]},
              placeholder="[Verse]\n…\n[Chorus]\n…",
              help="Mark the parts with [Verse], [Chorus], [Bridge]… Up to about 4,000 characters."),
        *enhance_params("a full song: real lyrics with verses, chorus and bridge, a producer's style note, tempo and key",
                        recommended=True),
        Param("duration", "Length", "int", 0, min=0, max=600, step=5, unit="s",
              help="0 = automatic (from the lyrics). Up to 8 minutes on most GPUs."),
    ] + song_common() + [
        Param("bpm", "Tempo", "int", 0, min=0, max=300, unit="BPM", advanced=True, help="0 = automatic."),
        Param("key", "Key", "text", "", advanced=True, placeholder="e.g. D minor (empty = automatic)"),
        Param("time_signature", "Time signature", "choice", "auto", advanced=True,
              choices=C(("auto", "Automatic"), ("4", "4/4"), ("3", "3/4"), ("6", "6/8"), ("2", "2/4"))),
        Param("planner", "Planner", "choice", "auto", advanced=True,
              choices=C(("auto", "1.7B (comes with the weights)"), ("large", "4B, best (download it in Engines)"),
                        ("small", "0.6B, for 6–12 GB GPUs (download it in Engines)"), ("off", "None (faster)")),
              help="ACE-Step's planner model writes lyrics from a description and chooses tempo, key and structure."),
        Param("creativity", "Planner creativity", "float", 0.85, min=0.0, max=2.0, step=0.05, advanced=True),
        Param("style_strength", "House style strength", "float", 1.0, min=0.0, max=1.0, step=0.05, advanced=True,
              help="With a house style: 1 = full strength; lower it if songs sound overcooked."),
    ],
    outputs="songs/<name>-<n>.wav (or .flac / .mp3) with <name>-<n>.lrc timed lyrics and <name>-<n>.json "
            "(how it was made: style, lyrics, tempo, key, seed)",
    notes=["Check a song does not closely imitate an existing one before you publish it.",
           "Versions are listed with the most clearly sung one first.",
           "Edit a version with Song editing: restyle it, redo a section or extend it."],
    _build=lambda inputs, params: enhance_steps("song", params, "Write the song (local AI)") + [
        StepSpec("compose", "Make the song", "acestep", "song", {"task": "text2music"}, weight=1,
                 models=_song_models(params), optional=_song_optional(params))],
    _requirements=lambda inputs, params: enhance_reqs("song", params) + [("acestep", _song_models(params))],
    _validate=_validate_song,
)


def _validate_song_edit(inputs: dict, params: dict) -> None:
    if params.get("edit") == "repaint" and 0 < float(params.get("end") or 0) <= float(params.get("start") or 0):
        raise StepError("The section's end must be after its start.")


SONG_EDIT = Pipeline(
    workspace="audio", task="Restyle a song, redo a part of it or make it longer",
    keywords=["cover", "remix", "restyle", "repaint", "extend", "song", "music", "longer", "intro", "outro"],
    id="song_edit", title="Song editing (ACE-Step 1.5)", group="Audio", icon="music",
    description="Changes a song with ACE-Step 1.5: a new version in another style (cover), a section redone with new "
                "words or music (repaint), or more music at the end or the start (extend). Songs made with Text → Song "
                "keep their lyrics and exact sound for this.",
    inputs=[InputSpec("song", "Song", ["audio"], help="WAV, FLAC or MP3")],
    params=[
        Param("edit", "Change", "choice", "cover",
              choices=C(("cover", "Restyle the whole song (cover)"), ("repaint", "Redo a section"),
                        ("extend", "Make it longer"))),
        Param("prompt", "Style", "text", "", multiline=True,
              placeholder="e.g. jazz piano trio, brushed drums, warm male vocals",
              help="Empty: the style it was made with (songs from Text → Song)."),
        Param("lyrics", "Lyrics", "text", "", multiline=True, placeholder="[Verse]\n…",
              help="Empty: the lyrics it was made with (songs from Text → Song). For a section, the words of that part."),
        Param("strength", "Keep the original", "float", 0.8, min=0.0, max=1.0, step=0.05,
              visible_if={"edit": ["cover"]},
              help="1 = follow the original's structure and melody closely; 0.2 = loose, mostly the new style."),
        Param("start", "From", "float", 0.0, min=0, max=600, step=0.5, unit="s", visible_if={"edit": ["repaint"]}),
        Param("end", "To", "float", 0.0, min=0, max=600, step=0.5, unit="s", visible_if={"edit": ["repaint"]},
              help="0 = the end of the song."),
        Param("extend_seconds", "Add", "int", 30, min=5, max=240, step=5, unit="s", visible_if={"edit": ["extend"]}),
        Param("extend_at", "Where", "choice", "end", choices=C(("end", "At the end"), ("start", "At the start")),
              visible_if={"edit": ["extend"]}),
    ] + song_common(edit=True),
    outputs="songs/<name>-<n>.wav (or .flac / .mp3), with timed lyrics and how it was made",
    _build=lambda inputs, params: [StepSpec("edit", "Change the song", "acestep", "song", {"task": params["edit"]},
                                            weight=1, models=_song_models(params), optional=_song_optional(params))],
    _requirements=lambda inputs, params: [("acestep", _song_models(params))],
    _validate=_validate_song_edit,
)

def _need_prompt(params: dict, n: int, msg: str) -> None:
    if len(str(params.get("prompt") or "").strip()) < n:
        raise StepError(msg)



# ------------------------------------------------------------------ audio suite (2.2)
LOUDNESS = C(("kiosk", "Kiosk & web: −16 LUFS"), ("gallery", "Shared gallery, background loops: −20 LUFS"),
             ("broadcast", "Broadcast / projection (EBU R128): −23 LUFS"), ("streaming", "YouTube & streaming: −14 LUFS"),
             ("custom", "Custom"))
AUDIO_FORMATS = C(("wav", "WAV 24-bit"), ("flac", "FLAC (lossless)"), ("mp3", "MP3 320 kb/s"), ("ogg", "Ogg Vorbis"),
                  ("opus", "Opus"), ("m4a", "AAC (.m4a)"))


def loudness_params(default: str = "kiosk") -> list[Param]:
    return [
        Param("preset", "Loudness", "choice", default, choices=LOUDNESS,
              help="Integrated loudness (ITU-R BS.1770 / EBU R128). Files at the same loudness play at the same "
                   "volume, so visitors never reach for the volume control between exhibits."),
        Param("target_lufs", "Target", "float", -16.0, min=-36, max=-8, step=0.5, unit="LUFS",
              visible_if={"preset": ["custom"]}),
        Param("true_peak", "Peak ceiling", "float", -1.0, min=-6, max=0, step=0.1, unit="dBTP", advanced=True,
              help="No peak goes above this, measured between samples too (true peak); a look-ahead limiter "
                   "catches the few that would."),
    ]


AUDIO_FINISH = Pipeline(
    workspace="audio", task="Make sound kiosk-ready: same loudness everywhere, seamless loops",
    keywords=["loudness", "lufs", "normalise", "normalize", "ebu r128", "volume", "loop", "seamless", "fade",
              "kiosk", "convert", "mp3", "wav", "trim", "silence", "peak", "limiter"],
    id="audio_finish", title="Kiosk-ready audio (loudness · loops)", group="Audio", icon="sliders",
    description="Brings every file to the same loudness with safe peaks, trims silence, adds fades or makes a "
                "seamless loop, and writes one format and sample rate. For a whole gallery at once: songs, "
                "narrations, sound effects, and the sound of videos (the picture is copied untouched). A loudness "
                "report lists every file before and after.",
    inputs=[InputSpec("audio", "Audio or video files", ["audio", "video"], multiple=True,
                      help="WAV, FLAC, MP3, OGG, M4A, Opus — or videos, whose sound is finished")],
    params=loudness_params() + [
        Param("trim", "Trim silence at the ends", "bool", True),
        Param("loop", "Make a seamless loop", "bool", False,
              help="The end is blended into the start, so it plays on repeat without a click or a gap."),
        Param("loop_crossfade", "Loop blend", "float", 2.0, min=0.05, max=20, step=0.05, unit="s",
              visible_if={"loop": [True]}),
        Param("fade_in", "Fade in", "float", 0.0, min=0, max=30, step=0.1, unit="s", visible_if={"loop": [False]}),
        Param("fade_out", "Fade out", "float", 0.0, min=0, max=30, step=0.1, unit="s", visible_if={"loop": [False]}),
        Param("format", "File", "choice", "wav", choices=AUDIO_FORMATS),
        Param("channels", "Channels", "choice", "keep", advanced=True,
              choices=C(("keep", "As they are"), ("stereo", "Stereo"), ("mono", "Mono (one speaker)"))),
        Param("sample_rate", "Sample rate", "choice", "keep", advanced=True,
              choices=C(("keep", "As it is"), ("48000", "48 kHz (video, most players)"), ("44100", "44.1 kHz (CD, music)"))),
        Param("video_sound", "Videos: put the finished sound back on the picture", "bool", True, advanced=True,
              help="Videos are not trimmed or looped, so the sound stays in step with the picture."),
    ],
    outputs="audio/<name>.<format> for each file, videos/<name>.mp4 for videos, loudness-report.csv",
    notes=["Runs on the CPU: about a second per minute of audio."],
    _build=lambda inputs, params: [StepSpec("finish", "Level and finish the audio", "audiotools", "audio_finish", {}, weight=1)],
    _requirements=lambda inputs, params: [("audiotools", [])],
)

AUDIO_MIX = Pipeline(
    workspace="audio", task="Put a narration over music (the music dips while the voice speaks), or onto a video",
    keywords=["mix", "duck", "ducking", "voice over", "voiceover", "narration", "music bed", "background music",
              "dub", "video", "soundtrack", "commentary"],
    id="audio_mix", title="Narration + music mix (auto-ducking)", group="Audio", icon="layers",
    description="Mixes a narration with a music bed: the music plays at a set level, dips automatically while the "
                "voice speaks and comes back in the pauses, with an intro and a fading outro. Give a video too and "
                "the mix becomes its soundtrack. The result is levelled for kiosks.",
    inputs=[InputSpec("voice", "Narration", ["audio", "video"], help="A recorded or generated voice"),
            InputSpec("music", "Music bed (optional)", ["audio"], required=False,
                      help="Looped with crossfades if it is shorter than the narration"),
            InputSpec("video", "Video (optional)", ["video"], required=False,
                      help="The mix becomes this video's soundtrack; the picture is copied untouched")],
    params=[
        Param("intro", "Music before the voice", "float", 2.0, min=0, max=60, step=0.5, unit="s"),
        Param("outro", "Music after the voice", "float", 3.0, min=0, max=60, step=0.5, unit="s"),
        Param("voice_start", "With a video: voice starts at", "float", 2.0, min=0, max=3600, step=0.1, unit="s"),
        Param("music_level", "Music between sentences", "float", -6.0, min=-30, max=6, step=0.5, unit="LU",
              help="Music loudness relative to the voice when nobody speaks."),
        Param("duck_depth", "Dip under the voice", "float", 12.0, min=0, max=36, step=1, unit="dB"),
        Param("duck_attack", "Dip speed", "float", 0.15, min=0.01, max=2, step=0.01, unit="s", advanced=True),
        Param("duck_release", "Return speed", "float", 0.6, min=0.05, max=5, step=0.05, unit="s", advanced=True),
        Param("fade_out", "Music fade-out", "float", 3.0, min=0, max=30, step=0.5, unit="s", advanced=True),
        Param("loop_music", "Loop short music", "bool", True, advanced=True),
        Param("video_sound", "The video's own sound", "choice", "replace", advanced=True,
              choices=C(("replace", "Replace it"), ("keep", "Keep it underneath (−12 dB)"))),
    ] + loudness_params() + [Param("format", "File", "choice", "wav", choices=AUDIO_FORMATS)],
    outputs="audio/<voice>-mix.<format>, and videos/<video>-narrated.mp4 with a video",
    _validate=lambda inputs, params: _validate_mix(inputs),
    _build=lambda inputs, params: [StepSpec("mix", "Mix the narration", "audiotools", "audio_mix", {}, weight=1)],
    _requirements=lambda inputs, params: [("audiotools", [])],
)

def _validate_mix(inputs: dict) -> None:
    if not (_items(inputs, "music") or _items(inputs, "video")):
        raise StepError("Add a music bed, a video, or both.")


THEMES = C(("dark", "Dark"), ("indigo", "Indigo night"), ("sunset", "Sunset"), ("light", "Light"))
LYRIC_VIDEO = Pipeline(
    workspace="audio", task="Make a lyric video (karaoke-style) from a song",
    keywords=["lyric video", "karaoke", "lyrics", "video", "youtube", "lrc", "sing along", "subtitles", "music video",
              "visualiser", "visualizer"],
    id="lyric_video", title="Song → Lyric video", group="Audio", icon="film",
    description="A video of the song with its lyrics: the line being sung, large, filling in word by word as it "
                "is sung, the lines before and after, a title, a music visualiser and a progress bar — over a "
                "colour theme, a blurred picture or a looping video. Hindi, Kannada, Tamil, Telugu, Malayalam, "
                "Bengali, Gujarati, Punjabi and Odia lyrics are drawn with proper fonts.",
    inputs=[InputSpec("song", "Song", ["audio"], help="Songs from Text → Song bring their timed lyrics"),
            InputSpec("lyrics", "Timed lyrics (optional)", ["subtitles"], required=False,
                      help=".lrc, .srt or .vtt. Empty: the file of the same name next to the song"),
            InputSpec("background", "Background (optional)", ["image", "video"], required=False,
                      help="A picture (blurred and darkened) or a video (looped)")],
    params=[
        Param("size", "Size", "choice", "1920x1080",
              choices=C(("1920x1080", "1920×1080 (YouTube, screens)"), ("1280x720", "1280×720 (smaller, faster)"),
                        ("1080x1920", "1080×1920 portrait (phones, Reels, Shorts)"), ("1080x1080", "1080×1080 square"),
                        ("3840x2160", "3840×2160 (4K, slow on the CPU)"))),
        Param("theme", "Look", "choice", "dark", choices=THEMES),
        Param("title", "Title", "text", "", placeholder="Empty: the song's name"),
        Param("subtitle", "Second line", "text", "", placeholder="e.g. Visvesvaraya Industrial & Technological Museum"),
        Param("visualiser", "Music visualiser", "bool", True),
        Param("progress_bar", "Progress bar", "bool", True),
        Param("font_scale", "Text size", "float", 1.0, min=0.5, max=2.0, step=0.05, advanced=True),
        Param("fps", "Frame rate", "choice", 30, advanced=True, choices=C((25, "25"), (30, "30"), (60, "60"))),
    ],
    outputs="videos/<song>-lyrics.mp4 (H.264 + AAC)",
    notes=["Runs on the CPU: about a fifth of the song's length at 720p, about half at 1080p."],
    _build=lambda inputs, params: [StepSpec("render", "Render the lyric video", "audiotools", "lyric_video",
                                            {"mode": "lyrics", "media_key": "song"}, weight=1)],
    _requirements=lambda inputs, params: [("audiotools", [])],
    _validate=lambda inputs, params: _need_timed_text(inputs),
)


def _need_timed_text(inputs: dict) -> None:
    if _items(inputs, "lyrics"):
        return
    for s in _items(inputs, "song"):
        if not any(Path(s).with_suffix(e).is_file() for e in SUBTITLE_EXT):
            raise StepError(f"{Path(s).name} has no timed lyrics beside it: add an .lrc, .srt or .vtt file "
                            "(Speech → Subtitles can make one from the song).")


# Narration: Kokoro (fast, CPU; English, Hindi and 7 more) and Indic Parler-TTS (21 Indian languages, GPU)
KOKORO_LANGS = {"en", "en-gb", "hi", "es", "fr", "it", "pt", "ja", "zh"}
PARLER_LANGS = {"en", "hi", "kn", "ta", "te", "ml", "mr", "bn", "gu", "or", "as", "ur", "ne", "sa", "kok", "mai",
                "doi", "brx", "mni", "sat", "sd"}
TTS_LANGS = C(("en", "English (Indian or American)"), ("hi", "Hindi · हिन्दी"), ("kn", "Kannada · ಕನ್ನಡ"),
              ("ta", "Tamil · தமிழ்"), ("te", "Telugu · తెలుగు"), ("ml", "Malayalam · മലയാളം"), ("mr", "Marathi · मराठी"),
              ("bn", "Bengali · বাংলা"), ("gu", "Gujarati · ગુજરાતી"), ("or", "Odia · ଓଡ଼ିଆ"), ("as", "Assamese · অসমীয়া"),
              ("ur", "Urdu · اردو"), ("ne", "Nepali · नेपाली"), ("sa", "Sanskrit · संस्कृतम्"), ("kok", "Konkani · कोंकणी"),
              ("mai", "Maithili · मैथिली"), ("doi", "Dogri · डोगरी"), ("brx", "Bodo · बड़ो"), ("mni", "Manipuri · মৈতৈলোন্"),
              ("sat", "Santali · ᱥᱟᱱᱛᱟᱲᱤ"), ("sd", "Sindhi · سنڌي"), ("en-gb", "English (British)"),
              ("es", "Spanish"), ("fr", "French"), ("it", "Italian"), ("pt", "Portuguese (Brazil)"),
              ("ja", "Japanese"), ("zh", "Mandarin Chinese"))


# Cloned voices (My voices): Chatterbox Multilingual V3 and IndicF5
CHATTERBOX_LANGS = {"ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
                    "pl", "pt", "ru", "sv", "sw", "tr", "zh"}
INDICF5_LANGS = {"as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}
CLONE_LANGS = CHATTERBOX_LANGS | INDICF5_LANGS


def clone_engine(params: dict, lang: str | None = None) -> str:
    """chatterbox or indicf5 for a cloned voice in this language ('auto': Chatterbox where it speaks the
    language, IndicF5 for the Indian languages only it speaks)."""
    lang = lang or params.get("language", "en")
    pick = params.get("clone_engine", "auto")
    if pick == "indicf5" and lang in INDICF5_LANGS:
        return "indicf5"
    if pick == "chatterbox" and lang in CHATTERBOX_LANGS:
        return "chatterbox"
    return "chatterbox" if lang in CHATTERBOX_LANGS else "indicf5"


def tts_engine(params: dict, lang: str | None = None) -> str:
    """kokoro or parler for this language and choice ('auto': Kokoro where it speaks the language well —
    English with an American or British voice and the non-Indian languages — Indic Parler-TTS for Indian
    languages and Indian English); chatterbox or indicf5 for a cloned voice ('clone')."""
    lang = lang or params.get("language", "en")
    choice = params.get("engine", "auto")
    if choice == "clone":
        return clone_engine(params, lang)
    if choice == "kokoro" and lang in KOKORO_LANGS:
        return "kokoro"
    if choice == "parler" and lang in PARLER_LANGS:
        return "parler"
    if lang in KOKORO_LANGS - PARLER_LANGS:
        return "kokoro"
    if lang in PARLER_LANGS - KOKORO_LANGS:
        return "parler"
    return "kokoro" if choice == "kokoro" or (lang == "en" and params.get("accent", "indian") == "american") else "parler"


def _tts_models(engine: str) -> list[str]:
    return {"kokoro": ["kokoro-v1.0", "kokoro-voices-v1.0"], "chatterbox": ["chatterbox-multilingual"],
            "indicf5": ["indicf5", "vocos-mel-24khz"]}.get(engine, ["indic-parler-tts", "flan-t5-large-tokenizer"])


def _validate_tts(inputs: dict, params: dict) -> None:
    _need_prompt(params, 2, "Write the narration.")
    lang, choice = params.get("language", "en"), params.get("engine", "auto")
    if choice == "kokoro" and lang not in KOKORO_LANGS:
        raise StepError("Kokoro speaks English, Hindi, Spanish, French, Italian, Portuguese, Japanese and Mandarin. "
                        "Choose Indic Parler-TTS (or Automatic) for this language.")
    if choice == "parler" and lang not in PARLER_LANGS:
        raise StepError("Indic Parler-TTS speaks English and 20 Indian languages. Choose Kokoro (or Automatic) "
                        "for this language.")
    if choice == "clone":
        if not str(params.get("voice_id") or "").strip():
            raise StepError("Choose one of My voices (Audio → Clone a voice makes one from a short recording).")
        if lang not in CLONE_LANGS:
            raise StepError("Cloned voices speak 23 languages with Chatterbox and 11 Indian languages with IndicF5, "
                            "not this one. Choose a built-in voice for it.")


TEXT_TO_SPEECH = Pipeline(
    workspace="audio", task="Turn a script into narration (English, Hindi, Kannada and more)",
    keywords=["tts", "text to speech", "voice", "narration", "voiceover", "speak", "read aloud", "audio guide",
              "kannada", "hindi", "tamil", "telugu", "accessibility", "kokoro", "parler", "my voice", "cloned voice",
              "voice clone", "chatterbox", "indicf5", "elevenlabs"],
    id="text_to_speech", title="Text → Narration (Kokoro · Indic Parler-TTS)", group="Audio", icon="mic",
    description="Reads a script aloud with a natural voice, on this PC. Kokoro speaks English, Hindi and seven "
                "more languages and runs on any CPU; Indic Parler-TTS (AI4Bharat) speaks English and 20 Indian "
                "languages — Kannada, Tamil, Telugu, Malayalam, Marathi, Bengali, Gujarati, Odia and more — in "
                "named Indian voices. Or read it in one of My voices, cloned from a short recording. Captions (SRT, "
                "WebVTT) with the timing of every sentence come with it.",
    inputs=[],
    params=[
        Param("prompt", "Narration", "text", "", multiline=True,
              placeholder="e.g. Welcome to the Visvesvaraya Industrial and Technological Museum. This engine…",
              help="Sentences and paragraphs as they should be read. Write numbers and abbreviations the way they "
                   "are spoken (‘nineteen sixty-two’, ‘doctor’)."),
        Param("language", "Language", "choice", "en", choices=TTS_LANGS),
        Param("engine", "Engine", "choice", "auto",
              choices=C(("auto", "Automatic (by language)"), ("parler", "Indic Parler-TTS (Indian voices, GPU)"),
                        ("kokoro", "Kokoro (fast, any CPU)"), ("clone", "My voice (cloned)"))),
        Param("voice_id", "My voice", "voice", "", visible_if={"engine": ["clone"]},
              help="A voice cloned with Audio → Clone a voice. Chatterbox speaks it in 23 languages, IndicF5 in 11 "
                   "Indian languages; the files say whose voice it is and carry an inaudible watermark."),
        Param("clone_engine", "Cloned-voice engine", "choice", "auto", visible_if={"engine": ["clone"]}, advanced=True,
              choices=C(("auto", "Automatic (Chatterbox; IndicF5 for the Indian languages only it speaks)"),
                        ("chatterbox", "Chatterbox (23 languages)"), ("indicf5", "IndicF5 (11 Indian languages)"))),
        Param("voice", "Voice", "choice", "female", choices=C(("female", "Female"), ("male", "Male")),
              visible_if={"engine": ["auto", "parler", "kokoro"]}),
        Param("accent", "English accent", "choice", "indian", visible_if={"language": ["en"], "engine": ["auto", "parler", "kokoro"]},
              choices=C(("indian", "Indian (Indic Parler-TTS)"), ("american", "American (Kokoro)"))),
        Param("tone", "Delivery", "choice", "warm",
              choices=C(("warm", "Warm, friendly"), ("calm", "Calm, unhurried"), ("lively", "Lively, expressive"),
                        ("formal", "Clear, formal")),
              help="Indic Parler-TTS follows this; Kokoro's voices have their own fixed character."),
        Param("speed", "Speed", "float", 1.0, min=0.6, max=1.5, step=0.05, unit="×"),
        Param("pause", "Pause between sentences", "float", 0.35, min=0, max=3, step=0.05, unit="s", advanced=True),
        Param("name", "File name", "text", "narration", advanced=True,
              help="Files are named <name>.<language>, e.g. narration.hi.wav — the Exhibit packager picks the "
                   "language from that."),
        Param("format", "File", "choice", "wav", choices=AUDIO_FORMATS),
        Param("kiosk", "Kiosk-ready loudness (−16 LUFS)", "bool", True, advanced=True),
        Param("seed", "Seed", "int", 0, min=0, max=2**31 - 1, advanced=True,
              help="Indic Parler-TTS: the same seed gives the same reading."),
    ],
    outputs="speech/<name>.<language>.<format> with .srt, .vtt and .lrc captions (one cue per sentence) and the script",
    notes=["Indic Parler-TTS's weights are gated: accept AI4Bharat's terms on Hugging Face and add a token in "
           "Settings before downloading them."],
    _validate=_validate_tts,
    _build=lambda inputs, params: [StepSpec("speak", "Speak the narration", tts_engine(params), "tts",
                                            {"task": "narration", "engine": tts_engine(params)}, weight=1,
                                            models=_tts_models(tts_engine(params)))],
    _requirements=lambda inputs, params: [(tts_engine(params), _tts_models(tts_engine(params)))],
)

WHISPER_LANGS = C(("auto", "Detect automatically"), ("en", "English"), ("hi", "Hindi"), ("kn", "Kannada"), ("ta", "Tamil"),
                  ("te", "Telugu"), ("ml", "Malayalam"), ("mr", "Marathi"), ("bn", "Bengali"), ("gu", "Gujarati"),
                  ("pa", "Punjabi"), ("ur", "Urdu"), ("ne", "Nepali"), ("as", "Assamese"), ("or", "Odia"), ("sa", "Sanskrit"),
                  ("fr", "French"), ("de", "German"), ("es", "Spanish"), ("it", "Italian"), ("pt", "Portuguese"),
                  ("ru", "Russian"), ("ar", "Arabic"), ("ja", "Japanese"), ("zh", "Chinese"), ("ko", "Korean"))
WHISPER_MODELS = {"turbo": "whisper-large-v3-turbo", "large-v3": "whisper-large-v3", "small": "whisper-small"}


def _whisper_model(params: dict) -> str:
    m = params.get("model", "turbo")
    if params.get("task") == "translate" and m == "turbo":
        m = "large-v3"  # the turbo model was trained without translation
    return WHISPER_MODELS[m]


def _transcribe_build(inputs: dict, params: dict) -> list[StepSpec]:
    steps = [StepSpec("transcribe", "Write down what is said", "whisper", "transcribe", {}, weight=3,
                      models=[_whisper_model(params)])]
    if params.get("burn_in") and any(classify(Path(m)) == "video" for m in _items(inputs, "media")):
        steps.append(StepSpec("captions", "Put the captions on the video", "audiotools", "lyric_video",
                              {"mode": "captions", "media_key": "media", "source_output": "subtitle_map"}, weight=1))
    return steps


TRANSCRIBE = Pipeline(
    workspace="audio", task="Make subtitles and a transcript from speech, or timed lyrics from a song",
    keywords=["subtitles", "captions", "srt", "vtt", "transcript", "transcribe", "whisper", "speech to text",
              "translate", "accessibility", "lrc", "lyrics", "interview", "oral history"],
    id="transcribe", title="Speech → Subtitles (Whisper)", group="Audio", icon="text",
    description="Writes down what is said in audio or video — talks, interviews, oral histories, films, songs — "
                "as subtitles (SRT, WebVTT), a transcript and timed lyrics (LRC, word by word), in the language "
                "spoken or translated into English. Optionally burns the captions into a copy of the video.",
    inputs=[InputSpec("media", "Audio or video", ["audio", "video"], multiple=True)],
    params=[
        Param("language", "Language spoken", "choice", "auto", choices=WHISPER_LANGS,
              help="Choosing it is more reliable than detection for short clips and Indian languages."),
        Param("task", "Write", "choice", "transcribe",
              choices=C(("transcribe", "What is said, in its language"), ("translate", "An English translation"))),
        Param("model", "Model", "choice", "turbo",
              choices=C(("turbo", "large-v3 turbo: fast and accurate (1.6 GB)"),
                        ("large-v3", "large-v3: most accurate, slower (3.1 GB)"),
                        ("small", "small: light, for PCs without a GPU (0.5 GB)"))),
        Param("prompt", "Names and terms", "text", "", placeholder="e.g. Visvesvaraya, Kalaburagi, Chola, Bidriware",
              help="Spellings Whisper should prefer for names, places and technical words."),
        Param("max_chars", "Subtitle line length", "int", 42, min=20, max=90, unit="characters", advanced=True),
        Param("words", "Word timing", "bool", True, advanced=True,
              help="Times every word: karaoke-style lyric videos and tighter subtitles."),
        Param("vad", "Skip silence and music", "bool", True, advanced=True,
              help="Leaves out stretches without speech; turn off for songs."),
        Param("burn_in", "Also put the captions on the video", "bool", False,
              help="A copy of each video with the subtitles in the picture (for screens without subtitle support)."),
    ],
    outputs="subtitles/<name>.srt, .vtt, .lrc, .txt and .json (words), and videos/<name>-captioned.mp4",
    notes=["Accuracy for Kannada, Malayalam, Odia and Assamese is lower than for English and Hindi: check the "
           "subtitles before using them."],
    _build=_transcribe_build,
    _requirements=lambda inputs, params: [("whisper", [_whisper_model(params)])]
    + ([("audiotools", [])] if params.get("burn_in") else []),
)

STEM_MODELS = {"htdemucs": "htdemucs", "htdemucs_ft": "htdemucs-ft", "htdemucs_6s": "htdemucs-6s"}
STEMS = Pipeline(
    workspace="audio", task="Split a song into vocals, drums, bass and the rest (karaoke, remixes)",
    keywords=["stems", "separate", "separation", "vocals", "karaoke", "instrumental", "acapella", "remove vocals",
              "drums", "bass", "demucs", "remix", "split"],
    id="stems", title="Song → Stems (Demucs)", group="Audio", icon="layers",
    description="Separates a recording into its parts — vocals, drums, bass and everything else (or six parts "
                "with guitar and piano) — plus an instrumental without the voice, for karaoke, remixes, "
                "rebalancing an old recording, or a song's voice over new music.",
    inputs=[InputSpec("song", "Songs or videos", ["audio", "video"], multiple=True)],
    params=[
        Param("model", "Model", "choice", "htdemucs",
              choices=C(("htdemucs", "Hybrid Transformer Demucs: vocals, drums, bass, other"),
                        ("htdemucs_ft", "Fine-tuned: a little cleaner, four times slower"),
                        ("htdemucs_6s", "Six parts: + guitar and piano"))),
        Param("format", "File", "choice", "wav", choices=AUDIO_FORMATS),
        Param("shifts", "Passes", "int", 1, min=1, max=10, advanced=True,
              help="Averages several slightly shifted passes: cleaner, but each one adds the full time again."),
        Param("overlap", "Overlap", "float", 0.25, min=0.05, max=0.75, step=0.05, advanced=True),
    ],
    outputs="stems/<song>/vocals, drums, bass, other (guitar, piano) and instrumental.<format>",
    _build=lambda inputs, params: [StepSpec("separate", "Separate the parts", "demucs", "stems", {}, weight=1,
                                            models=[STEM_MODELS[params.get("model", "htdemucs")]])],
    _requirements=lambda inputs, params: [("demucs", [STEM_MODELS[params.get("model", "htdemucs")]])],
)


def _validate_learn_style(inputs: dict, params: dict) -> None:
    n = len(_items(inputs, "songs"))
    if n < 2:
        raise StepError("Add at least 2 songs (8–20 that share the style work best).")
    if len(str(params.get("name") or "").strip()) < 2:
        raise StepError("Give the style a name.")


LEARN_STYLE = Pipeline(
    workspace="audio", task="Teach Text → Song a house style from your own songs",
    keywords=["lora", "lokr", "train", "fine-tune", "style", "house style", "brand", "jingle", "voice", "ace-step"],
    id="learn_style", title="Songs → House style (ACE-Step LoRA)", group="Audio", icon="wand", experimental=True,
    description="Learns the sound of a set of songs — a museum's jingles, a composer's style, a choir — as a small "
                "add-on for ACE-Step, so Text → Song can make new songs in that style. Uses each song's lyrics and "
                "description when it has them (songs from Text → Song do). Use only music you own or may use.",
    inputs=[InputSpec("songs", "Songs in the style", ["audio"], multiple=True,
                      help="8–20 songs work best; lyrics are read from a .lrc or .txt file of the same name")],
    params=[
        Param("name", "Style name", "text", "", placeholder="e.g. VITM jingles",
              help="Also the trigger word added to Text → Song's description when the style is used."),
        Param("prompt", "What the songs share", "text", "", multiline=True,
              placeholder="e.g. bright children's songs with tabla, flute and a female choir",
              help="Used for songs that have no description of their own."),
        Param("adapter", "Method", "choice", "lokr",
              choices=C(("lokr", "LoKr: fast (minutes)"), ("lora", "LoRA: classic, slower (an hour or more)"))),
        Param("epochs", "Training length", "int", 0, min=0, max=5000, step=50, unit="epochs",
              help="0 = automatic: 500 for LoKr; for LoRA, 800 with up to 20 songs, 500 with more."),
        Param("max_seconds", "Use the first", "int", 120, min=30, max=240, step=10, unit="s", advanced=True,
              help="Of each song; longer needs more GPU memory (16 GB handles about 2–3 minutes)."),
        Param("instrumental", "The songs are instrumental", "bool", False),
        Param("test_song", "Make a test song afterwards", "bool", True),
    ],
    outputs="styles/<name>/ (the learned style, for Text → Song's ‘House style’) and a test song",
    notes=["Needs an NVIDIA GPU with 16 GB or more.", "Training is experimental: listen to the test song and "
           "lower the style strength in Text → Song if it sounds overcooked."],
    _validate=_validate_learn_style,
    _build=lambda inputs, params: [StepSpec("train", "Learn the style", "acestep", "learn_style", {}, weight=8,
                                            models=["acestep-main"])]
    + ([StepSpec("try", "Make a test song in the style", "acestep", "song",
                 {"task": "text2music", "mode": "instrumental" if params.get("instrumental") else "describe",
                  "style_output": "style_dir", "duration": 45, "variants": 1}, weight=2, models=["acestep-main"])]
       if params.get("test_song") else []),
    _requirements=lambda inputs, params: [("acestep", ["acestep-main"])],
)

MMAUDIO_MODELS = ["mmaudio-large-44k-v2", "mmaudio-vae-44k", "mmaudio-synchformer", "dfn5b-clip", "bigvgan-v2-44k"]


def _validate_sfx(inputs: dict, params: dict) -> None:
    if not _items(inputs, "video"):
        _need_prompt(params, 3, "Describe the sound, or add a video to make its sound.")


SOUND_EFFECTS = Pipeline(
    workspace="audio", task="Make sound effects from a description, or a soundtrack for a silent video",
    keywords=["sound effects", "sfx", "foley", "ambience", "ambient", "video to audio", "soundtrack", "silent film",
              "4d", "rain", "thunder", "footsteps", "mmaudio"],
    id="sound_effects", title="Text / Video → Sound effects (MMAudio)", group="Audio", icon="sparkles",
    description="Sound effects and ambiences from a description (rain on a tin roof, a steam engine starting), or "
                "the sound of a silent video — footsteps, machines, water, crowds — in time with the picture, for "
                "generated clips, archive films and 4D theatre shows. Long videos are scored in overlapping "
                "pieces joined with crossfades.",
    inputs=[InputSpec("video", "Silent video (optional)", ["video"], required=False,
                      help="The sound is made to match what happens in it")],
    params=[
        Param("prompt", "Describe the sound", "text", "", multiline=True,
              placeholder="e.g. heavy rain on a tin roof, distant thunder",
              help="With a video it is optional: a hint about what should be heard."),
        Param("negative", "Avoid", "text", "music, speech", advanced=True),
        Param("duration", "Length", "float", 8.0, min=1, max=60, step=0.5, unit="s",
              help="Without a video. The model is trained on 8-second clips: longer ones are made in pieces."),
        Param("variants", "Versions", "int", 2, min=1, max=4),
        Param("loop", "Make it a seamless loop", "bool", False, help="For ambiences that play on repeat."),
        Param("video_sound", "The video's own sound", "choice", "replace",
              choices=C(("replace", "Replace it"), ("mix", "Mix the new sound under it"))),
        Param("format", "File", "choice", "wav", choices=AUDIO_FORMATS),
        Param("steps", "Steps", "int", 25, min=10, max=100, advanced=True),
        Param("cfg", "Follow the description", "float", 4.5, min=1, max=10, step=0.5, advanced=True),
        Param("seed", "Seed", "int", -1, min=-1, max=2**31 - 1, advanced=True),
    ],
    outputs="sounds/<name>-<n>.<format>, and videos/<video>-sound-<n>.mp4 with a video",
    notes=["MMAudio's weights are licensed CC BY-NC 4.0: for non-commercial use such as museum exhibits and "
           "education; not for sale or paid work."],
    _validate=_validate_sfx,
    _build=lambda inputs, params: [StepSpec("sound", "Make the sound", "mmaudio", "sound_effects", {}, weight=1,
                                            models=MMAUDIO_MODELS)],
    _requirements=lambda inputs, params: [("mmaudio", MMAUDIO_MODELS)],
)


def _validate_clone(inputs: dict, params: dict) -> None:
    if not _items(inputs, "recording"):
        raise StepError("Add a recording of the voice: 10–60 seconds of one person speaking clearly.")
    if len(str(params.get("name") or "").strip()) < 2:
        raise StepError("Give the voice a name (e.g. ‘Curator, Kannada’).")
    if params.get("consent") not in ("self", "permission"):
        raise StepError("Confirm that this is your own voice or that the speaker agreed to have their voice cloned. "
                        "OpenLift does not clone a voice without that.")
    if params.get("consent") == "permission" and not str(params.get("speaker") or "").strip():
        raise StepError("Write the name of the person whose voice this is.")


CLONE_VOICE = Pipeline(
    workspace="audio", task="Clone a voice from a short recording, with the speaker's consent",
    keywords=["voice clone", "clone voice", "clone my voice", "my voices", "voice library", "instant voice cloning",
              "elevenlabs", "chatterbox", "indicf5", "voice", "speaker"],
    id="clone_voice", title="Voice → Clone a voice", group="Audio", icon="mic", experimental=True,
    description="Makes one of My voices from 10–60 seconds of one person speaking. OpenLift finds the clearest "
                "6–15 seconds, writes down exactly what is said and keeps both, with the speaker's consent, for "
                "narration in that voice (23 languages with Chatterbox, 11 Indian languages with IndicF5) and for "
                "the voice changer. Nothing leaves this PC.",
    inputs=[InputSpec("recording", "Recording of the voice", ["audio", "video"])],
    params=[
        Param("name", "Voice name", "text", "", placeholder="e.g. Curator, Kannada"),
        Param("consent", "Consent", "choice", "",
              choices=C(("", "Choose…"), ("self", "This is my own voice"),
                        ("permission", "The speaker agreed to have their voice cloned")),
              help="OpenLift saves this with the voice and with every file made in it."),
        Param("speaker", "Speaker's name", "text", "", visible_if={"consent": ["permission"]}),
        Param("language", "Language spoken", "choice", "auto", choices=WHISPER_LANGS),
        Param("transcript", "What is said (optional)", "text", "", multiline=True, advanced=True,
              help="For a clip of 15 s or less: its exact words. Otherwise OpenLift writes them down."),
        Param("description", "Notes", "text", "", advanced=True),
        Param("model", "Whisper model", "choice", "turbo", advanced=True,
              choices=C(("turbo", "Large v3 turbo (GPU)"), ("large-v3", "Large v3"), ("small", "Small (any CPU)"))),
    ],
    outputs="My voices/<name>: reference.wav (the clearest 6–15 s) and voice.json (transcript, speaker, consent)",
    notes=["Clone only your own voice, or the voice of someone who agreed. Files made in a cloned voice carry an "
           "inaudible PerTh watermark and a note of whose voice they are."],
    _validate=_validate_clone,
    _build=lambda inputs, params: [StepSpec("voice", "Prepare the voice", "whisper", "voice_clone", {}, weight=1,
                                            models=[WHISPER_MODELS[params.get("model", "turbo")]])],
    _requirements=lambda inputs, params: [("whisper", [WHISPER_MODELS[params.get("model", "turbo")]])],
)


def _validate_changer(inputs: dict, params: dict) -> None:
    if not _items(inputs, "song"):
        raise StepError("Add the recordings or videos whose voice should change.")
    if not str(params.get("voice_id") or "").strip():
        raise StepError("Choose one of My voices (Audio → Clone a voice makes one from a short recording).")


def _changer_steps(inputs: dict, params: dict) -> list[StepSpec]:
    steps = []
    if params.get("keep_background", True):
        steps.append(StepSpec("separate", "Lift the speech off the background", "demucs", "stems",
                              {"model": "htdemucs", "format": "wav"}, weight=1, models=[STEM_MODELS["htdemucs"]]))
    steps.append(StepSpec("convert", "Change the voice", "chatterbox", "voice_convert", {}, weight=2,
                          models=["chatterbox-multilingual"]))
    return steps


VOICE_CHANGER = Pipeline(
    workspace="audio", task="Change the voice in a recording or video to one of My voices",
    keywords=["voice changer", "change voice", "speech to speech", "voice conversion", "revoice", "elevenlabs",
              "chatterbox", "my voices"],
    id="voice_changer", title="Speech → Another voice", group="Audio", icon="mic", experimental=True,
    description="Re-speaks recordings or videos in one of My voices: the words, timing and intonation stay; only the "
                "voice changes. With ‘Keep the background’, Demucs lifts the speech off the music and sounds first "
                "and puts them back underneath. Videos keep their picture untouched.",
    inputs=[InputSpec("song", "Recordings or videos", ["audio", "video"], multiple=True)],
    params=[
        Param("voice_id", "My voice", "voice", ""),
        Param("keep_background", "Keep the background (music, sounds)", "bool", True,
              help="Off for clean voice recordings: a little faster."),
        Param("format", "File", "choice", "wav", choices=AUDIO_FORMATS),
    ],
    outputs="converted/<file>.<voice>.<format>, the video with the new voice, and <file>.<voice>.voice.json",
    notes=["Change only to a voice whose speaker agreed. Results carry an inaudible PerTh watermark."],
    _validate=_validate_changer,
    _build=_changer_steps,
    _requirements=lambda inputs, params: ([("demucs", [STEM_MODELS["htdemucs"]])] if params.get("keep_background", True)
                                          else []) + [("chatterbox", ["chatterbox-multilingual"])],
)

# ------------------------------------------------------------------ pictures
# "auto" takes whatever is downloaded; the first id is the one offered for download when nothing is there
QWEN_PARTS = ["qwen-image-2512", "qwen-image-base", "qwen-image-lightning"]
QWEN_EDIT_PARTS = ["qwen-image-edit-2511", "qwen-image-base", "qwen-image-edit-base", "qwen-image-edit-lightning"]
IMAGE_MODEL_FILES = {"klein": ["flux2-klein-4b"], "zimage": ["z-image-turbo"], "qwen": QWEN_PARTS, "qwen-edit": QWEN_EDIT_PARTS}
IMAGE_STYLES = C(("none", "As described"), ("photo", "Photograph"), ("museum", "Museum illustration"), ("watercolour", "Watercolour"),
                 ("oil", "Oil painting"), ("flat", "Flat vector look"), ("isometric", "Isometric"), ("3d", "Soft 3D render"),
                 ("comic", "Comic"), ("line", "Ink drawing"), ("blueprint", "Blueprint"), ("poster", "Vintage poster"))
RATIOS = C(("1:1", "Square 1:1"), ("4:3", "4:3"), ("3:2", "3:2"), ("16:9", "Wide 16:9"), ("21:9", "Very wide 21:9"),
           ("3:4", "Portrait 3:4"), ("2:3", "Portrait 2:3"), ("9:16", "Phone 9:16"), ("A4 portrait", "A4 portrait"),
           ("A4 landscape", "A4 landscape"))
SEED = Param("seed", "Seed", "int", -1, min=-1, max=2**31 - 1, advanced=True, help="−1 = a new one each time; the same number repeats a result.")


def image_models(choice: str, edit: bool = False, panorama: bool = False) -> dict:
    """models / optional of a step that paints with the chosen image model."""
    if panorama:
        return {"models": ["safety-check", *QWEN_PARTS, "qwen-360"]}
    if choice != "auto":
        return {"models": ["safety-check", *IMAGE_MODEL_FILES[choice]]}
    if edit:
        return {"models": ["safety-check", "flux2-klein-4b|qwen-image-edit-2511"], "optional": ["flux2-klein-4b", *QWEN_EDIT_PARTS]}
    return {"models": ["safety-check", "flux2-klein-4b|z-image-turbo|qwen-image-2512"],
            "optional": ["flux2-klein-4b", "z-image-turbo", *QWEN_PARTS]}


def reqs_of(steps: list[StepSpec]) -> list[tuple[str, list[str]]]:
    """Requirements straight from the steps, so the two can never disagree."""
    return [(s.backend, s.models) for s in steps if s.backend]


def upscale_after(params: dict) -> list[StepSpec]:
    f = int(params.get("upscale") or 0)
    if f < 2:
        return []
    kind = "drawing" if params.get("style") in ("flat", "comic", "line", "blueprint", "poster") else "photo"
    return [StepSpec("upscale", f"Enlarge {f}×", "diffusion", "image_upscale", {"factor": f, "kind": kind}, weight=0.4,
                     models=["realesrgan-anime" if kind == "drawing" else "realesrgan-x4plus"])]


UPSCALE = Param("upscale", "Enlarge afterwards", "choice", 0, advanced=True,
                choices=C((0, "No"), (2, "2×"), (4, "4×, for large prints")))


def _text_image_build(inputs: dict, params: dict) -> list[StepSpec]:
    return [*enhance_steps("image", params),
            StepSpec("paint", "Make the pictures", "diffusion", "image_generate", {}, weight=2,
                     **image_models(params["model"], panorama=params["ratio"] == "360")),
            *upscale_after(params)]


TEXT_TO_IMAGE = Pipeline(
    workspace="image", task="Make a picture from a description",
    keywords=["image", "picture", "photo", "generate", "text to image", "flux", "z-image", "qwen", "illustration", "poster",
              "art", "midjourney", "dall-e", "stable diffusion", "360", "panorama"],
    id="text_to_image", title="Text → Image", group="Images", icon="image", enhance="image",
    description="Describe a picture and get several versions in seconds: photographs, museum illustrations, posters, blueprints. "
                "Three open models: FLUX.2 klein (fast all-rounder), Z-Image Turbo (natural photographs) and Qwen-Image "
                "(correct writing in the picture). Also makes seamless 360° pictures for VR.",
    inputs=[],
    params=[
        Param("prompt", "Describe the picture", "text", "", multiline=True,
              placeholder="e.g. a brass astrolabe on dark velvet, soft side light, fine engraving in focus"),
        Param("style", "Style", "choice", "none", choices=IMAGE_STYLES),
        Param("ratio", "Shape", "choice", "1:1", choices=RATIOS + C(("360", "360° panorama for VR"))),
        Param("variants", "Versions", "int", 2, min=1, max=8),
        *enhance_params("a detailed picture description"),
        Param("model", "Model", "choice", "auto",
              choices=C(("auto", "Automatic: the best one downloaded"), ("klein", "FLUX.2 klein 4B: fast all-rounder"),
                        ("zimage", "Z-Image Turbo: natural photographs"), ("qwen", "Qwen-Image 2512: writing in the picture"))),
        Param("megapixels", "Size", "choice", 1.0, advanced=True,
              choices=C((0.5, "Small, about 0.5 megapixels"), (1.0, "Standard, about 1 megapixel"), (1.5, "Large, about 1.5 megapixels"),
                        (2.0, "Very large, about 2 megapixels"))),
        UPSCALE, SEED,
        Param("steps", "Steps", "int", 0, min=0, max=50, advanced=True, help="0 = the model's own (4 to 9)."),
    ],
    outputs="pictures/*.png, each with its description, model and seed inside",
    _validate=lambda inputs, params: _need_prompt(params, 3, "Describe the picture first."),
    _build=_text_image_build, _requirements=lambda i, p: reqs_of(_text_image_build(i, p)),
)


def _edit_image_build(inputs: dict, params: dict) -> list[StepSpec]:
    return [*enhance_steps("edit", params),
            StepSpec("paint", "Change the picture", "diffusion", "image_edit", {}, weight=2, **image_models(params["model"], edit=True)),
            *upscale_after(params)]


EDIT_IMAGE = Pipeline(
    workspace="image", task="Change a picture by telling it what to do",
    keywords=["edit", "instruct", "change", "restyle", "combine", "translate text", "season", "night", "qwen edit", "klein"],
    id="edit_image", title="Edit a picture by instruction", group="Images", icon="wand", enhance="edit",
    description="“Make it night”, “turn the label into Kannada”, “put this vase on that table”: up to three pictures and one "
                "instruction. The first picture is changed; the others are looked at for objects and style.",
    inputs=[InputSpec("image", "Pictures (the first one is changed)", ["image"], multiple=True)],
    params=[
        Param("prompt", "What to change", "text", "", multiline=True, placeholder="e.g. show it at night, lit by oil lamps"),
        Param("variants", "Versions", "int", 2, min=1, max=8),
        *enhance_params("a precise editing instruction"),
        Param("model", "Model", "choice", "auto",
              choices=C(("auto", "Automatic: the best one downloaded"), ("klein", "FLUX.2 klein 4B: fast"),
                        ("qwen-edit", "Qwen-Image-Edit 2511: the most exact, also for writing"))),
        Param("ratio", "Shape", "choice", "same", choices=C(("same", "Like the picture")) + RATIOS, advanced=True),
        UPSCALE, SEED,
        Param("steps", "Steps", "int", 0, min=0, max=50, advanced=True, help="0 = the model's own (4)."),
    ],
    outputs="pictures/*.png",
    notes=["Photos of people are left alone: the tool stops when it sees a face."],
    _validate=lambda inputs, params: (_need_prompt(params, 3, "Write what to change."),
                                      _at_most(inputs, "image", 3, "pictures")),
    _build=_edit_image_build, _requirements=lambda i, p: reqs_of(_edit_image_build(i, p)),
)


def _at_most(inputs: dict, key: str, n: int, what: str) -> None:
    if len(_items(inputs, key)) > n:
        raise StepError(f"Add at most {n} {what}.")


def _fill_build(inputs: dict, params: dict) -> list[StepSpec]:
    act = params["action"]
    models = ["big-lama"] if act == "remove" else ["safety-check", "flux2-klein-4b"] + ([] if act == "change" else ["big-lama"])
    if act != "extend" and not _items(inputs, "mask"):
        models += ["grounding-dino", "sam2"]
    return [StepSpec("fill", {"remove": "Take it out", "add": "Add it", "change": "Change it", "extend": "Extend the picture"}[act],
                     "diffusion", "image_fill", {}, weight=1, models=models), *upscale_after(params)]


def _validate_fill(inputs: dict, params: dict) -> None:
    act = params["action"]
    if act in ("add", "change"):
        _need_prompt(params, 3, "Write what should be there." if act == "add" else "Write what to change.")
    if act != "extend" and not _items(inputs, "mask") and not str(params.get("pick") or "").strip():
        raise StepError("Paint over the part (button under the picture), or write its name.")


FILL_IMAGE = Pipeline(
    workspace="image", task="Remove, add or change something in a picture, or extend it",
    keywords=["inpaint", "outpaint", "remove object", "erase", "fill", "replace", "extend", "expand", "clean up", "magic eraser",
              "generative fill", "lama", "tourists", "wires"],
    id="fill_image", title="Change part of a picture", group="Images", icon="eraser",
    description="Paint over a part, or just name it (“the red bucket”), and take it out, put something new there, or change it. "
                "Or make the picture wider and let it continue. Everything around the part keeps its original pixels and size, "
                "apart from a soft edge a few pixels wide.",
    inputs=[InputSpec("image", "Picture", ["image"]),
            InputSpec("mask", "The part", ["image"], required=False, paint="image",
                      help="Paint over it, its shadow too, or write its name on the right. A picture where the part is white works too.")],
    params=[
        Param("action", "What to do", "choice", "remove",
              choices=C(("remove", "Remove it: continue the background"), ("add", "Put something there"),
                        ("change", "Change what is there"), ("extend", "Extend the picture"))),
        Param("pick", "Name of the part", "text", "", visible_if={"action": ["remove", "change", "add"]},
              placeholder="e.g. the red bucket — or paint it instead",
              help="Used when nothing is painted. Several names with commas are fine."),
        Param("prompt", "What should be there", "text", "", multiline=True, visible_if={"action": ["add", "change", "extend"]},
              placeholder="e.g. a clay lamp with a small flame",
              help="For ‘Change’, an instruction: “make the cloth deep blue”. For ‘Extend’, optional."),
        Param("extend_to", "New shape", "choice", "16:9", visible_if={"action": ["extend"]},
              choices=RATIOS + C(("grow", "Same shape, half as large again on every side"))),
        Param("keep_at", "The picture stays", "choice", "centre", visible_if={"action": ["extend"]},
              choices=C(("centre", "In the middle"), ("left", "Left"), ("right", "Right"), ("top", "Top"), ("bottom", "Bottom"))),
        Param("variants", "Versions", "int", 2, min=1, max=6, visible_if={"action": ["add", "change", "extend"]}),
        Param("pick_every", "All of them, when there are several", "bool", True, advanced=True, visible_if={"action": ["remove", "change", "add"]}),
        Param("pick_confidence", "How sure to be when looking for it", "float", 0.35, min=0.05, max=0.95, step=0.05, advanced=True,
              visible_if={"action": ["remove", "change", "add"]}),
        UPSCALE, SEED,
    ],
    outputs="pictures/<name>-removed.png (or -added, -changed, -extended) and mask.png",
    notes=["People in photos are not repainted: ‘Put something there’, ‘Change’ and ‘Extend’ stop when the part touches a person. "
           "‘Remove’ can take a passer-by out completely."],
    _validate=_validate_fill, _build=_fill_build, _requirements=lambda i, p: reqs_of(_fill_build(i, p)),
)


def _cutout_build(inputs: dict, params: dict) -> list[StepSpec]:
    fast = params["quality"] == "fast"
    return [StepSpec("cut", "Cut the object out", "segment" if fast else "diffusion", "image_cutout", {}, weight=1,
                     models=[MASK_MODEL] if fast else ["birefnet-general"])]


CUTOUT = Pipeline(
    workspace="image", task="Cut an object out of its background",
    keywords=["background", "remove background", "transparent", "png", "cutout", "matting", "remove.bg", "birefnet", "isolate"],
    id="cutout_image", title="Cut out (remove the background)", group="Images", icon="scissors",
    description="Artefact photos with a clean transparent, white or coloured background, for catalogues, labels, posters and as "
                "input for 3D. Follows fine edges such as spokes, hair and rope. Works on many pictures at once.",
    inputs=[InputSpec("images", "Pictures", ["image"], multiple=True)],
    params=[
        Param("background", "Background", "choice", "transparent",
              choices=C(("transparent", "Transparent PNG"), ("white", "White"), ("grey", "Light grey"), ("black", "Black"),
                        ("colour", "A colour…"))),
        Param("colour", "Colour", "text", "#0b3d2e", visible_if={"background": ["colour"]}, placeholder="#0b3d2e"),
        Param("square", "Square and centred", "bool", False, help="For catalogue pages: every object in the middle of a square."),
        Param("crop", "Trim to the object", "bool", False, visible_if={"square": [False]}),
        Param("margin", "Margin", "int", 8, min=0, max=100, unit="%", advanced=True),
        Param("shadow", "Soft shadow under it", "bool", False),
        Param("quality", "Quality", "choice", "best",
              choices=C(("best", "Best: BiRefNet (GPU)"), ("fast", "Small: ISNet (any PC, no GPU)"))),
    ],
    outputs="cutouts/<name>-cutout.png and masks/",
    _build=_cutout_build, _requirements=lambda i, p: reqs_of(_cutout_build(i, p)),
)

UPSCALE_IMAGE = Pipeline(
    workspace="image", task="Enlarge and sharpen pictures",
    keywords=["upscale", "enlarge", "super resolution", "sharpen", "esrgan", "print", "4k", "old photo"],
    id="upscale_image", title="Enlarge pictures", group="Images", icon="zoom",
    description="2, 3 or 4 times larger with clean edges and texture, for large prints and 4K screens. Any size, tile by tile; "
                "transparent PNGs stay transparent.",
    inputs=[InputSpec("images", "Pictures", ["image"], multiple=True)],
    params=[
        Param("factor", "How much", "choice", 2, choices=C((2, "2×"), (3, "3×"), (4, "4×"))),
        Param("kind", "Kind of picture", "choice", "photo", choices=C(("photo", "Photo"), ("drawing", "Drawing, poster, anime"))),
        Param("strength", "Strength", "float", 1.0, min=0, max=1, step=0.1, advanced=True,
              help="Lower keeps more of the original's own grain, useful for historical photographs."),
    ],
    outputs="pictures/<name>-2x.png",
    _build=lambda inputs, params: [StepSpec("upscale", "Enlarge", "diffusion", "image_upscale", {}, weight=1,
                                            models=["realesrgan-anime" if params["kind"] == "drawing" else "realesrgan-x4plus"])],
    _requirements=lambda inputs, params: [("diffusion", ["realesrgan-anime" if params["kind"] == "drawing" else "realesrgan-x4plus"])],
)

# ------------------------------------------------------------------ video from words and pictures
VIDEO_MODELS = C(("auto", "Automatic"), ("fast", "FastWan 2.2 5B: 3 steps, a few minutes"), ("wan", "Wan 2.2 5B: 30 steps, slower"),
                 ("hunyuan", "HunyuanVideo 1.5, 480p: strongest movement, slowest"))
VIDEO_FILES = {"auto": ["fastwan22-5b"], "fast": ["fastwan22-5b"], "wan": ["fastwan22-5b", "wan22-5b"], "hunyuan": ["hunyuan15-i2v"]}
VIDEO_SIZES = C(("720p", "720p, 1280 × 704"), ("480p", "Draft, 832 × 480: about 3 times faster"))


def _video_build(inputs: dict, params: dict) -> list[StepSpec]:
    steps = [*enhance_steps("video", params)]
    ratio = params["ratio"] if params["ratio"] != "auto" else "16:9"
    if _items(inputs, "references"):
        steps.append(StepSpec("compose", "Make the first frame from your pictures", "diffusion", "image_edit",
                              {"input_key": "references", "as_first_frame": True, "variants": 1, "ratio": ratio, "model": "auto",
                               "steps": 0, "megapixels": 1.0}, weight=0.6, **image_models("auto", edit=True)))
    elif not _items(inputs, "image") and (params["start"] == "picture" or params["model"] == "hunyuan"):
        steps.append(StepSpec("keyframe", "Paint the first frame", "diffusion", "image_generate",
                              {"variants": 1, "ratio": ratio, "out_dir": "first_frame", "model": "auto", "steps": 0, "megapixels": 1.0,
                               "as_first_frame": True},
                              weight=0.5, **image_models("auto")))
    steps.append(StepSpec("film", "Film it", "diffusion", "video_generate", {}, weight=3,
                          models=["safety-check", *VIDEO_FILES[params["model"]]]))
    return [*steps, *video_upscale_after(params)]


def _video_validate(inputs: dict, params: dict) -> None:
    refs = _items(inputs, "references")
    if refs and _items(inputs, "image"):
        raise StepError("Give either a first frame or pictures of things to show, not both.")
    if len(refs) > 3:
        raise StepError("Up to three pictures of things to show.")
    if refs:
        _need_prompt(params, 3, "Describe the video: what happens with the things in your pictures.")
    elif not _items(inputs, "image"):
        _need_prompt(params, 3, "Describe the video, or add a picture.")


def video_upscale_after(params: dict) -> list[StepSpec]:
    h = int(params.get("enlarge") or 0)
    if not h:
        return []
    return [StepSpec("enlarge", f"Enlarge to {h} lines", "diffusion", "video_upscale", {"height": h, "upscaler": "best"}, weight=2,
                     models=["seedvr2-3b"])]


ENLARGE_VIDEO = Param("enlarge", "Enlarge afterwards", "choice", 0, advanced=True,
                      choices=C((0, "No"), (1080, "Full HD, 1080 lines"), (1440, "1440 lines"), (2160, "4K, 2160 lines")),
                      help="With SeedVR2: slow, but it adds real detail.")

TEXT_TO_VIDEO = Pipeline(
    workspace="video", task="Make a short video from a description or a picture",
    keywords=["video", "text to video", "image to video", "animate picture", "clip", "wan", "hunyuan", "sora", "runway", "veo", "b-roll"],
    id="text_to_video", title="Text or picture → Video", group="Video", icon="film", enhance="video",
    description="A clip of 2 to 15 seconds at 24 frames per second from a description, or from a picture that comes to life. "
                "Without a picture, the first frame is painted first and then filmed, which looks best. Longer clips continue "
                "from their own last frame every 5 seconds.",
    inputs=[InputSpec("image", "First frame (optional)", ["image"], required=False),
            InputSpec("references", "Or: things and characters to show (optional)", ["image"], multiple=True, required=False,
                      help="Up to three pictures of objects, animals or drawn characters. The first frame is made with them in "
                           "it, as your description says, then filmed. Photos of real people are not used.")],
    params=[
        Param("prompt", "What happens", "text", "", multiline=True,
              placeholder="e.g. slow push in on a steam locomotive as the wheels begin to turn, steam drifting across the platform",
              help="Say what moves and what the camera does. With a picture, describe only the movement."),
        Param("seconds", "Length", "int", 5, min=2, max=15, unit="s"),
        Param("then", "What happens next", "text", "", multiline=True, advanced=True,
              help="For clips longer than 5 seconds: one line for each further 5 seconds."),
        Param("ratio", "Shape", "choice", "auto", choices=C(("auto", "Like the picture, else wide 16:9"), ("16:9", "Wide 16:9"),
                                                            ("9:16", "Phone 9:16"), ("1:1", "Square"), ("4:3", "4:3"), ("21:9", "Very wide 21:9"))),
        Param("size", "Size", "choice", "720p", choices=VIDEO_SIZES),
        *enhance_params("a shot description with movement, camera and light"),
        Param("start", "Without a picture", "choice", "picture",
              choices=C(("picture", "Paint the first frame first (looks best)"), ("text", "Film straight from the words (more movement)"))),
        Param("model", "Model", "choice", "auto", choices=VIDEO_MODELS),
        ENLARGE_VIDEO, SEED,
        Param("steps", "Steps", "int", 0, min=0, max=60, advanced=True, help="0 = the model's own. FastWan always uses 3."),
    ],
    outputs="videos/<name>.mp4 without sound, <name>.json (how it was made) and the last frame",
    notes=["Add sound with Audio → Sound effects for a video, or a voice with Text → Speech.",
           "Photos of people are not animated: the tool stops when it sees a face."],
    _validate=lambda inputs, params: _video_validate(inputs, params),
    _build=_video_build, _requirements=lambda i, p: reqs_of(_video_build(i, p)),
)

UPSCALE_VIDEO = Pipeline(
    workspace="video", task="Enlarge and sharpen a video",
    keywords=["upscale", "enhance", "restore", "4k", "seedvr2", "old footage", "archive", "super resolution", "topaz"],
    id="upscale_video", title="Enlarge and sharpen video", group="Video", icon="zoom",
    description="Generated clips to Full HD or 4K, and soft or old footage to a clean picture. SeedVR2 looks at groups of frames, "
                "so detail stays steady; the fast mode works frame by frame. The sound is kept.",
    inputs=[InputSpec("videos", "Videos", ["video"], multiple=True)],
    params=[
        Param("height", "To", "choice", 1080, choices=C((720, "720 lines"), (1080, "Full HD, 1080 lines"), (1440, "1440 lines"), (2160, "4K, 2160 lines"))),
        Param("upscaler", "Quality", "choice", "best",
              choices=C(("best", "Best: SeedVR2, slow"), ("fast", "Fast: Real-ESRGAN, frame by frame"))),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
    ],
    outputs="videos/<name>-1080p.mp4",
    _build=lambda inputs, params: [StepSpec("enlarge", "Enlarge", "diffusion", "video_upscale", {}, weight=1,
                                            models=["seedvr2-3b" if params["upscaler"] == "best" else "realesr-general"])],
    _requirements=lambda inputs, params: [("diffusion", ["seedvr2-3b" if params["upscaler"] == "best" else "realesr-general"])],
)

# ------------------------------------------------------------------ story → film
FILM_LOOKS = C(("cartoon", "2D cartoon"), ("storybook", "Storybook watercolour"), ("3d", "3D family film"), ("clay", "Clay stop motion"),
               ("papercut", "Paper cut-out"), ("anime", "Anime film"), ("madhubani", "Madhubani folk art"), ("warli", "Warli folk art"),
               ("pattachitra", "Pattachitra scroll"), ("sketch", "Pencil sketch"), ("ink", "Ink wash"), ("documentary", "Documentary photograph"))


def _earlier_story(inputs: dict) -> dict:
    """The storyboard being continued: its language decides which voice engine is needed."""
    for it in _items(inputs, "storyboard"):
        for f in (Path(it) / "storyboard.json", *sorted(Path(it).glob("*/storyboard.json"))):
            try:
                d = json.loads(f.read_text("utf-8"))
                return d if isinstance(d, dict) else {}
            except (OSError, ValueError):
                continue
    return {}


def _film_build(inputs: dict, params: dict) -> list[StepSpec]:
    old = _earlier_story(inputs)
    again = bool(_items(inputs, "storyboard"))
    lang = old.get("language") if old.get("language") in {c["value"] for c in TTS_LANGS} else params["language"]
    says = any(s.get("narration") for s in old.get("shots") or [] if isinstance(s, dict)) if again else params["script"] != "none"
    steps = [StepSpec("story", "Read the storyboard" if again else "Write the storyboard (local AI)", "audiotools" if again else "llm",
                      "storyboard", {}, weight=0.1 if again else 0.6, models=[] if again else llm_models(params["llm_model"], "write"))]
    if says:
        eng = tts_engine(params, lang)
        steps.append(StepSpec("voice", "Speak the narration", eng, "tts", {"task": "film", "engine": eng, "language": lang}, weight=0.5,
                              models=_tts_models(eng)))
    steps.append(StepSpec("frames", "Paint the characters and shots", "diffusion", "film_frames", {}, weight=1,
                          models=["safety-check", "flux2-klein-4b"]))
    if params["make"] == "film":
        steps.append(StepSpec("clips", "Film the shots", "diffusion", "film_clips", {}, weight=5,
                              models=["safety-check", *VIDEO_FILES[params["model"]]]))
        steps += video_upscale_after(params)
        if params["music"] and not _items(inputs, "music") and not (again and any(Path(_items(inputs, "storyboard")[0]).glob("music.*"))):
            steps.append(StepSpec("music", "Make the music", "acestep", "song",
                                  {"task": "text2music", "mode": "instrumental", "variants": 1, "model": "turbo", "planner": "auto",
                                   "film_music": True, "timings": False, "format": "wav", "bpm": 0, "key": "", "language": "auto"},
                                  weight=0.6, models=["acestep-main"]))
    steps.append(StepSpec("cut", "Cut the film" if params["make"] == "film" else "Lay out the storyboard", "audiotools", "film_cut", {}, weight=0.4))
    return steps


def _validate_film(inputs: dict, params: dict) -> None:
    if _items(inputs, "storyboard"):
        if not _earlier_story(inputs):
            raise StepError("There is no storyboard.json in that folder. Choose the ‘film’ folder of an earlier storyboard.")
        return
    _need_prompt(params, 8, "Write the story, the topic or the narration first.")
    if params["script"] != "none" and params["engine"] == "clone":
        if not str(params.get("voice_id") or "").strip():
            raise StepError("Choose one of My voices, or a built-in voice.")
        if params["language"] not in CLONE_LANGS:
            raise StepError("Cloned voices do not speak this language. Choose a built-in voice.")


STORY_FILM = Pipeline(
    workspace="animation", task="Turn a story or a script into an animated film",
    keywords=["animation", "storyboard", "film", "movie", "cartoon", "explainer", "story", "script", "narration", "shot list",
              "production", "short film", "educational video", "animated"],
    id="story_film", title="Story → Animated film", group="Animation", icon="film", experimental=True,
    description="From an idea or your own script to a finished short film: storyboard, characters that stay the same, filmed shots, "
                "narration in English or 20 Indian languages, music that dips under the voice, titles and subtitles. Make only the "
                "storyboard first, change what you like, then film it.",
    inputs=[InputSpec("storyboard", "Earlier storyboard (optional)", ["folder"], required=False,
                      help="The ‘film’ folder of an earlier job: its texts can be edited in storyboard.json. Finished pictures and clips are kept."),
            InputSpec("music", "Music (optional)", ["audio"], required=False)],
    params=[
        Param("prompt", "Story, topic or script", "text", "", multiline=True,
              placeholder="e.g. How a steam engine pumped water out of a mine, told by a curious girl and her grandfather"),
        Param("script", "Narration", "choice", "write",
              choices=C(("write", "Write it from my idea"), ("mine", "Use my text word for word"), ("none", "No narration"))),
        Param("make", "Make", "choice", "storyboard",
              choices=C(("storyboard", "Only the storyboard: a few minutes"), ("film", "The whole film: about 3 to 5 minutes per shot"))),
        Param("look", "Look", "choice", "cartoon", choices=FILM_LOOKS),
        Param("seconds", "Length", "int", 30, min=10, max=180, step=5, unit="s", visible_if={"script": ["write", "none"]},
              help="One shot is about 5 seconds. With your own text, the text decides."),
        Param("language", "Narration in", "choice", "en", choices=TTS_LANGS, visible_if={"script": ["write", "mine"]}),
        Param("engine", "Narrator", "choice", "auto", visible_if={"script": ["write", "mine"]},
              choices=C(("auto", "Automatic (by language)"), ("parler", "Indic Parler-TTS (Indian voices)"), ("kokoro", "Kokoro (fast)"),
                        ("clone", "My voice (cloned)"))),
        Param("voice_id", "My voice", "voice", "", visible_if={"engine": ["clone"]}),
        Param("voice", "Voice", "choice", "female", choices=C(("female", "Female"), ("male", "Male")),
              visible_if={"engine": ["auto", "parler", "kokoro"], "script": ["write", "mine"]}),
        Param("music", "Make background music", "bool", False, auto_on="acestep", visible_if={"make": ["film"]},
              help="With ACE-Step, to the storyboard's description. Or add your own music above."),
        Param("ratio", "Shape", "choice", "16:9", choices=C(("16:9", "Wide 16:9"), ("9:16", "Phone 9:16"), ("1:1", "Square"), ("4:3", "4:3"))),
        Param("model", "Video model", "choice", "fast", visible_if={"make": ["film"]}, advanced=True,
              choices=C(("fast", "FastWan 2.2 5B: 3 steps"), ("wan", "Wan 2.2 5B: 30 steps, about 15 times slower"))),
        Param("size", "Size", "choice", "720p", choices=VIDEO_SIZES, visible_if={"make": ["film"]}, advanced=True),
        ENLARGE_VIDEO,
        Param("burn_subtitles", "Subtitles in the picture", "bool", False, visible_if={"make": ["film"]},
              help="SRT and WebVTT files are always made."),
        Param("title_card", "Title at the start", "bool", True, visible_if={"make": ["film"]}, advanced=True),
        Param("credits", "Line at the end", "text", "AI-generated pictures and narration · made with OpenLift Studio",
              visible_if={"make": ["film"]}, advanced=True, help="Empty = none. Say in it that the film was made with AI."),
        Param("dissolve", "Soft cut", "float", 0.4, min=0, max=1.5, step=0.1, unit="s", visible_if={"make": ["film"]}, advanced=True),
        Param("tone", "Delivery", "choice", "warm", advanced=True, visible_if={"script": ["write", "mine"]},
              choices=C(("warm", "Warm, friendly"), ("calm", "Calm, unhurried"), ("lively", "Lively, expressive"), ("formal", "Clear, formal"))),
        Param("accent", "English accent", "choice", "indian", visible_if={"language": ["en"]}, advanced=True,
              choices=C(("indian", "Indian (Indic Parler-TTS)"), ("american", "American (Kokoro)"))),
        Param("clone_engine", "Cloned-voice engine", "choice", "auto", visible_if={"engine": ["clone"]}, advanced=True,
              choices=C(("auto", "Automatic"), ("chatterbox", "Chatterbox"), ("indicf5", "IndicF5"))),
        Param("redo", "Shots to make again", "text", "", advanced=True, placeholder="e.g. 3, 5-7", help="With an earlier storyboard: these get new pictures and clips."),
        Param("llm_model", "Writing model", "choice", "auto", choices=LLM_CHOICES, advanced=True),
        SEED,
    ],
    outputs="film/<title>.mp4 with subtitles, film/storyboard.pdf, storyboard.json and every picture, voice and clip",
    notes=["Check the facts in the storyboard before you film: a language model wrote them.",
           "The film says in its file information and in its last line that it was made with AI."],
    _validate=_validate_film, _build=_film_build, _requirements=lambda i, p: reqs_of(_film_build(i, p)),
)

# ------------------------------------------------------------------ body motion
CHARACTER = InputSpec("character", "Character (optional)", ["mesh"], required=False,
                      help="A model with a skeleton: GLB, FBX or VRM. Without one, a plain mannequin moves.")
RIG_FIRST = Param("rig_first", "Add a skeleton first (UniRig)", "bool", False, help="For a character that has none yet.")
IN_PLACE = Param("in_place", "Stay on the spot", "bool", False, help="For game engines, which move the character themselves.")
FBX_TOO = Param("fbx", "Also as FBX", "bool", False, advanced=True, help="For Unity, Unreal and Maya.")


def _animate_steps(inputs: dict, params: dict) -> list[StepSpec]:
    rig = [StepSpec("rig", "Add a skeleton", "unirig", "unirig_rig", {"seed": 12345}, weight=2, models=["unirig", "opt350m-config"])] \
        if params.get("rig_first") and _items(inputs, "character") else []
    return [*rig, StepSpec("animate", "Move the character", "blender", "animate_character", {}, weight=0.5)]


def _text_motion_build(inputs: dict, params: dict) -> list[StepSpec]:
    return [*enhance_steps("motion", params),
            StepSpec("move", "Make the motion", "kimodo", "motion_text", {}, weight=2,
                     models=["kimodo-soma", "llm2vec-mntp", "llm2vec-supervised", "llama3-8b-instruct"]),
            *_animate_steps(inputs, params)]


TEXT_TO_MOTION = Pipeline(
    workspace="animation", task="Animate a body from a description",
    keywords=["motion", "animation", "mocap", "bvh", "walk", "dance", "gesture", "character animation", "kimodo", "text to motion"],
    id="text_to_motion", title="Text → Body motion", group="Animation", icon="run", enhance="motion", experimental=True,
    description="“A person bows. A person waves with the right hand.” becomes movement on a humanoid skeleton, shown on a mannequin or "
                "put straight onto your own rigged character. One sentence per movement; they flow into each other.",
    inputs=[CHARACTER],
    params=[
        Param("prompt", "Movements", "text", "", multiline=True,
              placeholder="A person walks forward slowly. A person stops and bows deeply. A person waves with the right hand."),
        Param("seconds", "Length of each", "int", 5, min=2, max=10, unit="s"),
        Param("variants", "Versions", "int", 2, min=1, max=6),
        *enhance_params("clear descriptions of body movement"),
        RIG_FIRST, IN_PLACE, FBX_TOO, SEED,
        Param("steps", "Steps", "int", 100, min=10, max=200, advanced=True),
    ],
    outputs="motion/*.bvh and animated/*.glb",
    notes=["Its text encoder is built on Meta Llama 3, which is gated: accept Meta's terms on Hugging Face and add a token in Settings."],
    _validate=lambda inputs, params: _need_prompt(params, 3, "Describe the movement first."),
    _build=_text_motion_build, _requirements=lambda i, p: reqs_of(_text_motion_build(i, p)),
)


def _video_motion_build(inputs: dict, params: dict) -> list[StepSpec]:
    return [StepSpec("track", "Follow the body", "pose", "motion_from_video", {}, weight=1), *_animate_steps(inputs, params)]


VIDEO_TO_MOTION = Pipeline(
    workspace="animation", task="Take the movement of a person from a video",
    keywords=["mocap", "motion capture", "pose", "bvh", "dance", "video to motion", "mediapipe", "tracking", "performance"],
    id="video_to_motion", title="Video → Body motion", group="Animation", icon="run",
    description="Film someone dancing, demonstrating a craft or playing an instrument, and get the movement as a skeleton animation on a "
                "mannequin or your own character. Only joint positions are kept, no picture of the person. No GPU needed.",
    inputs=[InputSpec("video", "Video of one person", ["video"], help="Whole body in the picture, steady camera, good light."), CHARACTER],
    params=[
        Param("start", "From", "float", 0.0, min=0, max=36000, step=0.5, unit="s"),
        Param("end", "To", "float", 0.0, min=0, max=36000, step=0.5, unit="s", help="0 = the end. At most three minutes at a time."),
        Param("smoothing", "Smoothing", "float", 0.4, min=0, max=1, step=0.1, help="More removes jitter; less keeps quick gestures crisp."),
        Param("travel", "Walk through the room as in the video", "bool", True),
        Param("face_front", "Turn the figure to the front", "bool", True, advanced=True),
        RIG_FIRST, IN_PLACE, FBX_TOO,
    ],
    outputs="motion/<video>.bvh and animated/*.glb",
    notes=["One camera guesses depth: movements towards the camera are less exact, and jumps stay on the floor."],
    _build=_video_motion_build, _requirements=lambda i, p: reqs_of(_video_motion_build(i, p)),
)

ANIMATE_CHARACTER = Pipeline(
    workspace="animation", task="Put movements on a rigged character",
    keywords=["retarget", "animate", "bvh", "mixamo", "character", "rig", "apply motion", "vrm", "avatar", "mocap library"],
    id="animate_character", title="Motion → Character", group="Animation", icon="bone",
    description="Puts one or more motion files (BVH, from the tools here or any motion library) on a character with a skeleton: UniRig, "
                "Mixamo, VRM, Unreal and Rigify names are recognised, and skeletons without names by their shape. Proportions and rest "
                "pose may differ. The GLB holds every motion as its own clip.",
    inputs=[InputSpec("motion", "Motions", ["motion"], multiple=True), CHARACTER],
    params=[RIG_FIRST, IN_PLACE, FBX_TOO],
    outputs="animated/<character>-<motion>.glb",
    _build=_animate_steps, _requirements=lambda i, p: reqs_of(_animate_steps(i, p)),
)

# ------------------------------------------------------------------ animated 3D from video (ActionMeshV2, 2.7.2)
AM_MESH = ["actionmesh-mesh", "dinov2-large", "triposg", "rmbg14"]
AM_SPLAT = ["actionmesh-gaussians", "dinov2-large", "triposplat-animate", "rmbg14"]
PICK_VIDEO = ["grounding-dino", "sam2"]
STILL_CAMERA = ("The camera does not move. The whole subject stays in the picture, in the middle, on a plain light grey "
                "background, with nothing else moving.")
AM_RESULT = Param("representation", "Result", "choice", "mesh",
                  choices=C(("mesh", "Animated mesh (GLB): plays in every 3D viewer, game engine and exhibit"),
                            ("gaussians", "Animated Gaussian splat: photographic, played here (needs the splat set, 4 GB)")))
AM_COLOURS = Param("colours", "Colours of the made model", "choice", "none", visible_if={"representation": ["mesh"]},
                   choices=C(("none", "None: shape only, ActionMeshV2's own (fastest)"),
                             ("trellis2", "Painted from the first frame by TRELLIS.2 (needs TRELLIS.2)")),
                   help="Only for a model made from the first frame. Your own model keeps its own materials.")
AM_PARAMS = [
    Param("glb_format", "Animation as", "choice", "skinned", visible_if={"representation": ["mesh"]},
          choices=C(("skinned", "Skin (bones): small, plays everywhere"), ("morph", "One shape per frame: exact, large files"))),
    Param("detail", "Triangles of a made model", "int", 100_000, min=10_000, max=500_000, step=10_000, advanced=True,
          visible_if={"representation": ["mesh"]}),
    Param("save_frames", "Also every frame as its own GLB", "bool", False, advanced=True, visible_if={"representation": ["mesh"]}),
    Param("low_vram", "Use less GPU memory", "choice", "auto", advanced=True,
          choices=C(("auto", "Automatic (below 24 GB)"), ("on", "On: slower"), ("off", "Off"))),
    Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
]


def _am_step(params: dict, made: bool = False) -> StepSpec:
    splat = params.get("representation") == "gaussians"
    return StepSpec("animate", "Animate the splat (ActionMeshV2)" if splat else "Animate the model (ActionMeshV2)", "actionmesh",
                    "actionmesh_animate", {"animate_made": True} if made else {}, weight=6, models=AM_SPLAT if splat else AM_MESH)


def _am_colour_steps(params: dict) -> list[StepSpec]:
    """A coloured model from the first frame: TripoSG (the shape ActionMeshV2 itself would make), painted by TRELLIS.2."""
    return [StepSpec("shape", "Make the model from the first frame (TripoSG)", "triposg", "triposg_mesh",
                     {"tsg_faces": int(params.get("detail") or 100_000), "steps": 50, "guidance_scale": 7.0}, weight=3,
                     models=["triposg", "rmbg14"]),
            StepSpec("texture", "Paint it from the first frame (TRELLIS.2)", "trellis2", "trellis2_texture",
                     {"texture_size": 2048, "texture_resolution": 512}, weight=3, models=_tripo_models_tex())]


def _am_coloured(inputs: dict, params: dict) -> bool:
    return params.get("representation") != "gaussians" and params.get("colours") == "trellis2" and not _items(inputs, "asset")


def _video_animate_build(inputs: dict, params: dict) -> list[StepSpec]:
    pick, coloured = bool(str(params.get("pick") or "").strip()), _am_coloured(inputs, params)
    steps = []
    if pick or coloured:
        steps.append(StepSpec("follow", "Follow the subject (SAM 2.1)" if pick else "Read the frames", "diffusion", "video_cutout",
                              {"previews": False, "max_seconds": 60}, weight=2 if pick else 0.5, models=PICK_VIDEO if pick else []))
    if coloured:
        steps += _am_colour_steps(params)
    return [*steps, _am_step(params, made=coloured)]


def _video_animate_validate(inputs: dict, params: dict) -> None:
    asset = _items(inputs, "asset")
    if not asset:
        return
    kind, ext = classify(Path(asset[0])), Path(asset[0]).suffix.lower()
    if params.get("representation") == "gaussians":
        if kind != "splat" or ext != ".ply":
            raise StepError("An animated splat starts from a 3DGS splat as a .ply file. For a mesh, choose ‘Animated mesh’.")
    elif kind == "splat":
        raise StepError("That is a Gaussian splat: choose ‘Animated Gaussian splat’ as the result.")
    elif ext not in (".glb", ".gltf", ".obj", ".stl", ".ply", ".off"):
        raise StepError("Export your model as GLB or OBJ first (FBX and VRM are not read here).")


VIDEO_TO_ANIMATED_3D = Pipeline(
    workspace="animation", task="Turn a video of something moving into an animated 3D model",
    keywords=["actionmesh", "4d", "animated 3d", "video to 3d", "animation", "skinned", "morph", "animal", "creature",
              "motion capture", "animate my model", "glb animation", "gaussian splat animation"],
    id="video_to_animated_3d", title="Video → animated 3D model (ActionMeshV2)", group="Animation", icon="film",
    experimental=True,
    description="A video of one subject that moves (an animal, a toy, a machine, a character) becomes a 3D model that "
                "moves the same way: an animated GLB that plays in the viewer, in exhibits and in game engines, or an "
                "animated Gaussian splat. The model is made from the first frame, or give your own and it is moved to "
                "follow the video, keeping its own textures.",
    inputs=[InputSpec("video", "Video (or a folder of frames)", ["video", "folder"],
                      help="One subject, all of it in the picture; a steady camera works best. At least 16 frames."),
            InputSpec("asset", "Your own model (optional)", ["mesh", "splat"], required=False,
                      help="GLB or OBJ (or a 3DGS .ply splat), upright and in the pose of the first frame.")],
    params=[
        AM_RESULT,
        Param("pick", "Which object", "text", "", placeholder="e.g. the dog; empty when the background is plain",
              help="Names the subject so it is followed through a busy, real-world video (Grounding DINO and SAM 2.1). "
                   "Leave it empty for a plain background: then RMBG-1.4 finds the subject in each frame."),
        Param("start", "From", "float", 0.0, min=0, max=36000, step=0.5, unit="s"),
        Param("seconds", "How long", "float", 4.0, min=0, max=60, step=0.5, unit="s", help="0 = to the end, at most 60 s."),
        Param("rate", "Frames per second", "choice", "auto", advanced=True,
              choices=C(("auto", "The video's own, at most 30"), ("12", "12: half the work"), ("24", "24"), ("30", "30"))),
        AM_COLOURS,
        Param("splat_up", "Up in your splat", "choice", "auto", advanced=True, visible_if={"representation": ["gaussians"]},
              choices=C(("auto", "As OpenLift knows it, else −Y"), ("-Y", "−Y: 3DGS training, COLMAP, OpenLift"),
                        ("+Y", "+Y: glTF, ActionMeshV2's own examples"))),
        *AM_PARAMS,
    ],
    outputs="animated.glb (skinned or morph) or gaussians/frame_*.ply + sequence.json, nodes.npz, frames_prepared.png",
    notes=["ActionMeshV2's code and weights are under Meta's FAIR Noncommercial Research Licence, which also covers what "
           "it makes: research and non-commercial use only, with attribution.",
           "Linux with an NVIDIA GPU: 16 GB works, less is slower.",
           "The subject is cut out with one box for the whole clip, so a subject that walks across the picture ends up "
           "small: crop such videos first, or follow it with ‘Which object’."],
    _validate=_video_animate_validate,
    _build=_video_animate_build, _requirements=lambda i, p: reqs_of(_video_animate_build(i, p)),
)


def _text_animate_build(inputs: dict, params: dict) -> list[StepSpec]:
    steps = [*enhance_steps("video", params)]
    if not _items(inputs, "image"):
        steps.append(StepSpec("keyframe", "Paint the first frame", "diffusion", "image_generate",
                              {"for_3d": "figure" if params.get("subject") == "figure" else "object", "variants": 1,
                               "ratio": "1:1", "out_dir": "first_frame", "model": "auto", "steps": 0, "as_first_frame": True},
                              weight=0.8, **image_models("auto")))
    steps.append(StepSpec("film", "Film the movement", "diffusion", "video_generate",
                          {"ratio": "1:1", "add_to_prompt": STILL_CAMERA, "then": ""}, weight=3,
                          models=["safety-check", *VIDEO_FILES[params.get("model") or "auto"]]))
    coloured = _am_coloured(inputs, params)
    return [*steps, *(_am_colour_steps(params) if coloured else []), _am_step(params, made=coloured)]


TEXT_TO_ANIMATED_3D = Pipeline(
    workspace="animation", task="Make an animated 3D model from a description",
    keywords=["actionmesh", "text to 4d", "animated 3d", "text to animation", "creature", "animal", "mascot", "4d"],
    id="text_to_animated_3d", title="Text → animated 3D model", group="Animation", icon="sparkles", enhance="video",
    experimental=True,
    description="Describe a subject and what it does: a first frame is painted, filmed with a still camera, and "
                "ActionMeshV2 turns the clip into an animated 3D model (GLB) or splat. Good for animals, mascots, toys "
                "and machines; a picture of your own can be the first frame.",
    inputs=[InputSpec("image", "First frame (optional)", ["image"], required=False,
                      help="The subject whole, on a plain background. Photos of real people are not filmed.")],
    params=[
        Param("prompt", "What it does", "text", "", multiline=True,
              placeholder="e.g. a red fox sits, looks around, then stands up and stretches"),
        Param("subject", "Subject", "choice", "thing", choices=C(("thing", "An animal, object or machine"),
                                                                 ("figure", "A standing figure or character"))),
        Param("seconds", "Length", "int", 4, min=2, max=10, unit="s"),
        AM_RESULT, AM_COLOURS,
        *enhance_params("a shot description with movement, camera and light"),
        Param("model", "Video model", "choice", "auto", choices=VIDEO_MODELS, advanced=True),
        Param("size", "Video size", "choice", "720p", choices=VIDEO_SIZES, advanced=True),
        *AM_PARAMS,
    ],
    outputs="videos/<name>.mp4, then animated.glb or gaussians/frame_*.ply + sequence.json",
    notes=["The animated model falls under ActionMeshV2's FAIR Noncommercial Research Licence: non-commercial use only."],
    _validate=lambda inputs, params: None if _items(inputs, "image") else _need_prompt(params, 3, "Describe the subject and what it does."),
    _build=_text_animate_build, _requirements=lambda i, p: reqs_of(_text_animate_build(i, p)),
)


def _video_cutout_validate(inputs: dict, params: dict) -> None:
    if len(str(params.get("pick") or "").strip()) < 2:
        raise StepError("Name what to follow, e.g. ‘the dog’.")


CUTOUT_VIDEO = Pipeline(
    workspace="video", task="Cut a moving subject out of a video",
    keywords=["rotoscope", "cut out", "remove background", "green screen", "matte", "sam2", "track", "mask", "alpha video",
              "segment"],
    id="cutout_video", title="Cut a subject out of a video (SAM 2.1)", group="Video", icon="scissors",
    description="Name the subject (‘the dancer’, ‘the red kite’) and it is followed through the video and cut out: a "
                "transparent WebM for web pages and Godot, the subject on green for any video editor, the mask, and every "
                "frame as a transparent PNG.",
    inputs=[InputSpec("video", "Video (or a folder of frames)", ["video", "folder"])],
    params=[
        Param("pick", "Which object", "text", "", placeholder="e.g. the dog", help="It must be in view in the first frame."),
        Param("start", "From", "float", 0.0, min=0, max=36000, step=0.5, unit="s"),
        Param("seconds", "How long", "float", 10.0, min=0, max=120, step=0.5, unit="s",
              help="0 = to the end, at most two minutes at a time: every frame is kept as a picture."),
        Param("rate", "Frames per second", "choice", "auto", advanced=True,
              choices=C(("auto", "The video's own, at most 30"), ("12", "12"), ("24", "24"), ("30", "30"))),
        Param("threshold", "How sure to find it", "float", 0.3, min=0.1, max=0.9, step=0.05, advanced=True),
        Param("previews", "Videos too (WebM, on green, mask)", "bool", True),
    ],
    outputs="frames/frame_*.png (transparent), <name>.webm, <name>-on-green.mp4, <name>-mask.mp4",
    notes=["No sound: add it back in your video editor."],
    _validate=_video_cutout_validate,
    _build=lambda inputs, params: [StepSpec("follow", "Follow and cut out (SAM 2.1)", "diffusion", "video_cutout", {}, weight=2,
                                            models=PICK_VIDEO)],
    _requirements=lambda inputs, params: [("diffusion", PICK_VIDEO)],
)

# ------------------------------------------------------------------ prompt enhancer
# ------------------------------------------------------------------ more 3D (2.7)
PIXAL_MODELS = ["pixal3d", "naf", "moge2", "dinov3-vitl16", "birefnet"]
FACES = Param("faces", "Target triangle count", "int", 300_000, min=5_000, max=2_000_000, step=5_000)


def mesh_extras(steps: list[StepSpec], params: dict) -> list[StepSpec]:
    """CAD files and the game-ready package, for any tool that makes a mesh."""
    return steps + ([cad_step(params)] if params.get("export_cad") else []) + game_steps(params)


def _pixal_step(params: dict) -> StepSpec:
    return StepSpec("generate", "Generate 3D true to the picture (Pixal3D)", "pixal3d", "pixal3d_mesh", params, weight=8, models=PIXAL_MODELS)


def _views(inputs) -> int:
    v = inputs.get("image")
    return len(v) if isinstance(v, list) else (1 if v else 0)


def _pixal_build(inputs, params):
    step = _pixal_step({})
    if _views(inputs) > 1:
        step.models = [*PIXAL_MODELS, "pixal3d-mv"]
        step.title = f"Generate 3D from {_views(inputs)} views (Pixal3D)"
    return mesh_extras(pick_first(params) + [step], params)


def _pixal_validate(inputs, params):
    n = _views(inputs)
    if n > 4:
        raise StepError("Pixal3D takes one to four pictures of the same object.")
    if n > 2 and params.get("view_angles") == "back":
        raise StepError("“Front and back” takes two pictures. For three or four, choose quarter turns.")


IMAGE_TO_MESH_PIXAL = Pipeline(
    workspace="3d", task="Make a 3D model that matches the picture closely",
    keywords=["pixal3d", "image to 3d", "faithful", "mesh", "texture", "replica", "lettering", "pattern"],
    id="image_to_mesh_pixal", title="Image → 3D, true to the picture (Pixal3D)", group="Generate from one image", icon="shapes",
    description="Follows the photo pixel by pixel: patterns, lettering and proportions stay where the picture shows them, "
                "where other models only make something similar. With colours and materials (GLB). From one picture the hidden "
                "sides are imagined; add up to three more of the same object, taken around it, and they are followed too.",
    inputs=[InputSpec("image", "Pictures (1–4, the front first)", ["image"], multiple=True,
                      help="One object. For 2–4 pictures: the front first, then the others in the order chosen below, "
                           "from the same height and distance. Transparent PNGs are used as they are.",
                      order_by="view_angles", order_labels={"right": ["Front", "Right side", "Back", "Left side"],
                                                            "left": ["Front", "Left side", "Back", "Right side"],
                                                            "back": ["Front", "Back"]})],
    params=[
        PICK,
        Param("view_angles", "The other pictures show", "choice", "right",
              choices=C(("right", "Quarter turns to the right: right side, back, left side"),
                        ("left", "Quarter turns to the left: left side, back, right side"),
                        ("back", "The back (two pictures)")),
              help="Only used with two or more pictures. On a turntable, “to the right” means turning it clockwise as seen "
                   "from above. Needs Pixal3D's multi-view weights (22 GB)."),
        Param("resolution", "Resolution", "choice", "1024", choices=C(("1024", "1024³ (recommended)"), ("1536", "1536³ — needs ~24 GB"))),
        Param("texture_size", "Texture size", "choice", 2048, choices=C((1024, "1024"), (2048, "2048"), (4096, "4096"))),
        FACES,
        Param("fov", "Lens of the photo", "choice", 0, advanced=True,
              choices=C((0, "Find out from the photo"), (20, "Tele, 20°"), (40, "Normal, 40°"), (60, "Phone, 60°"), (75, "Wide, 75°")),
              help="How wide the camera saw. Only needed when the model comes out too flat or too deep."),
        Param("steps", "Sampling steps", "int", 12, min=6, max=50, advanced=True),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
        Param("export_cad", "Also export CAD files (STEP/STL)", "bool", False),
        *cad_params({"export_cad": [True]}),
        *game_params(),
    ],
    outputs="model.glb (PBR), optional STL/OBJ/STEP and game-engine package",
    notes=["Linux only. Works through system memory on 12–16 GB GPUs, so 32 GB RAM is recommended."],
    _validate=_pixal_validate, _build=_pixal_build, _requirements=lambda i, p: reqs_of(_pixal_build(i, p)),
)


def _hunyuan_build(inputs, params):
    return mesh_extras(pick_first(params) + [
        StepSpec("shape", "Generate a clean shape (Hunyuan3D 2.1)", "hunyuan3d", "hunyuan3d_mesh", {}, weight=3,
                 models=["hunyuan3d-shape", "birefnet-general"])] + paint_steps(params), params)


IMAGE_TO_SHAPE_HUNYUAN = Pipeline(
    workspace="3d", task="Make a clean, closed shape from one picture",
    keywords=["hunyuan", "hunyuan3d", "image to 3d", "mesh", "print", "stl", "smooth", "shape", "tencent"],
    id="image_to_mesh_hunyuan", title="Image → clean shape (Hunyuan3D 2.1)", group="Generate from one image", icon="diamond",
    description="Smooth surfaces, straight edges and a closed body: often the best start for 3D printing, CNC and CAD. "
                "Shape only; TRELLIS.2 can paint it.",
    inputs=[InputSpec("image", "Image", ["image"], help="One object; transparent PNGs are used as they are. This engine works from one picture. Several photos of the same object: Image → 3D, true to the picture (Pixal3D) takes up to four; Capture & Reconstruct → Photos / video → Gaussian splat takes 20 or more.")],
    params=[
        PICK,
        Param("octree", "Detail", "choice", 384, choices=C((256, "Fast (256)"), (384, "Standard (384)"), (512, "Fine (512)"))),
        Param("faces", "Max triangles", "int", 200_000, min=2_000, max=2_000_000, step=2_000),
        *PAINT,
        Param("steps", "Sampling steps", "int", 50, min=5, max=100, advanced=True),
        Param("guidance_scale", "Guidance", "float", 5.0, min=1.0, max=15.0, step=0.5, advanced=True),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
        Param("export_cad", "Also export CAD files (STEP/STL)", "bool", False),
        *cad_params({"export_cad": [True]}),
        *game_params(),
    ],
    outputs="shape.glb (+ textured.glb), optional CAD files and game package",
    notes=["Tencent's licence excludes the EU, the UK and South Korea.", "Linux only."],
    _build=_hunyuan_build, _requirements=lambda i, p: reqs_of(_hunyuan_build(i, p)),
)


def _parts_build(inputs, params):
    return pick_first(params) + [StepSpec("parts", "Generate the parts (PartCrafter)", "partcrafter", "partcrafter_mesh", {}, weight=3,
                                          models=["partcrafter", "birefnet-general"])]


IMAGE_TO_PARTS = Pipeline(
    workspace="3d", task="Make a model in separate parts from one picture",
    keywords=["parts", "partcrafter", "assembly", "exploded view", "puzzle", "multi colour", "split", "components", "kit"],
    id="image_to_parts", title="Image → model in parts (PartCrafter)", group="Generate from one image", icon="layers", experimental=True,
    description="One picture becomes 2 to 16 separate, complete bodies that fit together: for exploded views, assembly puzzles, "
                "printing in several colours, or moving parts one by one. Each part is also saved as STL.",
    inputs=[InputSpec("image", "Image", ["image"], help="One object with visible parts: a chair, a machine, a vehicle. This engine works from one picture. Several photos of the same object: Image → 3D, true to the picture (Pixal3D) takes up to four; Capture & Reconstruct → Photos / video → Gaussian splat takes 20 or more.")],
    params=[
        PICK,
        Param("parts", "Number of parts", "int", 6, min=2, max=16, help="Try a few numbers: the model decides where to split."),
        Param("explode", "Exploded view: how far apart", "float", 0.8, min=0, max=3, step=0.1, help="0 = no exploded view."),
        Param("faces", "Max triangles, all parts together", "int", 200_000, min=2_000, max=2_000_000, step=2_000),
        Param("detail", "Detail", "choice", 8, choices=C((7, "Fast"), (8, "Standard")), advanced=True),
        Param("steps", "Sampling steps", "int", 50, min=10, max=100, advanced=True),
        Param("guidance_scale", "Guidance", "float", 7.0, min=1.0, max=15.0, step=0.5, advanced=True),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True),
    ],
    outputs="*_parts.glb (named parts), *_parts-exploded.glb, parts/part-01.stl …",
    notes=["Shape only; every part gets its own plain colour.", "Linux only."],
    _build=_parts_build, _requirements=lambda i, p: reqs_of(_parts_build(i, p)),
)


MESH_MAKERS = ["trellis2", "pixal3d", "hunyuan3d", "triposg"]


def _text_3d_build(inputs, params):
    kind, eng = params["subject"], params["maker"]
    steps = [*enhance_steps("object", params),
             StepSpec("paint", "Draw it first", "diffusion", "image_generate",
                      {"for_3d": kind, "variants": 1, "ratio": "2:3" if kind == "figure" else "1:1", "steps": 0, "out_dir": "picture"},
                      weight=1.5, **image_models(params["model"]))]
    mesh = {"faces": params["faces"]}
    if eng == "trellis2":
        p = {"resolution": "512", "background": "birefnet", "texture_size": params["texture_size"], **mesh}
        steps.append(StepSpec("generate", "Make the 3D model (TRELLIS.2)", "trellis2", "trellis2_mesh", p, weight=6, models=_trellis_models(p)))
    elif eng == "pixal3d":
        steps.append(_pixal_step({"resolution": "1024", "texture_size": params["texture_size"], "steps": 12, "fov": 0, **mesh}))
    elif eng == "hunyuan3d":
        steps += [StepSpec("shape", "Make the shape (Hunyuan3D 2.1)", "hunyuan3d", "hunyuan3d_mesh", {"steps": 50, "guidance_scale": 5.0, **mesh},
                           weight=3, models=["hunyuan3d-shape", "birefnet-general"]), *paint_steps(params)]
    elif eng == "triposg":
        steps += [StepSpec("shape", "Make the shape (TripoSG)", "triposg", "triposg_mesh",
                           {"tsg_faces": params["faces"], "steps": 50, "guidance_scale": 7.0}, weight=3, models=["triposg", "rmbg14"]),
                  *paint_steps(params)]
    elif eng == "partcrafter":
        steps.append(StepSpec("parts", "Make the parts (PartCrafter)", "partcrafter", "partcrafter_mesh", {"steps": 50, **mesh}, weight=3,
                              models=["partcrafter", "birefnet-general"]))
    else:
        steps.append(StepSpec("generate", "Make the splat (TripoSplat)", "triposplat", "triposplat_run", {"steps": 20}, weight=3,
                              models=["triposplat"]))
    return mesh_extras(steps, params) if eng in MESH_MAKERS else steps


TEXT_TO_3D = Pipeline(
    workspace="3d", task="Make a 3D model from a description",
    keywords=["text to 3d", "describe", "generate", "model", "prop", "character", "meshy", "figurine", "print"],
    id="text_to_3d", title="Text → 3D model", group="Generate from words", icon="cube", enhance="object",
    description="Describe a thing or a figure. It is drawn first, on a plain background, and the drawing becomes a 3D model with the "
                "engine of your choice. Figures are drawn with their arms away from the body, ready for Auto-rig and Motion → Character.",
    inputs=[],
    params=[
        Param("prompt", "Describe it", "text", "", multiline=True, placeholder="e.g. a hand-cranked brass orrery with six planets on a wooden base"),
        Param("subject", "It is", "choice", "object", choices=C(("object", "An object"), ("figure", "A figure or character, to be animated"))),
        Param("look", "Look", "choice", "real",
              choices=C(("real", "Realistic"), ("toy", "Toy: smooth and simple"), ("clay", "Clay: shape only, for printing"),
                        ("bronze", "Bronze"), ("wood", "Carved wood"), ("lowpoly", "Low-poly"))),
        Param("maker", "3D engine", "choice", "trellis2",
              choices=C(("trellis2", "TRELLIS.2: colours and materials"), ("pixal3d", "Pixal3D: colours, closest to the drawing"),
                        ("hunyuan3d", "Hunyuan3D 2.1: clean closed shape"), ("triposg", "TripoSG: detailed shape"),
                        ("partcrafter", "PartCrafter: in separate parts"), ("triposplat", "TripoSplat: Gaussian splat"))),
        *enhance_params("an exact description of the object"),
        Param("parts", "Number of parts", "int", 6, min=2, max=16, visible_if={"maker": ["partcrafter"]}),
        Param("faces", "Max triangles", "int", 200_000, min=2_000, max=2_000_000, step=2_000, visible_if={"maker": [*MESH_MAKERS, "partcrafter"]}),
        Param("texture", "Colours", "choice", "none", visible_if={"maker": ["hunyuan3d", "triposg"]},
              choices=C(("none", "None: shape only"), ("trellis2", "Painted by TRELLIS.2"))),
        Param("texture_size", "Texture size", "choice", 2048, advanced=True, choices=C((1024, "1024"), (2048, "2048"), (4096, "4096"))),
        Param("model", "Drawing model", "choice", "auto", advanced=True,
              choices=C(("auto", "Automatic: the best one downloaded"), ("klein", "FLUX.2 klein 4B"), ("zimage", "Z-Image Turbo"),
                        ("qwen", "Qwen-Image 2512"))),
        Param("seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True, help="Another number gives another drawing and model."),
        Param("export_cad", "Also export CAD files (STEP/STL)", "bool", False, visible_if={"maker": MESH_MAKERS}),
        *cad_params({"export_cad": [True]}),
        *game_params({"maker": MESH_MAKERS}),
    ],
    outputs="picture/*.png and the 3D model (GLB or splat)",
    notes=["To choose among several drawings first: make them with Text → Image, then ‘Send to…’ an image → 3D tool."],
    _validate=lambda inputs, params: _need_prompt(params, 3, "Describe the object first."),
    _build=_text_3d_build, _requirements=lambda i, p: reqs_of(_text_3d_build(i, p)),
)


def _scene_build(inputs, params):
    steps = []
    if not _items(inputs, "image"):
        around = params["view"] != "flat"
        steps = [*enhance_steps("place" if around else "image", params),
                 StepSpec("paint", "Paint the 360° picture" if around else "Paint the view", "diffusion", "image_generate",
                          {"ratio": "360" if around else "3:2", "variants": 1, "steps": 0, "style": "none", "model": "auto", "out_dir": "picture"},
                          weight=2, **image_models("auto", panorama=around))]
        if params["sharpen"]:
            steps.append(StepSpec("upscale", "Sharpen it 2×", "diffusion", "image_upscale", {"factor": 2, "kind": "photo", "seamless": around},
                                  weight=0.6, models=["realesrgan-x4plus"]))
    return steps + [StepSpec("scene", "Give it depth", "diffusion", "picture_to_scene", {}, weight=2,
                             models=["moge2", *(["big-lama"] if params["fill_behind"] else [])])]


def _validate_scene(inputs: dict, params: dict) -> None:
    if not _items(inputs, "image"):
        _need_prompt(params, 3, "Add a picture, or describe the place.")


PICTURE_TO_SCENE = Pipeline(
    workspace="3d", task="Step into a 360° picture, a photo or a described place",
    keywords=["360", "panorama", "world", "scene", "vr", "quest", "place", "diorama", "depth", "parallax", "moge", "hunyuanworld", "environment"],
    id="picture_to_scene", title="360° picture or words → 3D place", group="Generate from one image", icon="glasses", enhance="place",
    description="Gives a 360° picture real depth, so that a headset shows near things near and the head can move; also turns an ordinary "
                "photo or painting into a scene you can lean into. Or describe a place and it is painted first. "
                "Made as a Gaussian splat and as a light mesh for Quest and game engines.",
    inputs=[InputSpec("image", "360° picture or photo (optional)", ["image"], required=False,
                      help="A 360° picture is exactly twice as wide as high. Without a picture, describe the place below.")],
    params=[
        Param("prompt", "Or describe the place", "text", "", multiline=True,
              placeholder="e.g. inside a 1920s steam engine hall, tall arched windows, brass and green paint, morning light"),
        Param("view", "Kind", "choice", "auto",
              choices=C(("auto", "Automatic"), ("360", "All around (360°)"), ("flat", "One direction, like a photo"))),
        *enhance_params("a description of everything around the viewer"),
        Param("scene_detail", "Detail", "choice", 1536,
              choices=C((1024, "Light: about 0.4 million splats"), (1536, "Standard: about 0.8 million"), (2048, "High: about 1.4 million"),
                        (3072, "Very high: about 3 million"))),
        Param("eye_height", "Eyes above the floor", "float", 1.6, min=0, max=100, step=0.1, unit="m",
              help="360° pictures only. Sets the scale, so that the place feels its real size in a headset. 0 = keep the measured scale."),
        Param("fill_behind", "Continue the background behind near things", "bool", True,
              help="Otherwise moving the head shows gaps next to them."),
        Param("scene_mesh", "Also a light mesh (GLB)", "bool", True),
        Param("compress", "Also a compressed splat (SPZ)", "bool", True, advanced=True),
        Param("sharpen", "Sharpen a painted picture 2×", "bool", True, advanced=True),
        SEED,
    ],
    outputs="*_scene.ply, *_scene.spz and *_scene.glb",
    notes=["For looking around from one spot and moving by about half a metre, not for walking through: one picture holds no more. "
           "For a place one can walk in, film it and use Photos / video → Gaussian splat."],
    _validate=_validate_scene, _build=_scene_build, _requirements=lambda i, p: reqs_of(_scene_build(i, p)),
)


ENHANCE_KINDS = C(("image", "A picture"), ("object", "An object for 3D"), ("place", "A 360° place"), ("edit", "A change to a picture"), ("video", "A video clip"), ("song", "A song"),
                  ("cad", "A CAD part"), ("svg", "A vector drawing"), ("svg-shapes", "A small drawing for OmniSVG"), ("sound", "A sound effect"), ("motion", "A body movement"))
IMPROVE_PROMPT = Pipeline(
    workspace="graphics", task="Turn a rough idea into a detailed prompt",
    keywords=["prompt", "enhance", "improve", "expand", "ideas", "lyrics", "llm", "gemma", "write"],
    id="improve_prompt", title="Improve a prompt (local AI)", group="Writing", icon="sparkles",
    description="Write a few words in any language; a local language model turns them into what the chosen tool works "
                "best with: a detailed picture or video prompt, full lyrics and style for a song, or a complete "
                "specification for a part. The ✨ button in the other tools does the same and fills in their form.",
    inputs=[InputSpec("image", "First picture of a video (optional)", ["image"], required=False,
                      help="Only for ‘A video clip’: the description then starts from what the picture shows.")],
    params=[
        Param("enhance_kind", "What it is for", "choice", "image", choices=ENHANCE_KINDS),
        Param("prompt", "Your idea", "text", "", multiline=True, placeholder="e.g. our dinosaur gallery at night, for a poster"),
        Param("language", "Lyrics in", "choice", "auto", choices=[], visible_if={"enhance_kind": ["song"]}),
        Param("duration", "Song length", "int", 0, min=0, max=600, step=5, unit="s", visible_if={"enhance_kind": ["song"]},
              help="0 = automatic"),
        Param("llm_model", "Model", "choice", "auto", choices=LLM_CHOICES),
        Param("style", "Picture style", "choice", "none", choices=IMAGE_STYLES, visible_if={"enhance_kind": ["image"]}),
        Param("seconds", "Clip length", "int", 5, min=1, max=60, unit="s", visible_if={"enhance_kind": ["video"]}),
        Param("mode", "Song from", "choice", "describe", advanced=True, visible_if={"enhance_kind": ["song"]},
              choices=C(("describe", "A description"), ("lyrics", "My lyrics and a style"), ("instrumental", "Instrumental"))),
        Param("lyrics", "Lyrics", "text", "", multiline=True, visible_if={"mode": ["lyrics"]}),
        Param("bpm", "Tempo", "int", 0, min=0, max=300, unit="BPM", advanced=True, visible_if={"enhance_kind": ["song"]}),
        Param("key", "Key", "text", "", advanced=True, visible_if={"enhance_kind": ["song"]}),
        Param("time_signature", "Time signature", "choice", "auto", advanced=True, visible_if={"enhance_kind": ["song"]},
              choices=C(("auto", "Automatic"), ("4", "4/4"), ("3", "3/4"), ("6", "6/8"), ("2", "2/4"))),
        Param("enhance_seed", "Seed", "int", 42, min=0, max=2**31 - 1, advanced=True, help="Change it for another version."),
    ],
    outputs="prompt/improved.txt",
    _build=lambda inputs, params: [StepSpec("enhance", "Improve the prompt", "llm", "enhance_prompt", {}, weight=1,
                                            models=llm_models(params["llm_model"],
                                                              "code" if params["enhance_kind"] in ("cad", "svg", "svg-shapes") else "write"))],
    _requirements=lambda inputs, params: [("llm", llm_models(params["llm_model"], "write"))],
    _validate=lambda inputs, params: _need_prompt(params, 3, "Write your idea first; a few words are enough."),
)
IMPROVE_PROMPT.params[2].choices = SONG_LANGS

CATALOG: dict[str, Pipeline] = {p.id: p for p in (PHOTOS_TO_SPLAT, IMAGE_TO_MESH, IMAGE_TO_MESH_TRIPO, IMAGE_TO_SPLAT,
                                                   STEREO, FOURD, TEXT_TO_CAD, MESH_TO_CAD, PARAMETRIC_CAD, GAME_READY,
                                                   AUTO_RIG, SCAN_OPTIMISE, SPLAT_FINISH, EXHIBIT_PACKAGE, ARCHIVE,
                                                   TEXT_TO_SVG, IMAGE_TO_SVG, TEXT_TO_SONG, SONG_EDIT,
                                                   TEXT_TO_SPEECH, TRANSCRIBE, STEMS, AUDIO_FINISH, AUDIO_MIX,
                                                   LYRIC_VIDEO, SOUND_EFFECTS, LEARN_STYLE, CLONE_VOICE,
                                                   VOICE_CHANGER, IMPROVE_PROMPT, TEXT_TO_IMAGE, EDIT_IMAGE,
                                                   FILL_IMAGE, CUTOUT, UPSCALE_IMAGE, TEXT_TO_VIDEO, UPSCALE_VIDEO,
                                                   STORY_FILM, TEXT_TO_MOTION, VIDEO_TO_MOTION, ANIMATE_CHARACTER,
                                                   VIDEO_TO_ANIMATED_3D, TEXT_TO_ANIMATED_3D, CUTOUT_VIDEO,
                                                   IMAGE_TO_MESH_PIXAL, IMAGE_TO_SHAPE_HUNYUAN, IMAGE_TO_PARTS, TEXT_TO_3D,
                                                   PICTURE_TO_SCENE)}
