"""A small, strict glTF 2.0 (GLB) writer for one textured mesh.

Written for the scan optimiser: positions, normals, UVs, a base-colour and a normal texture, optional Draco
geometry compression (KHR_draco_mesh_compression, via DracoPy) and WebP textures (EXT_texture_webp).
UVs come in trimesh's convention (v up) and are flipped to glTF's (v down) here.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

FLOAT, UINT32 = 5126, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def encode_image(img, fmt: str, quality: int = 90, lossless: bool = False) -> tuple[bytes, str]:
    buf = io.BytesIO()
    fmt = fmt.lower()
    if fmt == "webp":
        img.save(buf, "WEBP", quality=quality, lossless=lossless, method=4)
        return buf.getvalue(), "image/webp"
    if fmt in ("jpg", "jpeg"):
        img.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True, subsampling=0 if quality >= 90 else 2)
        return buf.getvalue(), "image/jpeg"
    img.save(buf, "PNG", compress_level=6)
    return buf.getvalue(), "image/png"


class _Bin:
    def __init__(self):
        self.data = bytearray()
        self.views: list[dict] = []

    def add(self, payload: bytes, target: int | None = None) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(payload)}
        if target:
            view["target"] = target
        self.data += payload
        self.views.append(view)
        return len(self.views) - 1


def write_glb(path: str | Path, vertices, faces, normals=None, uvs=None, colors=None, base_image=None,
              normal_image=None, image_format: str = "jpeg", quality: int = 90, draco: bool = False,
              roughness: float = 0.9, metallic: float = 0.0, name: str = "mesh", generator: str = "OpenLift Studio",
              extras: dict | None = None) -> dict:
    v = np.ascontiguousarray(vertices, np.float32)
    f = np.ascontiguousarray(faces, np.uint32).reshape(-1, 3)
    n = np.ascontiguousarray(normals, np.float32) if normals is not None else None
    uv = None
    if uvs is not None:
        uv = np.ascontiguousarray(np.asarray(uvs, np.float32).copy())
        uv[:, 1] = 1.0 - uv[:, 1]
    col = np.ascontiguousarray(colors, np.uint8)[:, :4] if colors is not None else None
    b = _Bin()
    accessors: list[dict] = []
    used: list[str] = []
    required: list[str] = []
    prim: dict = {"attributes": {}, "mode": 4}

    def accessor(count, ctype, atype, view=None, mn=None, mx=None, normalized=False):
        a = {"componentType": ctype, "count": int(count), "type": atype}
        if view is not None:
            a["bufferView"] = view
        if mn is not None:
            a["min"], a["max"] = [float(x) for x in mn], [float(x) for x in mx]
        if normalized:
            a["normalized"] = True
        accessors.append(a)
        return len(accessors) - 1

    if draco:
        import DracoPy
        blob = DracoPy.encode(v.astype(np.float64), f, quantization_bits=14, compression_level=7,
                              tex_coord=uv.astype(np.float64) if uv is not None else None,
                              normals=n.astype(np.float64) if n is not None else None,
                              colors=np.ascontiguousarray(col[:, :3]) if col is not None else None)
        dec = DracoPy.decode(blob)
        nv, nf = len(dec.points), len(np.asarray(dec.faces).reshape(-1, 3))
        # DracoPy 1.5 numbers the attributes colour, UV, normal, then position (checked with three.js's decoder)
        ids, nxt = {}, 0
        for key, arr in (("COLOR_0", col), ("TEXCOORD_0", uv), ("NORMAL", n)):
            if arr is not None:
                ids[key] = nxt
                nxt += 1
        ids["POSITION"] = nxt
        dv = b.add(blob)
        prim["extensions"] = {"KHR_draco_mesh_compression": {"bufferView": dv, "attributes": ids}}
        used.append("KHR_draco_mesh_compression")
        required.append("KHR_draco_mesh_compression")
        dp = np.asarray(dec.points, np.float32)
        prim["attributes"]["POSITION"] = accessor(nv, FLOAT, "VEC3", None, dp.min(0), dp.max(0))
        if col is not None:
            prim["attributes"]["COLOR_0"] = accessor(nv, 5121, "VEC3", normalized=True)
        if uv is not None:
            prim["attributes"]["TEXCOORD_0"] = accessor(nv, FLOAT, "VEC2")
        if n is not None:
            prim["attributes"]["NORMAL"] = accessor(nv, FLOAT, "VEC3")
        prim["indices"] = accessor(nf * 3, UINT32, "SCALAR")
    else:
        prim["attributes"]["POSITION"] = accessor(len(v), FLOAT, "VEC3", b.add(v.tobytes(), ARRAY_BUFFER), v.min(0), v.max(0))
        if n is not None:
            prim["attributes"]["NORMAL"] = accessor(len(n), FLOAT, "VEC3", b.add(n.tobytes(), ARRAY_BUFFER))
        if uv is not None:
            prim["attributes"]["TEXCOORD_0"] = accessor(len(uv), FLOAT, "VEC2", b.add(uv.tobytes(), ARRAY_BUFFER))
        if col is not None:
            prim["attributes"]["COLOR_0"] = accessor(len(col), 5121, "VEC4", b.add(col.tobytes(), ARRAY_BUFFER), normalized=True)
        prim["indices"] = accessor(f.size, UINT32, "SCALAR", b.add(f.tobytes(), ELEMENT_ARRAY_BUFFER))

    images, textures = [], []
    sizes = {}

    def texture(img, lossless=False) -> int:
        data, mime = encode_image(img, image_format, quality, lossless)
        sizes[len(images)] = len(data)
        images.append({"bufferView": b.add(data), "mimeType": mime})
        if mime == "image/webp":
            textures.append({"sampler": 0, "extensions": {"EXT_texture_webp": {"source": len(images) - 1}}})
            if "EXT_texture_webp" not in used:
                used.append("EXT_texture_webp")
                required.append("EXT_texture_webp")
        else:
            textures.append({"sampler": 0, "source": len(images) - 1})
        return len(textures) - 1

    pbr: dict = {"metallicFactor": float(metallic), "roughnessFactor": float(roughness)}
    material: dict = {"name": f"{name}_material", "pbrMetallicRoughness": pbr, "doubleSided": False}
    if base_image is not None:
        pbr["baseColorTexture"] = {"index": texture(base_image)}
    elif col is None:
        pbr["baseColorFactor"] = [0.8, 0.8, 0.8, 1.0]
    if normal_image is not None:
        # JPEG blocks show as bumps in normal maps: store them as PNG, or WebP at high quality
        fmt_saved = image_format
        if image_format in ("jpg", "jpeg"):
            image_format = "png"
        material["normalTexture"] = {"index": texture(normal_image, lossless=False)}
        image_format = fmt_saved
    prim["material"] = 0

    gltf: dict = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [prim]}],
        "materials": [material],
        "accessors": accessors,
        "bufferViews": b.views,
        "buffers": [{"byteLength": 0}],
    }
    if images:
        gltf["images"], gltf["textures"] = images, textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    if used:
        gltf["extensionsUsed"] = used
    if required:
        gltf["extensionsRequired"] = required
    if extras:
        gltf["asset"]["extras"] = extras
    while len(b.data) % 4:
        b.data.append(0)
    gltf["buffers"][0]["byteLength"] = len(b.data)
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(b.data)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))
        fh.write(js)
        fh.write(struct.pack("<II", len(b.data), 0x004E4942))
        fh.write(bytes(b.data))
    return {"bytes": total, "texture_bytes": sum(sizes.values()), "vertices": int(len(v)), "triangles": int(len(f)),
            "draco": bool(draco), "image_format": image_format}
