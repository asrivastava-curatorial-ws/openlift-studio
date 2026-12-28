"""Find things in a picture by name: Grounding DINO (boxes from words) + SAM 2.1 (exact outlines from boxes).

Environment: diffusion (transformers, PyTorch). Models: grounding-dino, sam2 (both Apache-2.0).
"""

from __future__ import annotations

import _diffusion as d
import _ol


def find(spec, image, words: str, threshold: float = 0.35) -> tuple[list[tuple[float, float, float, float]], list[float]]:
    """Boxes (x0, y0, x1, y1) and confidences, best first."""
    torch, device, _ = d.torch_setup()
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    folder = d.need(spec, "grounding-dino", "Grounding DINO (finds things by name)")
    names = [w.strip().lower().rstrip(".") for w in words.replace(";", ",").split(",") if w.strip()]
    if not names:
        _ol.fail("Write what to look for, e.g. ‘the red bucket’.")
    proc = AutoProcessor.from_pretrained(folder)
    net = AutoModelForZeroShotObjectDetection.from_pretrained(folder).to(device).eval()
    with torch.inference_mode():
        x = proc(images=image, text=". ".join(names) + ".", return_tensors="pt").to(device)
        r = proc.post_process_grounded_object_detection(net(**x), x["input_ids"], threshold=threshold, text_threshold=0.25,
                                                        target_sizes=[(image.height, image.width)])[0]
    order = r["scores"].argsort(descending=True).tolist()
    W, H = image.size
    boxes, scores = [], []
    for i in order:
        x0, y0, x1, y1 = r["boxes"][i].tolist()
        b = (max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1))
        if b[2] - b[0] > 2 and b[3] - b[1] > 2:
            boxes.append(b)
            scores.append(float(r["scores"][i]))
    del net
    d.forget()
    keep_b, keep_s = [], []
    for b, s in zip(boxes, scores):                 # the same thing found twice
        if all(overlap(b, k) < 0.7 for k in keep_b):
            keep_b.append(b)
            keep_s.append(s)
    return keep_b, keep_s


def overlap(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / area if area > 0 else 0.0


def outline(spec, image, boxes):
    """One mask per box: a list of L images, 255 = the thing."""
    torch, device, _ = d.torch_setup()
    from PIL import Image
    from transformers import Sam2Model, Sam2Processor
    folder = d.need(spec, "sam2", "SAM 2.1 (exact outlines)")
    proc = Sam2Processor.from_pretrained(folder)
    net = Sam2Model.from_pretrained(folder).to(device).eval()
    with torch.inference_mode():
        x = proc(images=image, input_boxes=[[list(b) for b in boxes]], return_tensors="pt").to(device)
        out = net(**x, multimask_output=False)
        masks = proc.post_process_masks(out.pred_masks.cpu(), x["original_sizes"].cpu())[0]
    del net
    d.forget()
    return [Image.fromarray((m[0] > 0).numpy().astype("uint8") * 255) for m in masks]


def pick(spec, image, words: str, every: bool = True, threshold: float = 0.35):
    """One mask of everything (or only the surest thing) that matches ``words``, and how many things it holds."""
    from PIL import ImageChops
    _ol.progress(0.02, f"Looking for {words}")
    boxes, scores = find(spec, image, words, threshold)
    if not boxes:
        _ol.fail(f"‘{words}’ was not found in the picture. Use a simple name for it, or paint over it instead.")
    boxes = boxes if every else boxes[:1]
    _ol.log("Found: " + ", ".join(f"{s:.0%} at {tuple(round(v) for v in b)}" for b, s in zip(boxes, scores)))
    mask = None
    for m in outline(spec, image, boxes[:12]):
        mask = m if mask is None else ImageChops.lighter(mask, m)
    return mask, len(boxes)
