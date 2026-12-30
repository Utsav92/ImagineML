"""Segmentation (SAM 2.1), depth (Depth Anything V2) and CLIP similarity. Cached weights only."""
import gc
from functools import lru_cache

import torch
from PIL import Image

from . import registry

SAM = "facebook/sam2.1-hiera-tiny"
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"
CLIP = "openai/clip-vit-base-patch32"


def _path(repo):
    path = registry.snapshot(repo)
    if path is None:
        raise FileNotFoundError(f"{repo} is not in the local cache; download it first")
    return path


@lru_cache(maxsize=1)
def _sam():
    from transformers import Sam2Model, Sam2Processor
    p = _path(SAM)
    return Sam2Processor.from_pretrained(p), Sam2Model.from_pretrained(p).to("mps").eval()


def segment(image_path: str, out_path: str, point=None, box=None) -> dict:
    """Click (point=[x,y]) or box=[x0,y0,x1,y1] in image pixels -> mask PNG."""
    if point is None and box is None:
        raise ValueError("segment needs a point or a box")
    processor, model = _sam()
    image = Image.open(image_path).convert("RGB")
    kw = {}
    if point is not None:
        kw.update(input_points=[[[list(map(float, point))]]], input_labels=[[[1]]])
    if box is not None:
        kw.update(input_boxes=[[list(map(float, box))]])
    inputs = processor(images=image, return_tensors="pt", **kw).to("mps")
    with torch.inference_mode():
        out = model(**inputs)
    masks = processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][0]
    scores = out.iou_scores[0, 0].cpu()
    best = int(scores.argmax())
    mask = Image.fromarray((masks[best].numpy() > 0).astype("uint8") * 255, "L")
    mask.save(out_path)
    return {"mask": out_path, "score": round(float(scores[best]), 4), "box": mask.getbbox()}


def depth(image_path: str, out_path: str) -> dict:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    p = _path(DEPTH)
    processor = AutoImageProcessor.from_pretrained(p)
    model = AutoModelForDepthEstimation.from_pretrained(p).to("mps").eval()
    image = Image.open(image_path).convert("RGB")
    with torch.inference_mode():
        d = model(**processor(images=image, return_tensors="pt").to("mps")).predicted_depth
    d = torch.nn.functional.interpolate(d[None], size=image.size[::-1], mode="bicubic")[0, 0]
    d = ((d - d.min()) / (d.max() - d.min() + 1e-8) * 255).byte().cpu().numpy()
    Image.fromarray(d, "L").save(out_path)
    del model
    gc.collect()
    return {"depth": out_path}


@lru_cache(maxsize=1)
def _clip():
    from transformers import CLIPModel, CLIPProcessor
    p = _path(CLIP)
    return CLIPProcessor.from_pretrained(p), CLIPModel.from_pretrained(p).eval()


def _embed_image(path):
    processor, model = _clip()
    with torch.inference_mode():
        pixels = processor(images=Image.open(path).convert("RGB"), return_tensors="pt")["pixel_values"]
        e = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
    return torch.nn.functional.normalize(e, dim=-1)


def image_similarity(a: str, b: str) -> float:
    """CLIP cosine similarity. A visual-resemblance proxy, NOT an identity verification metric."""
    return float((_embed_image(a) * _embed_image(b)).sum())


def text_similarity(image_path: str, text: str) -> float:
    processor, model = _clip()
    with torch.inference_mode():
        t = processor(text=[text], return_tensors="pt", truncation=True)
        e = model.text_projection(model.text_model(**t).pooler_output)
    return float((_embed_image(image_path) * torch.nn.functional.normalize(e, dim=-1)).sum())
