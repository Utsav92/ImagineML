"""Pure image operations: masks, compositing, outpaint canvases, provenance."""
import json

from PIL import Image, ImageChops, ImageDraw, ImageFilter
from PIL.PngImagePlugin import PngInfo

DIRECTIONS = ("left", "right", "top", "bottom")


def snap(value: int, multiple: int) -> int:
    return max(multiple, round(value / multiple) * multiple)


def fit_size(width: int, height: int, max_side: int, multiple: int) -> tuple[int, int]:
    """Aspect-preserving size, long side capped, both sides snapped to the model's multiple."""
    scale = min(1.0, max_side / max(width, height))
    return snap(int(width * scale), multiple), snap(int(height * scale), multiple)


def prepare_mask(mask: Image.Image, size, expand=0, feather=0, invert=False) -> Image.Image:
    """White = regenerate. Expand grows the region; feather only softens inwards of the grown edge."""
    m = mask.convert("L").resize(size, Image.NEAREST).point(lambda v: 255 if v > 127 else 0)
    if invert:
        m = ImageChops.invert(m)
    if expand > 0:
        m = m.filter(ImageFilter.MaxFilter(2 * expand + 1))
    if feather > 0:
        soft = m.filter(ImageFilter.GaussianBlur(feather))
        m = ImageChops.darker(soft, m)  # pixels outside the hard mask stay exactly 0
    return m


def composite(original: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    """Pixels where mask == 0 are copied from the original unchanged."""
    original = original.convert("RGB")
    generated = generated.convert("RGB").resize(original.size, Image.LANCZOS)
    return Image.composite(generated, original, mask)


def rect_mask(size, box) -> Image.Image:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rectangle(box, fill=255)
    return m


def outpaint_canvas(image: Image.Image, pads: dict, overlap: int = 32):
    """Returns (canvas, mask). New area is seeded with stretched edge colours so the model has context."""
    image = image.convert("RGB")
    left, right, top, bottom = (int(pads.get(d, 0)) for d in DIRECTIONS)
    if min(left, right, top, bottom) < 0 or left + right + top + bottom == 0:
        raise ValueError("outpaint needs at least one positive pad and no negative pads")
    w, h = image.size
    size = (w + left + right, h + top + bottom)
    canvas = image.resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(24))
    canvas.paste(image, (left, top))
    keep = [left + (overlap if left else 0), top + (overlap if top else 0),
            left + w - 1 - (overlap if right else 0), top + h - 1 - (overlap if bottom else 0)]
    mask = Image.new("L", size, 255)
    ImageDraw.Draw(mask).rectangle(keep, fill=0)
    if overlap:
        mask = mask.filter(ImageFilter.GaussianBlur(overlap / 3))
    core = [left + overlap, top + overlap, left + w - 1 - overlap, top + h - 1 - overlap]
    if core[0] < core[2] and core[1] < core[3]:
        ImageDraw.Draw(mask).rectangle(core, fill=0)
    return canvas, mask


def save_with_provenance(image: Image.Image, path, record: dict) -> None:
    info = PngInfo()
    info.add_text("imagineml", json.dumps({"ai_generated": True, **record}, default=str))
    image.save(path, pnginfo=info)


def read_provenance(path) -> dict | None:
    with Image.open(path) as im:
        raw = im.info.get("imagineml")
    return json.loads(raw) if raw else None
