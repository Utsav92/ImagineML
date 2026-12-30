"""LoRA training for SD-Turbo's UNet on MPS, with validation loss, checkpoints and resume."""
import gc
import json
import random
from pathlib import Path

from PIL import Image, ImageOps

from . import registry
from .engine import Cancelled

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def average_hash(image: Image.Image) -> int:
    px = list(image.convert("L").resize((8, 8), Image.LANCZOS).getdata())
    mean = sum(px) / 64
    return sum(1 << i for i, v in enumerate(px) if v > mean)


def load_dataset(folder, min_side=256) -> tuple[list[dict], list[str]]:
    """Images with same-named .txt captions. Skips small, captionless and near-duplicate files."""
    items, skipped, hashes = [], [], []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        caption = path.with_suffix(".txt")
        with Image.open(path) as im:
            if min(im.size) < min_side:
                skipped.append(f"{path.name}: smaller than {min_side}px")
                continue
            h = average_hash(im)
        if not caption.exists() or not caption.read_text().strip():
            skipped.append(f"{path.name}: no caption")
        elif any(bin(h ^ other).count("1") <= 2 for other in hashes):
            skipped.append(f"{path.name}: near-duplicate")
        else:
            hashes.append(h)
            items.append({"image": str(path), "caption": caption.read_text().strip()})
    return items, skipped


def split(items: list, val_fraction=0.15, seed=0) -> tuple[list, list]:
    order = items[:]
    random.Random(seed).shuffle(order)
    n = max(1, round(len(order) * val_fraction)) if len(order) > 2 else 0
    return order[n:], order[:n]


def train(p: dict, progress=lambda s, t, loss: None, cancelled=lambda: False) -> dict:
    if not p.get("consent"):
        raise PermissionError("set consent=true to confirm you own or are authorised to train on these images")
    items, skipped = load_dataset(p["dataset"])
    if len(items) < 3:
        raise ValueError(f"need at least 3 usable captioned images, found {len(items)}; skipped: {skipped}")

    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from diffusers.utils import convert_state_dict_to_diffusers
    from transformers import CLIPTextModel, CLIPTokenizer

    base = registry.local_path("sd-turbo")
    out = Path(p["output"])
    out.mkdir(parents=True, exist_ok=True)
    seed, steps = int(p.get("seed", 0)), int(p.get("steps", 200))
    rank, res = int(p.get("rank", 4)), int(p.get("resolution", 512))
    every = int(p.get("checkpoint_every", 50))
    torch.manual_seed(seed)
    train_set, val_set = split(items, seed=seed)

    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", variant="fp16", torch_dtype=torch.float32).to("mps")
    tok = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    enc = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", variant="fp16",
                                        torch_dtype=torch.float32).to("mps")

    @torch.no_grad()
    def encode(item):  # latents and text embeddings are cached once, then the encoders are freed
        im = ImageOps.fit(Image.open(item["image"]).convert("RGB"), (res, res), Image.LANCZOS)
        x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(res, res, 3)
        x = x.permute(2, 0, 1)[None].float().to("mps") / 127.5 - 1
        z = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
        ids = tok(item["caption"], padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to("mps")
        return z, enc(ids)[0]

    train_cache, val_cache = [encode(i) for i in train_set], [encode(i) for i in val_set]
    del vae, enc
    gc.collect()
    torch.mps.empty_cache()

    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", variant="fp16",
                                                torch_dtype=torch.float32).to("mps")
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=int(p.get("alpha", rank)), init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    unet.enable_gradient_checkpointing()
    unet.train()
    params = [x for x in unet.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(p.get("learning_rate", 1e-4)),
                            weight_decay=float(p.get("weight_decay", 0.01)))
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

    start = 0
    state_file = out / "checkpoint.pt"
    if p.get("resume") and state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(unet, state["lora"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]

    def loss_for(z, text, generator):
        noise = torch.randn(z.shape, generator=generator).to("mps")
        t = torch.randint(0, 1000, (1,), generator=generator).to("mps")
        pred = unet(noise_scheduler.add_noise(z, noise, t), t, text).sample
        return torch.nn.functional.mse_loss(pred, noise)

    @torch.no_grad()
    def validate():  # fixed noise and timesteps, so before/after are comparable
        if not val_cache:
            return None
        g = torch.Generator().manual_seed(1234)
        return sum(loss_for(z, e, g).item() for z, e in val_cache for _ in range(4)) / (4 * len(val_cache))

    def save(step):
        lora = get_peft_model_state_dict(unet)
        torch.save({"lora": lora, "optimizer": opt.state_dict(), "step": step}, state_file)
        StableDiffusionPipeline.save_lora_weights(out, unet_lora_layers=convert_state_dict_to_diffusers(lora),
                                                  safe_serialization=True)

    before = validate()
    g = torch.Generator().manual_seed(seed + start)
    losses, step = [], start
    for step in range(start + 1, steps + 1):
        z, text = train_cache[(step - 1) % len(train_cache)]
        loss = loss_for(z, text, g)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % 10 == 0 or step == steps:
            progress(step, steps, round(losses[-1], 4))
        if step % every == 0 or step == steps or cancelled():
            save(step)
        if cancelled():
            raise Cancelled()

    report = {"adapter": str(out), "steps": step, "rank": rank, "resolution": res, "train_images": len(train_set),
              "val_images": len(val_set), "skipped": skipped, "val_loss_before": before,
              "val_loss_after": validate(), "mean_train_loss_last_20": sum(losses[-20:]) / max(1, len(losses[-20:]))}
    (out / "training_report.json").write_text(json.dumps(report, indent=2))
    del unet, opt
    gc.collect()
    torch.mps.empty_cache()
    return report
