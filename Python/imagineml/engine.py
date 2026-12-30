"""Unified inference. One heavy pipeline is resident at a time; switching unloads the other."""
import gc
import random
import time
import uuid
from pathlib import Path

from PIL import Image

from . import imageops, registry
from .store import ProjectStore


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self, project_dir):
        self.store = ProjectStore(project_dir)
        self.loaded: str | None = None
        self.pipe = None
        self.lora: str | None = None
        self._progress = lambda step, total: None
        self._cancelled = lambda: False
        self._total = 1
        self._step = 0

    # ---- model lifecycle -------------------------------------------------
    def unload(self):
        if self.loaded is None:
            return
        family, self.pipe, self.loaded, self.lora = self.loaded, None, None, None
        gc.collect()
        if family == "sd-turbo":
            import torch
            torch.mps.empty_cache()
        else:
            import mlx.core as mx
            mx.clear_cache()

    def _load(self, model_id: str, edit: bool) -> str:
        key = model_id if model_id == "sd-turbo" else f"{model_id}:{'edit' if edit else 'txt'}"
        if self.loaded == key:
            return key
        path = registry.local_path(model_id)
        if path is None:
            raise FileNotFoundError(f"{model_id} is not in the local cache; download it first")
        self.unload()
        if model_id == "sd-turbo":
            import torch
            from diffusers import AutoPipelineForText2Image
            if not torch.backends.mps.is_available():
                raise RuntimeError("PyTorch MPS is unavailable")
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                path, torch_dtype=torch.float16, variant="fp16", local_files_only=True).to("mps")
            self.pipe.set_progress_bar_config(disable=True)
        else:
            from mflux.models.flux2.variants import Flux2Klein, Flux2KleinEdit
            self.pipe = (Flux2KleinEdit if edit else Flux2Klein)(model_path=path)
            self.pipe.callbacks.register(self)
        self.loaded = key
        return key

    # ---- progress / cancellation -----------------------------------------
    def _tick(self):
        self._step += 1
        self._progress(self._step, self._total)
        if self._cancelled():
            raise Cancelled()

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps):  # mflux callback
        self._tick()

    def _diffusers_step(self, pipe, step, timestep, kwargs):
        self._tick()
        return kwargs

    # ---- backends ----------------------------------------------------------
    def _set_lora(self, lora: str | None):
        if lora == self.lora:
            return
        if self.lora:
            self.pipe.unload_lora_weights()
            self.lora = None
        if lora:
            self.pipe.load_lora_weights(lora)
            self.lora = lora

    def _sd(self, p, seed, width, height, init=None, mask=None):
        import torch
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForInpainting
        self._load("sd-turbo", False)
        self._set_lora(p.get("lora"))
        steps = int(p.get("steps") or 2)
        guidance = float(p.get("guidance") or 0.0)
        strength = float(p.get("strength") or 0.6)
        kw = dict(prompt=p["prompt"], guidance_scale=guidance,
                  generator=torch.Generator("cpu").manual_seed(seed), callback_on_step_end=self._diffusers_step)
        if p.get("negative_prompt") and guidance > 1:
            kw["negative_prompt"] = p["negative_prompt"]
        pipe = self.pipe
        if init is not None:
            if not 0 < strength <= 1:
                raise ValueError("strength must be in (0, 1]")
            steps = max(steps, int(1 / strength) + 1)
            kw.update(image=init.resize((width, height), Image.LANCZOS), strength=strength)
            if mask is not None:
                pipe = AutoPipelineForInpainting.from_pipe(self.pipe)
                kw.update(mask_image=mask.resize((width, height)), width=width, height=height)
            else:
                pipe = AutoPipelineForImage2Image.from_pipe(self.pipe)
            pipe.set_progress_bar_config(disable=True)
            self._total = min(int(steps * strength), steps) or 1
        else:
            kw.update(width=width, height=height)
            self._total = steps
        image = pipe(num_inference_steps=steps, **kw).images[0]
        torch.mps.synchronize()
        return image, {"steps": steps, "guidance": guidance}

    def _flux(self, p, seed, width, height, references):
        import mlx.core as mx
        self._load("flux2-klein-4b", bool(references))
        steps = int(p.get("steps") or 4)
        self._total = steps
        mx.reset_peak_memory()
        kw = dict(seed=seed, prompt=p["prompt"], num_inference_steps=steps, width=width, height=height)
        if references:
            kw["image_paths"] = references
        image = self.pipe.generate_image(**kw).image
        return image, {"steps": steps, "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 3)}

    # ---- public entry ------------------------------------------------------
    def generate(self, p: dict, progress=None, cancelled=None) -> dict:
        self._progress = progress or (lambda s, t: None)
        self._cancelled = cancelled or (lambda: False)
        self._step = 0
        model_id, mode = p.get("model", "sd-turbo"), p.get("mode", "txt2img")
        if model_id not in registry.MANIFESTS:
            raise ValueError(f"unknown model {model_id}")
        m = registry.MANIFESTS[model_id]
        if mode not in m["modes"]:
            raise ValueError(f"{m['title']} does not support {mode}; it supports {m['modes']}")
        if not str(p.get("prompt", "")).strip():
            raise ValueError("prompt is empty")
        refs = [str(Path(r)) for r in p.get("references") or []]
        if len(refs) > m["max_references"]:
            raise ValueError(f"{m['title']} accepts at most {m['max_references']} reference images")
        for r in refs:
            if not Path(r).is_file():
                raise FileNotFoundError(r)
        seed = int(p["seed"]) if p.get("seed") is not None else random.randrange(2**31)

        source = Image.open(p["image"]).convert("RGB") if p.get("image") else None
        if mode in ("img2img", "edit", "inpaint", "outpaint") and source is None and not refs:
            raise ValueError(f"{mode} needs an input image")
        mask = None
        if mode == "inpaint":
            if not p.get("mask") or source is None:
                raise ValueError("inpaint needs an image and a mask")
            mask = imageops.prepare_mask(Image.open(p["mask"]), source.size, int(p.get("expand", 4)),
                                         int(p.get("feather", 6)), bool(p.get("invert", False)))
        if mode == "outpaint":
            if source is None:
                raise ValueError("outpaint needs an image")
            source, mask = imageops.outpaint_canvas(source, p.get("pads") or {})

        base = source or (Image.open(refs[0]) if mode == "edit" else None)
        if base is not None:
            width, height = imageops.fit_size(*base.size, m["max_side"], m["size_multiple"])
        else:
            width = imageops.snap(int(p.get("width") or m["default_side"]), m["size_multiple"])
            height = imageops.snap(int(p.get("height") or m["default_side"]), m["size_multiple"])
            if max(width, height) > m["max_side"] * 1.5 or width * height > m["max_side"] ** 2:
                raise ValueError(f"{width}x{height} exceeds the {m['max_side']}^2 pixel budget")

        started = time.perf_counter()
        temp = None
        try:
            if model_id == "sd-turbo":
                image, info = self._sd(p, seed, width, height, source, mask)
            else:
                references = list(refs)
                if source is not None:
                    temp = self.store.folder / f".input-{uuid.uuid4().hex}.png"
                    source.save(temp)
                    references.insert(0, str(temp))
                if len(references) > m["max_references"]:
                    raise ValueError("input image plus references exceed the model limit")
                image, info = self._flux(p, seed, width, height, references)
        finally:
            if temp:
                temp.unlink(missing_ok=True)

        composited = mask is not None
        if composited:
            image = imageops.composite(source, image, mask)
        record = {k: v for k, v in p.items() if v not in (None, "", [])}
        record.update(info, model=model_id, mode=mode, seed=seed, width=image.width, height=image.height,
                      backend=m["backend"], seconds=round(time.perf_counter() - started, 3),
                      composited_over_original=composited)
        out = self.store.folder / "outputs" / f"{int(time.time())}-{uuid.uuid4().hex[:8]}.png"
        imageops.save_with_provenance(image, out, record)
        self.store.add(str(out), record)
        return {"output": str(out), "record": record}
