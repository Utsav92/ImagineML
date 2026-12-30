"""Render an explainer of one real FLUX.2 klein generation: text -> noise -> denoise -> decode -> pixels.

Every picture and number comes from tensors captured in this run. Usage:
    make_split.py OUT.mp4   (two generations, top and bottom)
"""
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from imagineml import registry
from mflux.models.flux2.variants import Flux2Klein
from mflux.models.common.config.config import Config

OUT = sys.argv[1]
RUNS = [("a red fox in a snowy forest, golden hour photograph", 93),          # top
        ("a cozy wooden house by a mountain lake at sunrise", 7)]           # bottom
SIZE, STEPS, W, H, FPS = 768, 4, 1920, 1080, 30

model = Flux2Klein(model_path=registry.local_path("flux2-klein-4b"))
config = Config(model_config=model.model_config, num_inference_steps=STEPS, height=SIZE, width=SIZE,
                guidance=1.0, scheduler="flow_match_euler_discrete")

tok = model.tokenizers["qwen3"]
hf = getattr(tok, "tokenizer", tok)
def decode(packed, lh, lw):
    x = packed.reshape(1, lh, lw, packed.shape[-1]).transpose(0, 3, 1, 2)
    y = model.vae.decode_packed_latents(x, tiling_config=model.tiling_config)
    y = np.array(y.astype(mx.float32))
    y = y[0, :, 0] if y.ndim == 5 else y[0]
    return (np.clip(y.transpose(1, 2, 0) / 2 + 0.5, 0, 1) * 255).astype(np.uint8)


def capture(PROMPT, SEED):
    enc = tok.tokenize(PROMPT)
    ids = np.array(enc.input_ids)[0]
    ids = ids[: int(np.array(enc.attention_mask)[0].sum())]
    words = [hf.decode([int(i)]) for i in ids]

    embeds, text_ids, _, _ = model._encode_prompt_pair(prompt=PROMPT, negative_prompt=" ", guidance=1.0)
    latents, latent_ids, lh, lw = model._prepare_generation_latents(seed=SEED, config=config)
    predict = model._predict(model.transformer)


    sigmas = [float(s) for s in np.array(config.scheduler.sigmas)]
    states, velocities = [latents], []
    for t in config.time_steps:
        v = predict(latents=latents, latent_ids=latent_ids, prompt_embeds=embeds, text_ids=text_ids,
                    negative_prompt_embeds=None, negative_text_ids=None, guidance=1.0,
                    timestep=config.scheduler.timesteps[t])
        latents = config.scheduler.step(noise=v, timestep=t, latents=latents, sigmas=config.scheduler.sigmas)
        mx.eval(latents, v)
        states.append(latents)
        velocities.append(v)

    # Points on the straight segment of each Euler step, plus the model's clean-image estimate x0 = x - sigma*v.
    SUB = 8
    path = []  # (step, fraction, sigma, decoded x_t)
    for k in range(STEPS):
        for j in range(SUB):
            f = j / SUB
            z = states[k] * (1 - f) + states[k + 1] * f
            path.append((k, f, sigmas[k] * (1 - f) + sigmas[k + 1] * f, decode(z, lh, lw)))
    final = decode(states[-1], lh, lw)
    path.append((STEPS - 1, 1.0, sigmas[-1], final))
    guesses = [decode(states[k] - sigmas[k] * velocities[k], lh, lw) for k in range(STEPS)]

    # Encode: push the final pixels back through the VAE encoder, then decode again.
    pix = mx.array(final.astype(np.float32).transpose(2, 0, 1)[None] / 127.5 - 1)
    z = model.vae.encode(pix)
    if z.ndim == 5:
        z = z[:, :, 0]
    mx.eval(z)
    rec = np.array(model.vae.decode(z).astype(mx.float32))
    rec = rec[0, :, 0] if rec.ndim == 5 else rec[0]
    rec = (np.clip(rec.transpose(1, 2, 0) / 2 + 0.5, 0, 1) * 255).astype(np.uint8)
    mae = float(np.abs(rec.astype(float) - final.astype(float)).mean())

    # Forward process (what a trainer would feed the model): mix the clean latent with Gaussian noise.
    eps = mx.random.normal(z.shape, key=mx.random.key(SEED + 1))
    forward = []
    for s in np.linspace(0, 1, 11):
        y = np.array(model.vae.decode((1 - float(s)) * z + float(s) * eps).astype(mx.float32))
        y = y[0, :, 0] if y.ndim == 5 else y[0]
        forward.append((float(s), (np.clip(y.transpose(1, 2, 0) / 2 + 0.5, 0, 1) * 255).astype(np.uint8)))

    zn = np.array(z.astype(mx.float32))[0]
    emb = np.array(embeds.astype(mx.float32))[0]
    return dict(locals())

BG, FG, DIM, ACC, BOX = (13, 16, 23), (232, 236, 244), (140, 150, 168), (255, 159, 67), (28, 33, 46)


def font(size, mono=False):
    p = "/System/Library/Fonts/Menlo.ttc" if mono else "/System/Library/Fonts/Supplemental/Arial.ttf"
    return ImageFont.truetype(p, size)


def put(img, arr, xy, size, caption=None, nearest=False):
    pic = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
    img.paste(pic.resize((size, size), Image.NEAREST if nearest else Image.LANCZOS), xy)
    if caption:
        ImageDraw.Draw(img).text((xy[0], xy[1] + size + 12), caption, font=font(26), fill=DIM)


def heat(a, lim=None):
    lim = lim or float(np.percentile(np.abs(a), 98)) or 1.0
    t = np.clip(a / lim, -1, 1)[..., None]
    mid, hot, cold = np.array([20, 24, 34.]), np.array([255, 159, 67.]), np.array([72, 169, 255.])
    return (mid + np.maximum(t, 0) * (hot - mid) + np.maximum(-t, 0) * (cold - mid)).astype(np.uint8)


def latent_grid(c, n=16):
    lim = float(np.percentile(np.abs(c), 98))
    tiles = [heat(c[i], lim) for i in range(n)]
    return np.concatenate([np.concatenate(tiles[r * 4:r * 4 + 4], 1) for r in range(4)], 0)


ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)


def show(img, seconds):
    ff.stdin.write(img.tobytes() * int(seconds * FPS))



STAGES = ["Text", "Tokens", "Embeddings", "Noise", "Denoise", "Decode", "Pixels", "Encode", "Training noise"]
TOPS = (78, 530)   # y of the top and bottom rows


def base(stage, title, formula=""):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 20), title, font=font(38), fill=FG)
    d.text((W - 40 - d.textlength(formula, font=font(24)), 30), formula, font=font(24), fill=DIM)
    d.line((0, 72, W, 72), fill=BOX, width=3)
    d.line((0, 525, W, 525), fill=BOX, width=3)
    x = 40
    for i, name in enumerate(STAGES):
        wdt = d.textlength(name, font=font(24)) + 36
        on = i == stage
        d.rounded_rectangle((x, 1000, x + wdt, 1050), 12, fill=ACC if on else BOX)
        d.text((x + 18, 1012), name, font=font(24), fill=BG if on else DIM)
        x += wdt + 16
    return img, d


def label(d, y, name, lines):
    d.text((40, y + 20), name, font=font(34), fill=ACC)
    for i, line in enumerate(lines):
        d.text((40, y + 85 + i * 38), line, font=font(24), fill=DIM)


def panel(img, arr, x, y, size=390, caption="", nearest=False):
    put(img, arr, (x, y + 10), size, nearest=nearest)
    ImageDraw.Draw(img).text((x, y + size + 16), caption, font=font(22), fill=DIM)


def latent(z, run):
    c = np.array(z.astype(mx.float32))[0].reshape(run["lh"], run["lw"], -1).transpose(2, 0, 1)
    return c


R = [capture(p, s) for p, s in RUNS]
NAMES = ["Fox", "House"]
for r, n in zip(R, NAMES):
    print(f'{n}: {len(r["words"])} tokens, encode/decode MAE {r["mae"]:.2f}')

# title + typing
longest = max(len(r["PROMPT"]) for r in R)
for n in list(range(0, longest + 1, 2)) + [longest] * 45:
    img, d = base(0, "From text to image: two diffusion runs", f"FLUX.2 klein 4B (4-bit), {STEPS} steps, {SIZE}x{SIZE}")
    for r, name, y in zip(R, NAMES, TOPS):
        label(d, y, name, [f"seed {r['SEED']}"])
        d.rounded_rectangle((300, y + 160, 1880, y + 270), 18, fill=BOX)
        d.text((330, y + 196), r["PROMPT"][:n] + "|", font=font(36), fill=FG)
    show(img, 1 / 15)

# tokens
for n in range(1, max(len(r["words"]) for r in R) + 1):
    img, d = base(1, "1. Tokenise", "text is split into tokens, each with an ID number")
    for r, name, y in zip(R, NAMES, TOPS):
        label(d, y, name, [f"{len(r['words'])} tokens", "including the", "chat template"])
        x, yy = 320, y + 60
        for w, i in list(zip(r["words"], r["ids"]))[:n]:
            t = w.replace("\n", "\\n")
            wd = max(d.textlength(t, font=font(24, True)), 80) + 26
            if x + wd > 1890:
                x, yy = 320, yy + 100
            d.rounded_rectangle((x, yy, x + wd, yy + 82), 10, fill=BOX)
            d.text((x + 13, yy + 10), t, font=font(24, True), fill=FG)
            d.text((x + 13, yy + 48), str(int(i)), font=font(20, True), fill=ACC)
            x += wd + 12
    show(img, 0.15)
show(img, 3)

# embeddings
img, d = base(2, "2. Encode the text", "a language model (Qwen3) turns tokens into vectors that steer denoising")
for r, name, y in zip(R, NAMES, TOPS):
    e = r["emb"]
    label(d, y, name, [f"{e.shape[0]} rows x", f"{e.shape[1]:,} values", "", "rows shown: tokens"])
    img.paste(Image.fromarray(heat(e[: len(r["words"]), ::8])).resize((1560, 390), Image.NEAREST), (320, y + 25))
show(img, 6)

# noise
img, d = base(3, "3. Start from pure noise", "random numbers in latent space, drawn from the seed")
for r, name, y in zip(R, NAMES, TOPS):
    c = latent(r["states"][0], r)
    label(d, y, name, [f"seed {r['SEED']}", f"mean {c.mean():+.2f}", f"std {c.std():.2f}"])
    panel(img, latent_grid(c), 620, y, caption="latent channels", nearest=True)
    panel(img, r["path"][0][3], 1100, y, caption="decoded: no picture yet")
show(img, 6)

# denoise, in lockstep
for idx in range(len(R[0]["path"])):
    k, f, sig, _ = R[0]["path"][idx]
    img, d = base(4, f"4. Denoise: step {k + 1} of {STEPS}", "x_next = x + (sigma_next - sigma) v")
    for r, name, y in zip(R, NAMES, TOPS):
        cz = latent(r["states"][k] * (1 - f) + r["states"][k + 1] * f, r)
        label(d, y, name, [f"sigma = {sig:.3f}", f"latent std = {cz.std():.2f}", "", "Between the 4 real",
                           "steps, frames are", "points on each step's", "straight line."])
        panel(img, latent_grid(cz), 420, y, caption="latent channels", nearest=True)
        panel(img, r["path"][idx][3], 930, y, caption="current latent, decoded")
        panel(img, r["guesses"][k], 1440, y, caption=f"model's guess of the result at step {k + 1}")
    show(img, 1.2 if f in (0, 1.0) else 0.25)
show(img, 3)

# decode
img, d = base(5, "5. Decode", "the VAE decoder turns the small latent grid into pixels")
for r, name, y in zip(R, NAMES, TOPS):
    zn = r["zn"]
    label(d, y, name, [f"latent: {zn.size:,}", f"pixels: {3 * SIZE * SIZE:,}", "numbers"])
    panel(img, latent_grid(zn), 620, y, caption="latent", nearest=True)
    d.text((1045, y + 165), "->", font=font(60), fill=ACC)
    panel(img, r["final"], 1150, y, caption="decoded image")
show(img, 6)

# pixel zoom
for side in np.linspace(SIZE, 24, 90):
    half = int(side / 2)
    img, d = base(6, "6. Pixels", "red, green and blue values from 0 to 255")
    for r, name, y in zip(R, NAMES, TOPS):
        cx, cy = 384, 400
        x0, y0 = min(max(cx - half, 0), SIZE - 2 * half), min(max(cy - half, 0), SIZE - 2 * half)
        label(d, y, name, ["pixel RGB:", str(tuple(int(v) for v in r["final"][cy, cx]))])
        panel(img, r["final"][y0:y0 + 2 * half, x0:x0 + 2 * half], 760, y,
              caption=f"{2 * half} x {2 * half} pixels", nearest=True)
    show(img, 1 / FPS)
show(img, 2)

# encode
img, d = base(7, "7. Encode: the reverse of decoding", "pixels back to latent, then decoded again")
for r, name, y in zip(R, NAMES, TOPS):
    diff = np.clip(np.abs(r["rec"].astype(int) - r["final"].astype(int)) * 8, 0, 255).astype(np.uint8)
    label(d, y, name, ["mean error", f"{r['mae']:.2f} out of 255"])
    panel(img, r["final"], 420, y, caption="original")
    panel(img, r["rec"], 930, y, caption="encoded, then decoded")
    panel(img, diff, 1440, y, caption="difference x 8")
show(img, 6)

# forward noising
for i in range(len(R[0]["forward"])):
    sig = R[0]["forward"][i][0]
    img, d = base(8, "8. How a model learns this (illustration, nothing trained)", "x = (1 - sigma) image + sigma noise")
    for r, name, y in zip(R, NAMES, TOPS):
        label(d, y, name, [f"sigma = {sig:.1f}", "noise added to the", "finished image"])
        panel(img, r["forward"][i][1], 760, y)
    show(img, 0.7)
show(img, 2)

img, d = base(-1, "Text -> noise -> image")
for r, name, y in zip(R, NAMES, TOPS):
    label(d, y, name, [f"seed {r['SEED']}"])
    panel(img, r["final"], 420, y)
    d.text((860, y + 190), f'"{r["PROMPT"]}"', font=font(30), fill=FG)
show(img, 5)

ff.stdin.close()
if ff.wait() != 0:
    sys.exit("ffmpeg failed")
print("wrote", OUT)
