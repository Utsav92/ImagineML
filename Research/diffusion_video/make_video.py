"""Render an explainer of one real FLUX.2 klein generation: text -> noise -> denoise -> decode -> pixels.

Every picture and number comes from tensors captured in this run. Usage:
    make_video.py OUT.mp4 ["prompt"] [seed]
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
PROMPT = sys.argv[2] if len(sys.argv) > 2 else "a red fox in a snowy forest, golden hour photograph"
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 93
SIZE, STEPS, W, H, FPS = 768, 4, 1920, 1080, 30

# ---------------------------------------------------------------- capture
model = Flux2Klein(model_path=registry.local_path("flux2-klein-4b"))
config = Config(model_config=model.model_config, num_inference_steps=STEPS, height=SIZE, width=SIZE,
                guidance=1.0, scheduler="flow_match_euler_discrete")

tok = model.tokenizers["qwen3"]
hf = getattr(tok, "tokenizer", tok)
enc = tok.tokenize(PROMPT)
ids = np.array(enc.input_ids)[0]
ids = ids[: int(np.array(enc.attention_mask)[0].sum())]
words = [hf.decode([int(i)]) for i in ids]

embeds, text_ids, _, _ = model._encode_prompt_pair(prompt=PROMPT, negative_prompt=" ", guidance=1.0)
latents, latent_ids, lh, lw = model._prepare_generation_latents(seed=SEED, config=config)
predict = model._predict(model.transformer)
sigmas = [float(s) for s in np.array(config.scheduler.sigmas)]


def decode(packed):
    x = packed.reshape(1, lh, lw, packed.shape[-1]).transpose(0, 3, 1, 2)
    y = model.vae.decode_packed_latents(x, tiling_config=model.tiling_config)
    y = np.array(y.astype(mx.float32))
    y = y[0, :, 0] if y.ndim == 5 else y[0]
    return (np.clip(y.transpose(1, 2, 0) / 2 + 0.5, 0, 1) * 255).astype(np.uint8)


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
        path.append((k, f, sigmas[k] * (1 - f) + sigmas[k + 1] * f, decode(z)))
final = decode(states[-1])
path.append((STEPS - 1, 1.0, sigmas[-1], final))
guesses = [decode(states[k] - sigmas[k] * velocities[k]) for k in range(STEPS)]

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

zn = np.array(z.astype(mx.float32))[0]          # C,h,w
emb = np.array(embeds.astype(mx.float32))[0]    # 512,D
print(f"captured: latent {zn.shape}, embeddings {emb.shape}, {len(words)} tokens, encode/decode MAE {mae:.2f}")

# ---------------------------------------------------------------- drawing
BG, FG, DIM, ACC, BOX = (13, 16, 23), (232, 236, 244), (140, 150, 168), (255, 159, 67), (28, 33, 46)


def font(size, mono=False):
    p = "/System/Library/Fonts/Menlo.ttc" if mono else "/System/Library/Fonts/Supplemental/Arial.ttf"
    return ImageFont.truetype(p, size)


STAGES = ["Text", "Tokens", "Embeddings", "Noise", "Denoise", "Decode", "Pixels", "Encode", "Training noise"]


def base(stage, title, lines):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((80, 55), title, font=font(54), fill=FG)
    y = 180
    for line in lines:
        d.text((80, y), line, font=font(30), fill=DIM)
        y += 46
    x = 80
    for i, name in enumerate(STAGES):
        wdt = d.textlength(name, font=font(24)) + 36
        on = i == stage
        d.rounded_rectangle((x, 990, x + wdt, 1040), 12, fill=ACC if on else BOX)
        d.text((x + 18, 1002), name, font=font(24), fill=BG if on else DIM)
        x += wdt + 16
    return img, d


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


# 0 title / text
img, d = base(0, "From text to image: inside one diffusion run",
              ["Model: FLUX.2 klein 4B (4-bit), a rectified-flow diffusion transformer, run on this Mac.",
               f"{STEPS} denoising steps, {SIZE}x{SIZE} pixels, seed {SEED}."])
show(img, 4)
for n in range(0, len(PROMPT) + 1, 2):
    im = img.copy()
    dd = ImageDraw.Draw(im)
    dd.rounded_rectangle((80, 440, 1840, 570), 18, fill=BOX)
    dd.text((120, 480), PROMPT[:n] + "|", font=font(42), fill=FG)
    show(im, 1 / 15)
show(im, 2)

# 1 tokens
for n in range(1, len(words) + 1):
    img, d = base(1, "1. Tokenise", ["The text is split into tokens, and each token becomes an ID number.",
                                     f"{len(words)} tokens here, including the chat template around the prompt."])
    x, y = 80, 340
    for w, i in list(zip(words, ids))[:n]:
        label = w.replace("\n", "\\n")
        wd = max(d.textlength(label, font=font(28, True)), 90) + 30
        if x + wd > 1840:
            x, y = 80, y + 112
        d.rounded_rectangle((x, y, x + wd, y + 92), 12, fill=BOX)
        d.text((x + 15, y + 12), label, font=font(28, True), fill=FG)
        d.text((x + 15, y + 55), str(int(i)), font=font(22, True), fill=ACC)
        x += wd + 14
    show(img, 0.15)
show(img, 4)

# 2 embeddings
img, d = base(2, "2. Encode the text", [f"A language model (Qwen3) turns the tokens into vectors: {emb.shape[0]} rows x {emb.shape[1]:,} values.",
                                        "These steer every denoising step. They are meaning, not pixels."])
strip = Image.fromarray(heat(emb[: len(words), ::8])).resize((1760, 560), Image.NEAREST)
img.paste(strip, (80, 330))
d.text((80, 905), "rows: tokens     columns: every 8th embedding value     orange positive, blue negative",
       font=font(26), fill=DIM)
show(img, 7)

# 3 noise
c0 = np.array(states[0].astype(mx.float32))[0].reshape(lh, lw, -1).transpose(2, 0, 1)
img, d = base(3, "3. Start from pure noise", [f"The seed ({SEED}) draws random numbers", "in latent space, not pixel space.",
                                             f"Packed latent: {lh} x {lw} positions,", f"{c0.shape[0]} channels each.",
                                             f"mean {c0.mean():+.2f}   std {c0.std():.2f}"])
put(img, latent_grid(c0), (840, 130), 760, "16 of the latent channels", nearest=True)
show(img, 5)
img, d = base(3, "3. Start from pure noise", ["Decoding that noise shows", "there is no picture in it yet."])
put(img, path[0][3], (840, 130), 760, f"noise level sigma = {sigmas[0]:.3f}")
show(img, 4)

# 4 denoise
for idx, (k, f, s, pic) in enumerate(path):
    cz = states[k] * (1 - f) + states[k + 1] * f
    cz = np.array(cz.astype(mx.float32))[0].reshape(lh, lw, -1).transpose(2, 0, 1)
    img, d = base(4, f"4. Denoise: step {k + 1} of {STEPS}",
                  ["The transformer predicts a velocity v", "(which way is noise), then moves:",
                   "x_next = x + (sigma_next - sigma) v", "", f"sigma = {s:.3f}", f"latent std = {cz.std():.2f}"])
    put(img, latent_grid(cz), (80, 510), 420, "latent channels", nearest=True)
    put(img, pic, (640, 180), 600, "current latent, decoded")
    put(img, guesses[k], (1270, 180), 600, f"model's guess of the final image at step {k + 1}")
    d.rectangle((640, 850, 1870, 866), fill=BOX)
    d.rectangle((640, 850, 640 + int(1230 * (1 - s / sigmas[0])), 866), fill=ACC)
    d.text((640, 885), f"Real model steps: {STEPS}. Frames in between are points along each step's straight line.",
           font=font(24), fill=DIM)
    show(img, 1.2 if f in (0, 1.0) else 0.25)
show(img, 3)

# 5 decode
img, d = base(5, "5. Decode", ["The VAE decoder upsamples the small", "latent grid into a full image.",
                              f"latent: {zn.shape[0]} x {zn.shape[1]} x {zn.shape[2]} = {zn.size:,}",
                              f"pixels: 3 x {SIZE} x {SIZE} = {3 * SIZE * SIZE:,}",
                              f"{3 * SIZE * SIZE / zn.size:.0f}x more numbers in pixel space"])
put(img, latent_grid(zn), (690, 300), 420, "latent (16 channels shown)", nearest=True)
ImageDraw.Draw(img).text((1135, 480), "->", font=font(70), fill=ACC)
put(img, final, (1240, 200), 620, "decoded image")
show(img, 7)

# 6 pixels
for z0 in np.concatenate([np.linspace(768, 24, 90)]):
    half = int(z0 / 2)
    cx, cy = 384, 340
    x0, y0 = min(max(cx - half, 0), SIZE - 2 * half), min(max(cy - half, 0), SIZE - 2 * half)
    crop = final[y0:y0 + 2 * half, x0:x0 + 2 * half]
    img, d = base(6, "6. Pixels", ["The image is a grid of red, green", "and blue values from 0 to 255.", "",
                                  f"centre pixel RGB: {tuple(int(v) for v in final[cy, cx])}"])
    put(img, crop, (840, 130), 760, f"zoom: {2 * half} x {2 * half} pixels", nearest=True)
    show(img, 1 / FPS)
show(img, 3)

# 7 encode
diff = np.clip(np.abs(rec.astype(int) - final.astype(int)) * 8, 0, 255).astype(np.uint8)
img, d = base(7, "7. Encode: the reverse of decoding",
              ["The VAE encoder compresses pixels back into a latent. Image editing and training start here.",
               f"Encode then decode is close but lossy: mean error {mae:.2f} out of 255."])
put(img, final, (80, 330), 560, "original pixels")
put(img, rec, (680, 330), 560, "encoded, then decoded")
put(img, diff, (1280, 330), 560, "difference x 8")
show(img, 7)

# 8 forward noising
for s, pic in forward:
    img, d = base(8, "8. How a model learns this", ["Training runs the other way: take a real",
                                                   "image latent, mix in a known amount of",
                                                   "noise, and teach the model to predict v.", "",
                                                   "x = (1 - sigma) image + sigma noise",
                                                   f"sigma = {s:.1f}", "", "Illustration only: nothing was",
                                                   "trained for this video."])
    put(img, pic, (840, 130), 760)
    show(img, 0.7)
show(img, 2)

# end
img, d = base(-1, "Text -> noise -> image", [f'"{PROMPT}"', f"FLUX.2 klein 4B, {STEPS} steps, seed {SEED}"])
put(img, final, (600, 300), 640)
show(img, 5)

ff.stdin.close()
if ff.wait() != 0:
    sys.exit("ffmpeg failed")
Image.fromarray(final).save(os.path.splitext(OUT)[0] + "_final.png")
print("wrote", OUT)
