# ImagineML

Local image generation and editing on Apple Silicon (FLUX.2 klein 4B via MLX, SD-Turbo via PyTorch MPS).
Model details and licences are in `Configurations/models.json`. Weights are not included.

- `Scripts/imagine.sh "prompt" [seed]`: generate an image
- `Scripts/engine.sh [project-folder]`: JSON-lines inference server

The scripts expect a virtual environment in `.venv` with mflux, MLX and the other imports installed.

## Diffusion explainer videos

In `Research/diffusion_video/`, rendered from tensors captured in real FLUX.2 klein runs:

- `diffusion_explained.mp4` (`make_video.py`): one generation, from text to pixels
- `diffusion_fox_house_split.mp4` (`make_split.py`): two generations, fox on top and house below

Run with `PYTHONPATH=Python .venv/bin/python Research/diffusion_video/make_split.py out.mp4` (needs ffmpeg).

## Licence

The code is MIT licensed (see `LICENSE`). Model weights are not included and keep their own licences, listed in `Configurations/models.json`.
