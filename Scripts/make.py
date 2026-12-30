"""Usage: imagine "your prompt" [seed]   (no prompt: keeps asking)"""
import os
import random
import subprocess
import sys

from imagineml.engine import Engine

engine = Engine(os.path.expanduser("~/Pictures/ImagineML"))


def make(prompt, seed=None):
    seed = random.randrange(2**31) if seed is None else seed
    result = engine.generate({"model": "flux2-klein-4b", "prompt": prompt, "seed": seed})
    print(f"Saved {result['output']}  (seed {seed})")
    subprocess.run(["open", result["output"]])


if len(sys.argv) > 1:
    make(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
else:
    while True:
        try:
            prompt = input("\nPrompt (Return to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            break
        make(prompt)
