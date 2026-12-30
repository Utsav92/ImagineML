"""JSON-lines server over stdin/stdout. No network socket is opened.

Request:  {"id": "...", "op": "generate", "params": {...}}
Events:   {"id": "...", "event": "progress"|"result"|"error"|"cancelled", ...}
"""
import json
import os
import queue
import sys
import threading
import traceback
import uuid


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    project = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Pictures/ImagineML")
    # Keep the protocol channel clean: library prints go to stderr.
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(rid, event, **data):
        channel.write(json.dumps({"id": rid, "event": event, **data}, default=str) + "\n")

    from . import registry
    from .engine import Cancelled, Engine
    engine = Engine(project)
    jobs: queue.Queue = queue.Queue()
    cancelled: set = set()

    def read():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
                if msg["op"] == "cancel":  # handled immediately, while a job is running
                    cancelled.add(msg["params"]["target"])
                else:
                    jobs.put(msg)
            except Exception as e:
                send(None, "error", message=f"bad request: {e}")
        jobs.put(None)

    threading.Thread(target=read, daemon=True).start()
    send(None, "ready", project=project)

    while (msg := jobs.get()) is not None:  # jobs run on the main thread (MLX streams are thread-local)
        rid, op, p = msg.get("id"), msg.get("op"), msg.get("params") or {}
        try:
            if rid in cancelled:
                raise Cancelled()
            if op == "models":
                result = {"models": registry.describe()}
            elif op == "history":
                result = {"items": engine.store.history()}
            elif op == "generate":
                result = engine.generate(p, lambda s, t: send(rid, "progress", step=s, total=t),
                                         lambda: rid in cancelled)
            elif op in ("segment", "depth"):
                from . import vision
                engine.unload()
                out = str(engine.store.folder / "outputs" / f"{op}-{uuid.uuid4().hex[:8]}.png")
                result = (vision.segment(p["image"], out, p.get("point"), p.get("box")) if op == "segment"
                          else vision.depth(p["image"], out))
            elif op == "similarity":
                from . import vision
                result = {"clip_cosine": vision.image_similarity(p["a"], p["b"])}
            elif op == "train_lora":
                from .lora import train
                engine.unload()
                result = train(p, lambda s, t, loss: send(rid, "progress", step=s, total=t, loss=loss),
                               lambda: rid in cancelled)
            elif op == "unload":
                engine.unload()
                result = {}
            else:
                raise ValueError(f"unknown op {op}")
            send(rid, "result", result=result)
        except Cancelled:
            send(rid, "cancelled")
        except Exception as e:
            traceback.print_exc()
            send(rid, "error", message=f"{type(e).__name__}: {e}")
        finally:
            cancelled.discard(rid)


if __name__ == "__main__":
    main()
