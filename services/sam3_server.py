"""SAM 3 text-prompted segmentation over HTTP, for the perception loop (runs in its own torch environment).

    SAM3_CKPT=/path/to/sam3.pt /path/to/sam3-env/bin/python services/sam3_server.py [port, default 8115]

POST an .npz with `images` (N x H x W x 3 uint8), `prompt` (str) and optionally `min_score`; the reply is an
.npz with `masks` (N x H x W bool, the best instance per image), `scores` (N), `labels` (N x H x W uint8:
instance k + 1 of those scoring at least `min_score`, best first, 0 for none), `inst_scores` (N x K) and `ms`
(GPU time of the whole batch). With `prompts` (P str) in place of `prompt`: every prompt on every image, each image
encoded once; `labels` P x N x H x W and `inst_scores` P x N x K (exp/tidy.py's scored_many).
One request at a time: the GPU serves them in turn. Client: `dm.perceive.Sam3`.
"""

import io
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

CKPT = os.environ["SAM3_CKPT"]
proc = Sam3Processor(
    build_sam3_image_model(device="cuda", checkpoint_path=CKPT, load_from_HF=False), confidence_threshold=0.0
)
lock = threading.Lock()


def _fill(out: dict, labels: np.ndarray, min_score: float) -> np.ndarray:
    """One image's instances into `labels` (k + 1 for those scoring min_score or more, best first); their scores."""
    sc = out["scores"].float().cpu().numpy()
    order = np.argsort(-sc)
    keep = order[sc[order] >= min_score][:255]
    for j, k in enumerate(keep[::-1]):  # best last, so it wins where instances overlap
        labels[out["masks"][k, 0].cpu().numpy()] = len(keep) - j
    return np.r_[sc[order][:1], sc[keep][1:]] if len(sc) else np.zeros(1)


def _pad(inst: list) -> np.ndarray:
    k = max(len(x) for x in inst)
    return np.array([np.pad(x, (0, k - len(x))) for x in inst])


def segment(images: np.ndarray, prompt: str, min_score: float = 0.3) -> dict:
    labels, inst = np.zeros(images.shape[:3], np.uint8), []
    with lock, torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i, img in enumerate(images):
            inst.append(_fill(proc.set_text_prompt(prompt=prompt, state=proc.set_image(Image.fromarray(img))), labels[i], min_score))
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t0)
        torch.cuda.empty_cache()  # the caching allocator kept 8 GB reserved across tile sizes; renderers need it
    inst_scores = _pad(inst)
    return {"masks": labels == 1, "scores": inst_scores[:, 0], "labels": labels, "inst_scores": inst_scores,
            "ms": ms}


def segment_many(images: np.ndarray, prompts: list, min_score: float = 0.3) -> dict:
    """Every prompt on every image, each image encoded once (set_text_prompt replaces the last prompt on its state: the
    encoding is most of a call's time, ~0.3 s an image): `labels` (P x N x H x W), `inst_scores` (P x N x K)."""
    labels, inst = np.zeros((len(prompts),) + images.shape[:3], np.uint8), [[] for _ in prompts]
    with lock, torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i, img in enumerate(images):
            state = proc.set_image(Image.fromarray(img))
            for p, prompt in enumerate(prompts):
                inst[p].append(_fill(proc.set_text_prompt(prompt=prompt, state=state), labels[p, i], min_score))
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t0)
        torch.cuda.empty_cache()
    k = max(len(x) for row in inst for x in row)
    return {"labels": labels, "inst_scores": np.stack([np.array([np.pad(x, (0, k - len(x))) for x in row]) for row in inst]),
            "ms": ms}  # fmt: skip


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        req = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
        min_score = float(req["min_score"]) if "min_score" in req else 0.3
        buf = io.BytesIO()
        if "prompts" in req:
            np.savez_compressed(buf, **segment_many(req["images"], [str(p) for p in req["prompts"]], min_score))
        else:
            np.savez_compressed(buf, **segment(req["images"], str(req["prompt"]), min_score))
        self.send_response(200)
        self.send_header("Content-Length", str(buf.getbuffer().nbytes))
        self.end_headers()
        self.wfile.write(buf.getvalue())

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8115
    print(f"sam3 ready on 127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
