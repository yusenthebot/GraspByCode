"""Is that the thing asked for? A small vision-language model's yes or no about each of SAM 3's instances, over HTTP
(runs in its own torch environment, as services/sam3_server.py does).

    HF_HUB_OFFLINE=1 python services/judge_server.py [port, default 8117]

POST an .npz with `image` (H x W x 3 uint8), `labels` (H x W uint8: SAM 3's instance labels of it), `ids` (K: the
instances to judge) and `prompt` (str); the reply is an .npz with `logodds` (K: yes over no that instance, as below,
is a <prompt>) and `ms`. One request at a time.

What it is shown: the instance alone (the pixels off its mask grey), its box and 0.2 of the box's longer side round
it, 448 px on the longer side; asked "Is the object in this picture a <prompt>? Answer yes or no.", the answer read
off the next token's logits (yes / Yes against no / No), nothing generated. Qwen3-VL-2B: 4.1 GB on the GPU, 40-80 ms
an instance.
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
from transformers import AutoModelForImageTextToText, AutoProcessor

torch.set_num_threads(4)  # (the image is prepared on the GPU: the CPU is the simulations')
PATH = os.environ["JUDGE_MODEL"]
PAD, SIDE, GREY = 0.2, 448, 128
proc = AutoProcessor.from_pretrained(PATH, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(PATH, local_files_only=True, dtype=torch.bfloat16)
model = model.to("cuda").eval()
YES, NO = ([proc.tokenizer.encode(s, add_special_tokens=False)[0] for s in w] for w in (("yes", "Yes"), ("no", "No")))  # fmt: skip
lock = threading.Lock()


def view(image: np.ndarray, mask: np.ndarray) -> Image.Image:
    """The instance as the judge is shown it (see the module's text)."""
    v, u = np.nonzero(mask)
    p = PAD * max(u.max() - u.min() + 1, v.max() - v.min() + 1)
    a = np.where(mask[..., None], image, np.uint8(GREY))
    c = Image.fromarray(a).crop((int(max(0, u.min() - p)), int(max(0, v.min() - p)),
                                 int(min(mask.shape[1], u.max() + 1 + p)), int(min(mask.shape[0], v.max() + 1 + p))))  # fmt: skip
    s = SIDE / max(c.size)
    return c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.BICUBIC)


@torch.no_grad()
def judge(image: np.ndarray, labels: np.ndarray, ids, prompt: str) -> dict:
    q = f"Is the object in this picture a {prompt}? Answer yes or no."
    out = []
    with lock:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in ids:
            shown = [{"type": "image", "image": view(image, labels == i)}, {"type": "text", "text": q}]
            msgs = [{"role": "user", "content": shown}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                           processor_kwargs={"device": "cuda"}).to("cuda")  # fmt: skip
            lp = torch.log_softmax(model(**inp, logits_to_keep=1).logits[0, -1].float(), -1)
            out.append(float(torch.logsumexp(lp[YES], 0) - torch.logsumexp(lp[NO], 0)))
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t0)
    return {"logodds": np.array(out), "ms": ms}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        req = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
        buf = io.BytesIO()
        np.savez(buf, **judge(req["image"], req["labels"], [int(i) for i in req["ids"]], str(req["prompt"])))
        self.send_response(200)
        self.send_header("Content-Length", str(buf.getbuffer().nbytes))
        self.end_headers()
        self.wfile.write(buf.getvalue())

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8117
    print(f"judge ready on 127.0.0.1:{port} ({torch.cuda.memory_allocated() >> 20} MiB)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
