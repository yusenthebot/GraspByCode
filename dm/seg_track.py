"""Objects found by text now and then (SAM 3) and tracked in every camera frame (SAM 2.1 / EdgeTAM).

`MaskTrack` gives every depth point an object id, the same id for the same object in every camera and over
time, several objects of one class included. It is the mask tracker 13.11 lacked: between SAM 3 detections the
loop had no 2D model, the target's points were whatever lay within 3 cm of its model at the predicted pose.
Per frame: each camera's colour image goes to exp/track_server.py, which runs the video model's memory on it
and returns a label map. SAM 3 (exp/sam3_server.py) runs at the first frame, when an object has not been seen
for `t_lost`, and every `t_check` s if set; its answer comes `latency` after the frame it saw (fixed, as
dm.perceive.Perception) and is handed to the tracker as a correction at that past frame.
Ids: a detected instance takes the id the tracker already has there in that camera (2D overlap), else the id
of an object it overlaps in 3D (another camera's view of it), else a new id.
"""

from __future__ import annotations

import io
import os
import time
import urllib.request

import mujoco
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from dm.perceive import DepthCams, Sam3


class SegTrack:
    """Client of exp/track_server.py. One session = one episode's frame stream (frames 0, 1, 2, ...)."""

    def __init__(self, url: str = "http://127.0.0.1:8116"):
        self.url, self.session = url, f"{os.getpid()}-{id(self)}-{time.time_ns()}"

    def _post(self, **req) -> dict:
        buf = io.BytesIO()
        np.savez(buf, **req)
        r = urllib.request.Request(self.url, data=buf.getvalue(), method="POST")
        with urllib.request.urlopen(r, timeout=60) as f:
            return dict(np.load(io.BytesIO(f.read())))

    def step(self, images: np.ndarray, cond: tuple | None = None, drop=()) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Next frame of each camera -> (label maps at half resolution, ids, presence logits (cams x ids), GPU
        ms). `cond`: (images, steps back, label maps at half resolution) of a detection, applied first."""
        req = {"op": "step", "session": self.session, "images": images}
        if cond is not None:
            req |= {"cond_images": cond[0], "cond_back": cond[1], "cond_labels": cond[2]}
        if len(drop):
            req["cond_drop"] = np.asarray(drop, np.int32)
        r = self._post(**req)
        return r["labels"], r["ids"], r["scores"], float(r["ms"])

    def dino(self, images: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
        r = self._post(op="dino", images=images, size=np.asarray(size))
        return r["feats"].astype(np.float32), float(r["ms"])

    def close(self) -> None:
        self._post(op="end", session=self.session)



class MaskTrack:
    """`track(d, t, pts)` -> object id per point of this frame's cloud (0: none), with `pts` the loop's DepthCams
    cloud of this frame (its `pix` maps points to pixels); `track(d, t)` without a cloud keeps only the label
    maps (`labels`, `mask(prompt)`; instances are then matched within each camera only). `prompts`: one text or
    several; `names[id]` is the one that found it.
    With a cloud, identity is kept in 3D (`gate3d`): every object id has a centre track (alpha-beta), and each
    frame, per camera, the tracker's masks are given the ids of the tracks their points' centres are nearest
    (Hungarian, within `gate3d`); a mask matching none keeps its own id. Per camera the video model swaps
    identical objects side by side (three cans 1 cm apart, 10-20 px each); their centres in 3D do not swap."""

    def __init__(self, cams: DepthCams, prompts: str | list[str], url: str = "http://127.0.0.1:8116", min_score: float = 0.3,
                 t_lost: float = 0.5, t_check: float | None = None, latency: float = 0.35, t_forget: float = 2.0,
                 keep: float | None = 0.3, gate3d: float | None = 0.04):  # fmt: skip
        """`t_forget`: an object unseen this long, and not found by the next SAM 3 call either, leaves the tracker
        (an object that comes back later gets a new id). `keep`: once `want` is set, only objects within this
        distance of a wanted one are tracked (its neighbours, which a mask could bleed onto; the rest cost time:
        8 objects x 3 cameras took 50-130 ms a frame at 512 px), None: all."""
        self.cams, self.t_lost, self.t_check, self.latency = cams, t_lost, t_check, latency
        self.prompts, self.names = [prompts] if isinstance(prompts, str) else list(prompts), {}
        self.t_forget, self.keep, self.far = t_forget, keep, []
        self.seg, self.sam = SegTrack(url), Sam3(min_score=min_score)
        self.pending, self.t_det, self.frame = None, -np.inf, 0
        self.seen: dict[int, float] = {}  # id -> last time it had points
        self.labels = None  # this frame's label maps (cams x h x w)
        self.ms, self.det_ms, self.n_ids = [], [], 0  # tracker GPU ms per frame; SAM 3 GPU ms per call; objects
        self.want: set[int] | None = None  # the ids whose loss calls SAM 3 (None: any); the caller's targets
        self.gate3d, self.tracks = gate3d, {}  # id -> (centre, velocity, t)

    def __call__(self, d: mujoco.MjData, t: float, pts: np.ndarray | None = None) -> np.ndarray | None:
        rgb = self.cams.rgb(d)
        cond, drop = None, []
        if self.pending is not None and t >= self.pending[0]:
            _, frame, img, lab = self.pending
            cond = (img, self.frame - frame, lab)
            self.pending = None
            found = set(np.unique(lab).tolist())
            drop = [i for i, s in self.seen.items() if i not in found and t - s > self.t_forget]
            for i in drop:
                del self.seen[i]
        self.labels, ids, _, ms = self.seg.step(rgb, cond, drop + self.far)
        self.far = []
        self.ms.append(ms)
        self.n_ids = len(ids)
        if pts is not None and self.gate3d is not None:
            self._identity(pts, t)
        out = None if pts is None else self.labels.reshape(-1)[self.cams.pix].astype(int)
        for i in np.unique(self.labels if out is None else out).tolist():
            if i:
                self.seen[i] = t
        if self.want and self.keep is not None and out is not None:  # far from what is wanted: not worth tracking
            mid = [pts[out == i].mean(0) for i in self.want if (out == i).any()]
            for i in np.unique(out[out > 0]).tolist():
                if mid and i not in self.want and min(np.linalg.norm(pts[out == i].mean(0) - c) for c in mid) > self.keep:
                    self.far.append(i)
                    self.seen.pop(i, None)
        watch = [s for i, s in self.seen.items() if self.want is None or i in self.want]
        lost = not watch or any(t - s > self.t_lost for s in watch)
        due = self.t_check is not None and t - self.t_det >= self.t_check
        if self.pending is None and (lost or due) and t - self.t_det >= max(self.t_lost, self.latency):
            self._detect(d, rgb, t, pts, out)
        self.frame += 1
        return out

    def _identity(self, pts: np.ndarray, t: float) -> None:
        """Rename this frame's per-camera masks to the ids of the 3D centre tracks they sit on (class doc)."""
        nc, n = len(self.cams.cams), self.cams.n_pix
        cam, loc = self.cams.pix // n, self.labels.reshape(-1)[self.cams.pix].astype(int)
        cen = {}
        for c in range(nc):
            for i in np.unique(loc[(cam == c) & (loc > 0)]).tolist():
                p = pts[(cam == c) & (loc == i)]
                if len(p) >= 8:
                    cen[c, i] = p.mean(0)
        for g in [g for g, (_, _, t0) in self.tracks.items() if t - t0 > self.t_forget]:
            del self.tracks[g]
        gs = list(self.tracks)
        pred = np.array([p + v * (t - t0) for p, v, t0 in self.tracks.values()]).reshape(-1, 3)
        alias = {}
        for c in range(nc):
            ls = [i for cc, i in cen if cc == c]
            if ls and gs:
                cost = np.linalg.norm(np.array([cen[c, i] for i in ls])[:, None] - pred[None], axis=2)
                for r, k in zip(*linear_sum_assignment(np.minimum(cost, 1.0))):
                    if cost[r, k] < self.gate3d:
                        alias[c, ls[r]] = gs[k]
            taken = {alias[c, i] for i in ls if (c, i) in alias}
            for i in ls:  # no track near: its own id, unless a track took that id here
                if (c, i) not in alias and i not in taken:
                    alias[c, i] = i
        new = {}
        for (c, i), g in alias.items():
            new.setdefault(g, []).append(cen[c, i])
        for g, cs in new.items():
            m = np.mean(cs, 0)
            if g in self.tracks:
                p, v, t0 = self.tracks[g]
                e = m - (p + v * (t - t0))
                self.tracks[g] = (p + v * (t - t0) + 0.5 * e, v + 0.05 * e / max(t - t0, 1e-3), t)
            else:
                self.tracks[g] = (m, np.zeros(3), t)
        lab = self.labels.reshape(nc, -1)
        for c in range(nc):
            lut = np.arange(256, dtype=np.uint8)
            for (cc, i), g in alias.items():
                if cc == c:
                    lut[i] = g
            unmatched = [i for cc, i in cen if cc == c and (c, i) not in alias]
            lut[unmatched] = 0  # its id belongs to another object's track here
            lab[c] = lut[lab[c]]

    def mask(self, prompt: str) -> np.ndarray:
        """(cams, pixels) at depth resolution: this frame's pixels of every object `prompt` found."""
        mine = [i for i, p in self.names.items() if p == prompt]
        return np.isin(self.labels, mine).reshape(len(self.cams.cams), -1)

    def _detect(self, d, rgb: np.ndarray, t: float, pts: np.ndarray | None, now: np.ndarray | None) -> None:
        """SAM 3 on this frame, its instances renamed to the tracker's ids; the answer is applied `latency` later.
        An instance takes, in turn: the id under it in its own camera (covering half of it, or IoU > 0.3); the id
        of the points that project into it from the other cameras (> 30 % of those landing in the image: the
        other side of a can projects inside its outline; a 3D distance test failed, the cloud keeps each voxel's
        point from one camera only, so two views of a can share no points); a new id. Two instances in one camera
        never share an id."""
        self.t_det = t
        c, n = len(self.cams.cams), self.cams.n_pix
        mine = self.labels.reshape(c, n)
        out = np.zeros((c, n), np.uint8)
        for prompt in self.prompts:
            found, ms = self.sam.labels(rgb, prompt)
            self.det_ms.append(ms)
            self._rename(d, found.reshape(c, n), mine, out, t, pts, now, prompt)
        self.pending = (t + self.latency, self.frame, rgb, out.reshape(c, *self.cams.hw))

    def _rename(self, d, found, mine, out, t, pts, now, prompt) -> None:
        c, n = found.shape
        mine = np.where(np.isin(mine, [i for i, p in self.names.items() if p == prompt]), mine, 0)
        known = []  # (id, points) of this prompt's objects tracked now
        if pts is not None:
            known = [(int(i), pts[now == i]) for i in np.unique(now[now > 0]) if self.names.get(int(i)) == prompt]
        inst = [(ci, k) for ci in range(c) for k in np.unique(found[ci][found[ci] > 0]).tolist()]
        inst.sort(key=lambda ck: -int((found[ck[0]] == ck[1]).sum()))  # big views first: they anchor the 3D match
        for ci, k in inst:
            m = found[ci] == k
            oid, hit = 0, mine[ci][m]
            if (hit > 0).any():
                cand, cnt = np.unique(hit[hit > 0], return_counts=True)
                j = int(np.argmax(cnt))
                if cnt[j] > 0.5 * m.sum() or cnt[j] / (m.sum() + (mine[ci] == cand[j]).sum() - cnt[j]) > 0.3:
                    oid = int(cand[j])
            if not oid and pts is not None:
                share = []
                for j, q in known:
                    px = project(self.cams, d, ci, q)
                    if (px >= 0).sum() >= 10 and not (out[ci] == j).any():
                        share.append((float(m[px[px >= 0]].mean()), j))
                share = [sj for sj in share if sj[0] > 0.3]
                oid = max(share)[1] if share else 0
            if not oid or (out[ci] == oid).any():
                oid = min(set(range(1, 256)) - set(self.seen) - set(out.ravel().tolist()))  # label maps are uint8
            out[ci][m] = oid
            if pts is not None:
                known.append((oid, pts[(self.cams.pix // n == ci) & m[self.cams.pix % n]]))
            self.seen.setdefault(oid, t)
            self.names[oid] = prompt

    @staticmethod
    def nearest(pts: np.ndarray, ids: np.ndarray, ref: np.ndarray, near: float = 0.25) -> int:
        """The id whose points' centre is nearest `ref` (within `near`), 0 if none: "that one" from a pointer."""
        best = [(np.linalg.norm(pts[ids == i].mean(0) - ref), int(i)) for i in np.unique(ids[ids > 0])]
        best = [b for b in best if b[0] < near]
        return min(best)[1] if best else 0

    def close(self) -> None:
        self.seg.close()


def gate(near: np.ndarray, ids: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Identity from 3D, the mask from 2D: of the points near the model at the tracked pose (`near`, Target's
    association), per camera (`cam`: each point's) those of the tracker id that holds most of them this frame
    (each camera tracks on its own: one object may carry a different id in each); all of `near` in a camera
    where no id does. Three identical cans 1 cm apart on a belt: per camera the video model swapped them within
    seconds, the 3D gate does not (but it takes the support and the neighbours' near sides)."""
    out = near.copy()
    for c in np.unique(cam[near]):
        mine = near & (cam == c)
        inside = ids[mine & (ids > 0)]
        if len(inside):
            out[mine] = ids[mine] == np.bincount(inside).argmax()
    return out


def project(cams: DepthCams, d: mujoco.MjData, i: int, p: np.ndarray) -> np.ndarray:
    """Depth-image pixel (flat index) of world points p in camera i, -1 outside the image or behind it (the
    inverse of DepthCams.cloud's back-projection)."""
    cam, (h, w) = cams.cams[i], cams.hw
    q = (p - d.cam_xpos[cam]) @ d.cam_xmat[cam].reshape(3, 3)
    z = -q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.floor(q[:, 0] * cams.f[i] / z + w / 2).astype(int)
        v = np.floor(h / 2 - q[:, 1] * cams.f[i] / z).astype(int)
    ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return np.where(ok, v * w + u, -1)


def crop_feats(seg: SegTrack, rgb: np.ndarray, masks: np.ndarray, hw: tuple, pix: np.ndarray, size: int = 448,
               mirror: bool = False, boxes: dict | None = None, turn: float = 0.0):
    """DINOv2 features of an object's points: per camera a square crop around its mask (10 % margin; `rgb` at
    twice the depth resolution `hw`), resized to `size` px, features on its size/14 patch grid, sampled
    bilinearly at each point's pixel (`pix`: camera * pixels + flat depth pixel). -> ((N, C) unit features, ms).
    `mirror`, `turn` (deg, counter-clockwise): the crops are seen flipped left-right, then turned, and each point
    is sampled where it went: what it looks like from behind (a folded-over flap) or turned. `boxes` {camera: (x0, y0, side)}: crops to reuse; cameras not in
    it get their crop around the mask, written into it (ViT features carry where in the crop a patch is: the same
    unchanged cloth cropped anew after a fold matched 12 cm off)."""
    h, w = hw
    cams = [c for c in range(len(masks)) if masks[c].any()]
    crops, boxes = [], {} if boxes is None else boxes
    for c in cams:
        if c not in boxes:
            v, u = np.divmod(np.flatnonzero(masks[c]), w)
            lo, hi = 2 * np.array([u.min(), v.min()]), 2 * np.array([u.max() + 1, v.max() + 1])
            side = int(1.1 * (hi - lo).max()) + 1
            boxes[c] = (*((lo + hi) // 2 - side // 2).tolist(), side)
        x0, y0, side = boxes[c]
        img = Image.fromarray(rgb[c]).crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.BILINEAR)
        img = img.transpose(Image.FLIP_LEFT_RIGHT) if mirror else img
        crops.append(np.asarray(img.rotate(turn, Image.BILINEAR) if turn else img))
    g = size // 14
    feats, ms = seg.dino(np.ascontiguousarray(np.stack(crops)), (g, g))
    cs, sn, mid = np.cos(np.radians(turn)), np.sin(np.radians(turn)), (g - 1) / 2
    out = np.zeros((len(pix), feats.shape[-1]), np.float32)
    for k, c in enumerate(cams):
        x0, y0, side = boxes[c]
        sel = np.flatnonzero(pix // (h * w) == c)
        v, u = np.divmod(pix[sel] % (h * w), w)
        x, y = ((2 * u + 1) - x0) / side * g - 0.5, ((2 * v + 1) - y0) / side * g - 0.5
        x = 2 * mid - x if mirror else x
        x, y = mid + cs * (x - mid) + sn * (y - mid), mid - sn * (x - mid) + cs * (y - mid)
        x, y = np.clip(x, 0, g - 1), np.clip(y, 0, g - 1)
        i0, j0 = np.minimum(y.astype(int), g - 2), np.minimum(x.astype(int), g - 2)
        a, b = (y - i0)[:, None], (x - j0)[:, None]
        f = feats[k]
        out[sel] = (1 - a) * ((1 - b) * f[i0, j0] + b * f[i0, j0 + 1]) + a * ((1 - b) * f[i0 + 1, j0] + b * f[i0 + 1, j0 + 1])
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9), ms


def match_uv(ref_f: np.ndarray, ref_uv: np.ndarray, f: np.ndarray, prior: np.ndarray | None = None,
             radius: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """Each point takes the uv of the reference point whose feature is most alike: (uv (N, 2), cosine (N,)).
    `prior` (N, 2): look only within `radius` of each point's uv as the model has it (predict, then correct).
    In blocks of points, at most ~4M similarities at once: the whole (N, M) matrix of a zoomed view against a
    24-fold augmented reference (10k x 240k, float64, plus the mask) took 29 GB and the machine down (10-30)."""
    j, best = np.zeros(len(f), int), np.zeros(len(f))
    step = max(1, 4_000_000 // max(1, len(ref_f)))
    for s in range(0, len(f), step):
        sim = f[s : s + step] @ ref_f.T
        if prior is not None:
            sim[((prior[s : s + step, None, :] - ref_uv[None]) ** 2).sum(-1) > radius**2] = -np.inf
        j[s : s + step] = sim.argmax(1)
        best[s : s + step] = sim[np.arange(len(sim)), j[s : s + step]]
    return ref_uv[j], best
