#!/usr/bin/env python3
"""Post-episode visual diagnostic sheet generator & real-robot perception/policy auto-tuner.

Usage:
  # Audit latest run (generates 3-panel Before / Segmentation / After sheet + proposed param updates):
  python scripts/tune_after_run.py logs/clear_v2_2026_11_24_r5

  # Apply bounded, logged real-robot RL parameter updates to config/perception_params.json:
  python scripts/tune_after_run.py logs/clear_v2_2026_11_24_r5 --apply
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw

PROJ = Path(__file__).resolve().parent.parent
PERC_CFG_PATH = PROJ / "config" / "perception_params.json"
BANDIT_PATH = PROJ / "config" / "grasp_bandit.json"
HISTORY_PATH = PROJ / "config" / "tuning_history.jsonl"


def _clamp(val: float, lo: float, hi: float) -> float:
    return round(max(float(lo), min(float(hi), float(val))), 4)


def build_summary_sheet(log_dir: Path, report: dict, proposals: list[dict]) -> Path | None:
    """Create a 3-panel side-by-side Before / Start-Seg / Final-Seg visual audit sheet."""
    diag_dir = log_dir / "diagnostics"
    scans = report.get("scans", [])
    if not scans:
        return None
    s0 = scans[0]
    sf = scans[-1]
    p_raw = diag_dir / s0.get("raw_img", "")
    p_seg0 = diag_dir / s0.get("seg_img", "")
    p_segf = diag_dir / sf.get("seg_img", "")
    if not (p_raw.exists() and p_seg0.exists()):
        return None

    panels = [("1. START RAW", Image.open(p_raw)), ("2. START 3D SEG & REJ", Image.open(p_seg0))]
    if p_segf.exists():
        panels.append(("3. FINAL AUDIT & LEFTOVER", Image.open(p_segf)))
    elif (log_dir / "99_final_home.png").exists():
        panels.append(("3. FINAL DESKTOP", Image.open(log_dir / "99_final_home.png")))

    pw, ph = 640, 360
    hdr_h = 54
    sheet = Image.new("RGB", (pw * len(panels), ph + hdr_h), (18, 20, 26))
    dr = ImageDraw.Draw(sheet)
    title = (
        f"Episode Audit: {log_dir.name}  |  OK={report.get('n_ok', 0)}/{report.get('n_items', 0)} "
        f"({report.get('success_rate', 0.0)*100:.0f}%)  |  Elapsed={report.get('elapsed_s', 0):.0f}s  |  "
        f"Tuning proposals={len(proposals)}"
    )
    dr.text((14, 10), title, fill=(130, 235, 175))
    if proposals:
        sub = " | ".join(f"{p['param']}: {p['old']}->{p['new']} ({p['reason']})" for p in proposals[:3])
        dr.text((14, 30), sub[:185], fill=(255, 200, 95))
    else:
        dr.text((14, 30), "All perception & grasp metrics nominal - no parameter drift detected.", fill=(180, 195, 215))

    for i, (label, img) in enumerate(panels):
        thumb = img.resize((pw, ph), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (i * pw, hdr_h))
        dr.rectangle([i * pw + 6, hdr_h + 6, i * pw + 230, hdr_h + 26], fill=(15, 18, 24))
        dr.text((i * pw + 12, hdr_h + 10), label, fill=(240, 245, 255))

    out_path = log_dir / "episode_summary_sheet.png"
    sheet.save(out_path)
    return out_path


def analyze_and_propose(report: dict, cfg: dict) -> tuple[list[str], list[dict]]:
    """Inspect episode scans, rejected masks, and pick outcomes to propose bounded parameter updates."""
    params = dict(cfg.get("params", {}))
    bounds = cfg.get("bounds", {})
    findings: list[str] = []
    deltas: dict[str, tuple[float, str]] = {}

    def _propose(key: str, delta: float, reason: str):
        if key not in params or key not in bounds:
            return
        cur = float(params[key])
        lo, hi = bounds[key]
        nxt = _clamp(cur + delta, lo, hi)
        if abs(nxt - cur) > 1e-6:
            deltas[key] = (nxt, reason)

    scans = report.get("scans", [])
    results = report.get("results", [])

    # 1. Inspect final HOME scan for leftover objects that were borderline-rejected!
    final_scans = [s for s in scans if "final" in s.get("tag", "")]
    final_scan = final_scans[-1] if final_scans else (scans[-1] if scans else None)
    if final_scan is not None:
        rej_final = final_scan.get("rejected", [])
        # Borderline finger-overlap rejection (0.20..0.58) at episode end -> likely a real corner item clipped by finger mask!
        border_finger = [r for r in rej_final if r.get("reason") == "finger_overlap" and 0.20 <= float(r.get("val", 1.0)) <= 0.58]
        if border_finger:
            r0 = border_finger[0]
            bb = r0.get("bbox_uv", [0, 0, 0, 0])
            u_mid = 0.5 * (bb[0] + bb[2])
            findings.append(
                f"Final scan had {len(border_finger)} borderline finger-mask rejection(s) (ov={r0.get('val')}, u={u_mid:.0f})"
            )
            _propose("finger_overlap_reject_frac", +0.04, "borderline_corner_item_clipped")
            if u_mid > 700:
                _propose("right_finger_u_min_norm", +0.005, "give_bottom_right_object_margin")
            elif u_mid < 500:
                _propose("left_finger_u_max_norm", -0.005, "give_bottom_left_object_margin")

        # Borderline low-contrast flat item left behind at episode end
        low_c = [r for r in rej_final if r.get("reason") == "low_contrast" and float(r.get("val", 0.0)) >= 16.0]
        if low_c:
            findings.append(f"Final scan rejected {len(low_c)} flat item(s) on RGB contrast (val={low_c[0].get('val')})")
            _propose("flat_rgb_contrast_min", -2.0, "recover_low_contrast_flat_item")

        # Borderline drop-box pad rejection of small non-box tabletop item sitting OUTSIDE the drop box
        wb_lo_y = float(final_scan["white_box"]["lo"][1]) if final_scan.get("white_box") else 0.21
        box_pad = [
            r
            for r in rej_final
            if r.get("reason") == "drop_box_pad"
            and int(r.get("area", 99999)) < 12000
            and r.get("ctr_xy") is not None
            and float(r["ctr_xy"][1]) < wb_lo_y
        ]
        if box_pad:
            findings.append(f"Final scan had {len(box_pad)} small item(s) outside drop box clipped by drop_box_pad")
            _propose("sam_box_pad_xy_m", -0.002, "recover_item_beside_drop_box")

    # 2. Inspect pick outcomes for false picks / empty-air / slip patterns
    n_visual_fail = sum(1 for r in results if "visual_verify_failed" in str(r.get("reason", "")))
    n_no_contact = sum(1 for r in results if "no_contact" in str(r.get("reason", "")))
    n_slipped = sum(1 for r in results if "slipped" in str(r.get("reason", "")))
    if n_visual_fail > 0:
        findings.append(f"Detected {n_visual_fail} post-drop visual verification failure(s) (RL bandit already corrected)")
    if n_no_contact >= 2:
        findings.append(f"{n_no_contact} no_contact misses -> check finger/subpart ghosts or specular height")
    if n_slipped > 0:
        findings.append(f"{n_slipped} mid-lift slip-out(s) caught cleanly before drop")

    # 3. Check for over-splitting (subpart dedup count vs accepted count in scan_01)
    if scans:
        s0 = scans[0]
        n_sub = sum(1 for r in s0.get("rejected", []) if r.get("reason") == "subpart_dedup")
        findings.append(
            f"Initial scan '{s0.get('tag')}': {s0.get('n_accepted')} accepted, {s0.get('n_rejected')} borderline rejected ({n_sub} subparts merged)"
        )

    proposals = [
        {"param": k, "old": params[k], "new": v_new, "reason": rsn}
        for k, (v_new, rsn) in deltas.items()
    ]
    return findings, proposals


def summarize_bandit() -> str:
    if not BANDIT_PATH.exists():
        return "Bandit file not found."
    try:
        b = json.loads(BANDIT_PATH.read_text())
        n = int(b.get("n_updates", 0))
        hist = b.get("history", [])
        recent = hist[-20:]
        sr = sum(1 for h in recent if h.get("reward", 0.0) > 0.5) / max(1, len(recent))
        by_strat: dict[str, list[float]] = {}
        for h in hist[-40:]:
            st = str(h.get("meta", {}).get("strategy", "unknown")).split("_shift")[0].split("_rot")[0]
            by_strat.setdefault(st, []).append(float(h.get("reward", 0.0)))
        top_s = sorted(by_strat.items(), key=lambda kv: sum(kv[1]) / len(kv[1]), reverse=True)[:4]
        s_str = ", ".join(f"{k}:{sum(v)/len(v):+.2f}({len(v)})" for k, v in top_s)
        return f"LinUCB updates={n}, rolling20 SR={sr*100:.0f}% | recent strategies: {s_str}"
    except Exception as e:
        return f"Bandit parse error: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-episode visual audit & bounded real-robot perception/policy auto-tuner")
    ap.add_argument("log_dir", type=str, help="Path to run log directory (e.g., logs/clear_v2_2026_11_24_r5)")
    ap.add_argument("--apply", action="store_true", help="Apply proposed bounded parameter updates to config/perception_params.json")
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    rep_path = log_dir / "episode_report.json"
    if not rep_path.exists():
        print(f"ERROR: {rep_path} not found. Run a clear_table episode with diagnostics enabled first.", file=sys.stderr)
        return 1

    report = json.loads(rep_path.read_text())
    cfg = json.loads(PERC_CFG_PATH.read_text()) if PERC_CFG_PATH.exists() else {"version": 1, "params": {}, "bounds": {}}
    findings, proposals = analyze_and_propose(report, cfg)
    sheet_path = build_summary_sheet(log_dir, report, proposals)

    print(f"=== Post-Episode Real-Robot Audit: {log_dir.name} ===")
    print(f"  Result : {report.get('n_ok')}/{report.get('n_items')} OK ({report.get('success_rate', 0)*100:.1f}%) in {report.get('elapsed_s')}s")
    print(f"  Bandit : {summarize_bandit()}")
    if sheet_path is not None:
        print(f"  Sheet  : {sheet_path}")
    print("  Findings:")
    for f in findings:
        print(f"    - {f}")
    if proposals:
        print("  Proposed bounded parameter updates:")
        for p in proposals:
            print(f"    * {p['param']}: {p['old']} -> {p['new']}  ({p['reason']})")
        if args.apply:
            for p in proposals:
                cfg["params"][p["param"]] = p["new"]
            PERC_CFG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")
            with HISTORY_PATH.open("a") as fh:
                fh.write(json.dumps({"ts": time.time(), "log_dir": str(log_dir), "applied": proposals}) + "\n")
            print(f"  [APPLIED] Updated {PERC_CFG_PATH} and logged to {HISTORY_PATH}!")
        else:
            print("  (Dry-run: re-run with --apply to persist these updates to config/perception_params.json)")
    else:
        print("  No parameter changes needed — perception & policy nominal!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
