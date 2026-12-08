#!/usr/bin/env python3
"""複数のキャラクターリファレンスをまとめて改善する。

    python batch_refs.py --outdir <新規dir> --files a.png,b.png,c.png [--profiles clean,recall]

1枚ごとに: 二値化 → 粒ゲート → trace(clean/recall) → （judge は省略した ops を置く）→ apply →
清書線ラスター → 色に重ねた仕上げ → 記録。最後に一覧シート（仕上げ画像の並置）と summary.csv を出す。
原本は読むだけ。
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PY = sys.executable

SKIP_OPS = {
    "merge": [], "accept_tone_edges": [], "drop_textures": [], "despeckle_cells": [],
    "despeckle_max_len": 16, "erase_cells": [], "reject_betas": [], "milli_cells": [],
    "verdict": "ok",
    "notes": "一括処理のため judge は省略（判定役モデルの検収を通していない）。ops は何もしない側。",
}


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def label(im: np.ndarray, text: str, bar: int = 16) -> np.ndarray:
    p = Image.fromarray(im).convert("RGB")
    d = ImageDraw.Draw(p)
    d.rectangle([0, 0, p.width, bar], fill=(255, 255, 255))
    d.text((3, 3), text, fill=(190, 0, 0))
    return np.asarray(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--files", required=True)
    ap.add_argument("--profiles", default="clean,recall")
    ap.add_argument("--judge-profile", default="clean")
    ap.add_argument("--flatten", type=float, default=0.65)
    ap.add_argument("--denoise", default="nlmeans")
    a = ap.parse_args()

    out = Path(a.outdir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = [Path(x.strip()) for x in a.files.split(",") if x.strip()]
    rows = []
    for f in files:
        stem = f.stem
        jd = out / stem
        if jd.exists():
            print(f"skip {stem}: 既にある"); continue
        t0 = time.time()
        rc, log = run([PY, str(HERE / "run_job.py"), str(f), "--outdir", str(jd),
                       "--profiles", a.profiles, "--judge-profile", a.judge_profile])
        if rc != 0:
            print(f"FAIL phaseA {stem}: {log[-500:]}"); rows.append(dict(stem=stem, error="phaseA")); continue
        (jd / a.judge_profile).mkdir(parents=True, exist_ok=True)
        (jd / a.judge_profile / "ops.json").write_text(json.dumps(SKIP_OPS, ensure_ascii=False, indent=1), encoding="utf-8")
        rc, log = run([PY, str(HERE / "run_job.py"), str(f), "--outdir", str(jd), "--finish",
                       "--judge-profile", a.judge_profile, "--flatten", str(a.flatten),
                       "--denoise", a.denoise, "--zoom", "auto"])
        meta = json.loads((jd / "job.json").read_text(encoding="utf-8"))
        cj = (meta.get("composite") or {}).get("metrics") or {}
        r = dict(stem=stem, src=str(f), size=f"{meta['shape'][1]}x{meta['shape'][0]}", rc=rc,
                 gate_specks=meta["gate"]["specks"], gate_px=meta["gate"]["speck_px"],
                 clean_line=(meta["renders"].get("clean") or {}).get("line"),
                 clean_linepx=(meta["renders"].get("clean") or {}).get("linepx"),
                 recall_line=(meta["renders"].get("recall") or {}).get("line"),
                 recall_linepx=(meta["renders"].get("recall") or {}).get("linepx"),
                 ink=(meta["renders"].get(a.judge_profile) or {}).get("metrics", ""),
                 flat_hf_before=cj.get("flat_hf_before"), flat_hf_after=cj.get("flat_hf_after"),
                 flat_hf_pct=cj.get("flat_hf_change_pct"), flat_dE=cj.get("flat_dE"),
                 line_darken=cj.get("line_darken"), changed_pct=cj.get("changed_pct"),
                 overlay=str(jd / f"finish_{a.judge_profile}" / f"{stem}_overlay.png"),
                 seconds=round(time.time() - t0, 1))
        rows.append(r)
        print(f"{stem:26s} {r['size']:>9s} 粒{r['gate_specks']:3d} 線clean{r['clean_line']:4d} "
              f"hf {r['flat_hf_before']}→{r['flat_hf_after']} ({r['flat_hf_pct']}%) ΔE{r['flat_dE']} "
              f"{r['seconds']}s", flush=True)

    ok = [r for r in rows if r.get("overlay")]
    if ok:
        hh = 420
        panels = []
        for r in ok:
            im = Image.open(r["overlay"]).convert("RGB")
            w = int(im.width * hh / im.height)
            im = np.asarray(im.resize((w, hh), Image.LANCZOS))
            panels.append(label(im, f"{r['stem']}  hf {r['flat_hf_pct']}%  dE{r['flat_dE']}"))
        H = max(p.shape[0] for p in panels)
        W = sum(p.shape[1] for p in panels)
        canvas = np.full((H, W, 3), 255, np.uint8)
        x = 0
        for p in panels:
            canvas[:p.shape[0], x:x + p.shape[1]] = p
            x += p.shape[1]
        Image.fromarray(canvas).save(out / "contact_sheet.png")

    if rows:
        with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        L = ["| 画像 | 寸法 | 粒 | clean線 | clean線長 | recall線 | 平坦hf前→後 | ΔE | 線の暗さ | 出力 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['stem']} | {r.get('size','')} | {r.get('gate_specks','')} | {r.get('clean_line','')} | "
                     f"{r.get('clean_linepx','')} | {r.get('recall_line','')} | {r.get('flat_hf_before','')}→{r.get('flat_hf_after','')} "
                     f"({r.get('flat_hf_pct','')}%) | {r.get('flat_dE','')} | {r.get('line_darken','')} | `{r.get('overlay','')}` |")
        (out / "batch.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
