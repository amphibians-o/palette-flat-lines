#!/usr/bin/env python3
"""粒ゲート: 二値化で決めた「線」のうち、短すぎる成分をノイズの粒として落とし、
元絵（グレースケール）のその画素を周囲の地の明るさへ戻す。

二値化そのものをトレーサへ渡すと、暗い塗りがベタに潰れて線が失われる（binarize.py の
比較で実測）。そこで二値化は「どの画素がインク候補か」を決めるためだけに使い、
トレーサには元の濃淡を残した画像を渡す。落とすのは
  * 骨格長が --min-len 未満の成分（粒・かすれ）
  * かつ、その周囲の地が明るい（B >= --ground）ところ
白地に散る粒は落ち、絵の中の小さな描き込み（影の中の短い線）は残る。

    python gate.py <input.png> -o <outdir> [--method inkband_hy] [--method-args 0.62,150,0.6]
                    [--min-len 12] [--ground 180]

出力: <stem>_gate.png（クリーン画像）/ <stem>_speck.png（落とした画素）/ gate.json / gate_sheet.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from binarize import METHODS, DEFAULTS, background, hysteresis, load_gray  # noqa: F401

S8 = np.ones((3, 3), bool)


def speck_mask2(mask: np.ndarray, g: np.ndarray, min_len: float, ground_min: float):
    lab, n = ndi.label(mask, structure=S8)
    out = np.zeros_like(mask)
    info = dict(comps=int(n), specks=0, speck_px=0)
    if not n:
        return out, info
    idx = np.arange(1, n + 1)
    sk = skeletonize(mask)
    skn = ndi.sum_labels(sk, lab, idx)
    B = background(g)
    cand = idx[skn < min_len]
    if not len(cand):
        return out, info
    # 成分ごとの地の明るさ（その成分の画素位置の B の中央値）
    objs = ndi.find_objects(lab)
    keep = []
    for i in cand:
        sl = objs[i - 1]
        sub = B[sl][lab[sl] == i]
        if sub.size and float(np.median(sub)) >= ground_min:
            keep.append(i)
    if keep:
        out = np.isin(lab, keep)
        info.update(specks=len(keep), speck_px=int(out.sum()))
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--method", default="inkband_hy")
    ap.add_argument("--method-args", default="")
    ap.add_argument("--min-len", type=float, default=12.0)
    ap.add_argument("--ground", type=float, default=180.0)
    a = ap.parse_args()

    outd = Path(a.outdir); outd.mkdir(parents=True, exist_ok=False)
    g = load_gray(a.image)
    args = [x for x in a.method_args.split(",") if x] or DEFAULTS.get(a.method, [])
    mask = METHODS[a.method](g, args)
    specks, info = speck_mask2(mask, g, a.min_len, a.ground)

    clean = g.copy()
    if info["speck_px"]:
        B = background(g)
        clean[specks] = np.round(B[specks]).astype(np.uint8)
    stem = Path(a.image).stem
    Image.fromarray(clean).save(outd / f"{stem}_gate.png")
    Image.fromarray(np.where(specks, 0, 255).astype(np.uint8)).save(outd / f"{stem}_speck.png")

    rec = dict(input=str(Path(a.image).resolve()), method=a.method, method_args=args,
               min_len=a.min_len, ground=a.ground, **info)
    # 並置: 元 / 落とした粒（赤）/ クリーン
    vis = np.stack([g] * 3, -1).astype(np.uint8); vis[specks] = (255, 0, 0)
    sheet = np.hstack([np.stack([g] * 3, -1).astype(np.uint8), vis,
                       np.stack([clean] * 3, -1).astype(np.uint8)])
    Image.fromarray(sheet).save(outd / "gate_sheet.png")
    (outd / "gate.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
