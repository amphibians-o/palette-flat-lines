#!/usr/bin/env python3
"""カラーパレット基準の量子化（鮮やかな色を潰さない）。

適応パレット（Pillow ADAPTIVE）や Lab k-means だけだと、面積の小さい鮮やかな色（宝石の紫、金の反射）が
近い色に吸収されて彩度が落ちる。ここでは **色相ごとに彩度の代表を確保**してから、全画素を Lab 距離で
最寄りのパレットへ寄せる。

    python palette_lock.py <画像.png> -o <新規dir> [--n 10] [--vivid 4] [--from <基準画像>]

  --n      パレットの基本色数（面積で取る）
  --vivid  彩度の高い所から追加で確保する色数（既定 n//3、2以上）
  --from   パレットの抽出元（既定=入力。基準パレット画像を渡すとその色に寄せる）

出力: <stem>_pal.png / palette.json（hex・占有率・Lab・彩度）/ palette_sheet.png（見本）
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def hex_of(lab: np.ndarray) -> str:
    rgb = cv2.cvtColor(np.uint8([[lab]]), cv2.COLOR_LAB2RGB)[0, 0]
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def kmeans_lab(px: np.ndarray, k: int, iters: int = 12) -> np.ndarray:
    k = max(1, min(k, len(px)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, iters, 0.5)
    _, lab, centers = cv2.kmeans(px.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return centers


def extract_palette(img_lab: np.ndarray, n: int, vivid: int) -> tuple[np.ndarray, list]:
    """面積で n 色 + 彩度上位から vivid 色。近すぎる色は統合。"""
    px = img_lab.reshape(-1, 3).astype(np.float32)
    if len(px) > 300000:
        idx = np.random.default_rng(0).choice(len(px), 300000, replace=False)
        px = px[idx]
    base = kmeans_lab(px, n)
    # 彩度（Lab のクロマ）
    chroma = np.linalg.norm(px[:, 1:], axis=1)
    hi = px[chroma >= np.percentile(chroma, 96)] if len(px) else px
    if vivid > 0 and len(hi) > 200:
        extra = kmeans_lab(hi, vivid)
    else:
        extra = np.zeros((0, 3), np.float32)
    cand = np.vstack([base, extra])
    # ΔE(Lab ユークリッド) 4 未満は同色とみなして統合
    keep = []
    for c in cand:
        if all(np.linalg.norm(c - k) >= 4.0 for k in keep):
            keep.append(c)
    return np.array(keep, np.float32), px


def map_to_palette(img_lab: np.ndarray, pal: np.ndarray) -> np.ndarray:
    flat = img_lab.reshape(-1, 3).astype(np.float32)
    # パレット数は小さいので総当たりで近傍を取る
    d = ((flat[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
    idx = d.argmin(1)
    out = pal[idx].reshape(img_lab.shape)
    return out, idx.reshape(img_lab.shape[:2])


def chroma_stats(img_lab: np.ndarray) -> dict:
    ab = img_lab[..., 1:].astype(np.float32) - 128.0
    c = np.linalg.norm(ab, axis=-1)
    return dict(mean_chroma=round(float(c.mean()), 2), p99_chroma=round(float(np.percentile(c, 99)), 2),
                vivid_px_pct=round(100 * float((c > 40).mean()), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--vivid", type=int, default=0, help="0=自動で n//3")
    ap.add_argument("--from", dest="src_palette", default=None)
    ap.add_argument("--hex", default=None, help="基準パレットをhexで明示: \"#ffffff,#1a1a1a,#c8a24a\"（指定時は抽出しない）")
    a = ap.parse_args()

    outd = Path(a.outdir); outd.mkdir(parents=True, exist_ok=False)
    img = np.asarray(Image.open(a.image).convert("RGB"))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    vivid = a.vivid or max(2, a.n // 3)
    if a.hex:
        cols = [h.strip() for h in re.split(r"[,;\s]+", a.hex) if h.strip()]
        rgb = np.array([[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for h in cols], np.uint8)[None]
        pal = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    else:
        src = np.asarray(Image.open(a.src_palette).convert("RGB")) if a.src_palette else img
        pal, _ = extract_palette(cv2.cvtColor(src, cv2.COLOR_RGB2LAB), a.n, vivid)
    out_lab, idx = map_to_palette(lab, pal)
    out = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    stem = Path(a.image).stem
    Image.fromarray(out).save(outd / f"{stem}_pal.png")

    counts = np.bincount(idx.ravel(), minlength=len(pal))
    share = counts / counts.sum()
    order = np.argsort(-share)
    rec = dict(input=str(Path(a.image).resolve()), palette_src=str(Path(a.src_palette).resolve()) if a.src_palette else None,
               n=a.n, vivid=vivid, colors=len(pal),
               palette=[dict(hex=hex_of(pal[i]), lab=[round(float(v), 1) for v in pal[i]],
                             chroma=round(float(np.linalg.norm(pal[i][1:])), 1),
                             share_pct=round(100 * float(share[i]), 2)) for i in order],
               before=chroma_stats(lab), after=chroma_stats(out_lab))
    (outd / "palette.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")

    # 見本シート: 元画像の縮小 / パレット見本 / 量子化後
    sw = 64
    sheet = Image.new("RGB", (sw * len(pal), sw + 28), "white")
    d = ImageDraw.Draw(sheet)
    for j, i in enumerate(order):
        col = tuple(int(v) for v in cv2.cvtColor(np.uint8([[pal[i]]]), cv2.COLOR_LAB2RGB)[0, 0])
        d.rectangle([j * sw, 0, (j + 1) * sw - 1, sw], fill=col)
        d.text((j * sw + 3, sw + 4), f"{hex_of(pal[i])}", fill=(0, 0, 0))
        d.text((j * sw + 3, sw + 15), f"{100*share[i]:.1f}%", fill=(90, 90, 90))
    thumb = Image.fromarray(out).resize((sheet.width, int(out.shape[0] * sheet.width / out.shape[1])), Image.LANCZOS)
    canvas = Image.new("RGB", (sheet.width, sheet.height + thumb.height), "white")
    canvas.paste(sheet, (0, 0)); canvas.paste(thumb, (0, sheet.height))
    canvas.save(outd / "palette_sheet.png")
    print(json.dumps({k: rec[k] for k in ("n", "vivid", "colors", "before", "after")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
