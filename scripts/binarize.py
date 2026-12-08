#!/usr/bin/env python3
"""二値化の比較器（前処理として pen-trace v3 に渡すインク・マスクを作る）。

ねらい: GPT Image 系リファレンスの粒状ノイズ（塗りのザラつき・網点）が、トレーサで
「線」として拾われるのを前段で抑える。どのしきい値の決め方がよいかを、同じ絵の上で
数値（屑粒の数・長い線の骨格長）で比べられる形にする。

出力: 二値画像（白地に黒）/ metrics.csv / 比較グリッド png。原本は読むだけ。

    python binarize.py <input.png> -o <outdir> --methods fixed:128,otsu,... [--despeckle 0]

指標の意味:
  comps          インクの連結成分数
  small          面積<70 かつ 縦横<13px の成分（トレーサの small_islands と同じ基準）= 粒
  speck_kpx      粒の数 / 1000 画素（ノイズの多さ）
  speck_share    インク面積のうち粒が占める割合
  long_skel      骨格長 20px 以上の成分の骨格画素数（線として残る量）
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.filters import threshold_niblack, threshold_sauvola
from skimage.morphology import skeletonize

S8 = np.ones((3, 3), bool)


def load_gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def background(g: np.ndarray, k: int = 15, sigma: float = 2.0) -> np.ndarray:
    """layers.py と同じ考え方の「塗り面」: closing で細い暗部を消してからぼかす。"""
    gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.8)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k) | 1, int(k) | 1))
    B = cv2.morphologyEx(gs, cv2.MORPH_CLOSE, se)
    return cv2.GaussianBlur(B, (0, 0), sigma)


def hysteresis(weak: np.ndarray, strong: np.ndarray) -> np.ndarray:
    """weak の成分のうち、strong を 1 画素でも含むものだけ残す（粒は strong に届かないので落ちる）。"""
    lab, n = ndi.label(weak, structure=S8)
    keep = np.unique(lab[strong & weak])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


# ---- 各手法: 引数は文字列リスト、返り値は bool マスク（True=インク） ----

def m_fixed(g, a):
    t = float(a[0]); return g < t


def m_fixed_blur(g, a):
    t, sigma = float(a[0]), float(a[1])
    return cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma) < t


def m_otsu(g, a):
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return g < t


def m_otsu_blur(g, a):
    sigma = float(a[0])
    gb = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma)
    t, _ = cv2.threshold(gb.astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return gb < t


def m_adapt_mean(g, a):
    bs, C = int(a[0]), float(a[1])
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, bs, C) > 0


def m_adapt_gauss(g, a):
    bs, C = int(a[0]), float(a[1])
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bs, C) > 0


def m_sauvola(g, a):
    ws, k = int(a[0]), float(a[1])
    return g < threshold_sauvola(g, window_size=ws, k=k)


def m_niblack(g, a):
    ws, k = int(a[0]), float(a[1])
    return g < threshold_niblack(g, window_size=ws, k=k)


def m_inkband(g, a):
    """背景 B に対する相対しきい値 + 絶対しきい値（layers.py の素の形）。
    網点は B に均されるので、同じ式で落ちる。"""
    rel, absd = float(a[0]), float(a[1])
    gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.8)
    B = background(g)
    thr = np.minimum(B * rel, absd)
    return (gs < thr) | (B < absd)


def m_inkband_hy(g, a):
    """inkband のヒステリシス版: 芯（thr*hi より暗い）に繋がる画素だけ残す。"""
    rel, absd, hi = float(a[0]), float(a[1]), float(a[2])
    gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.8)
    B = background(g)
    thr = np.minimum(B * rel, absd)
    weak = (gs < thr) | (B < absd)
    strong = (gs < thr * hi) | (B < absd * 0.5)
    return hysteresis(weak, strong)


METHODS = {
    "fixed": m_fixed, "fixed_blur": m_fixed_blur, "otsu": m_otsu, "otsu_blur": m_otsu_blur,
    "adapt_mean": m_adapt_mean, "adapt_gauss": m_adapt_gauss,
    "sauvola": m_sauvola, "niblack": m_niblack,
    "inkband": m_inkband, "inkband_hy": m_inkband_hy,
}
DEFAULTS = {"otsu": [], "inkband": ["0.62", "150"], "inkband_hy": ["0.62", "150", "0.6"]}


def parse_spec(spec: str):
    parts = spec.split(":")
    name, args = parts[0], parts[1:]
    if name not in METHODS:
        raise SystemExit(f"unknown method {name!r}; 使えるのは {', '.join(METHODS)}")
    if not args:
        args = DEFAULTS.get(name, [])
    return name, args


def despeckle(mask: np.ndarray, min_area: int = 0, min_extent: int = 0) -> np.ndarray:
    if min_area <= 0 and min_extent <= 0:
        return mask
    lab, n = ndi.label(mask, structure=S8)
    if not n:
        return mask
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(mask, lab, idx)
    ext = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start)
                    for s in ndi.find_objects(lab)])
    drop = idx[(area < max(min_area, 1)) | (ext < max(min_extent, 1))]
    return mask & ~np.isin(lab, drop)


def metrics(mask: np.ndarray) -> dict:
    h, w = mask.shape
    lab, n = ndi.label(mask, structure=S8)
    out = dict(ink_pct=100.0 * mask.sum() / mask.size, comps=int(n),
               small=0, speck_share=0.0, long_skel=0, skel_px=0)
    if not n:
        return out
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(mask, lab, idx)
    ext = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start)
                    for s in ndi.find_objects(lab)])
    small = (area < 70) & (ext < 13)
    out["small"] = int(small.sum())
    out["speck_share"] = 100.0 * area[small].sum() / max(mask.sum(), 1)
    out["speck_kpx"] = 1000.0 * out["small"] / (h * w / 1000.0)
    sk = skeletonize(mask)
    sk_n = ndi.sum_labels(sk, lab, idx)
    out["skel_px"] = int(sk_n.sum())
    out["long_skel"] = int(sk_n[sk_n >= 20].sum())
    return out


def label_panel(img: np.ndarray, text: str, color=(255, 0, 0)) -> np.ndarray:
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 12], fill=(255, 255, 255))
    d.text((2, 1), text, fill=color)
    return np.asarray(im)


def grid(panels: list[tuple[str, np.ndarray]], out: Path, cols: int = 4, scale: float = 0.6):
    th = [label_panel((np.asarray(Image.fromarray(p).resize(
        (int(p.shape[1] * scale), int(p.shape[0] * scale)), Image.LANCZOS))), t) for t, p in panels]
    h, w = th[0].shape[:2]
    rows = (len(th) + cols - 1) // cols
    canvas = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for i, t in enumerate(th):
        r, c = divmod(i, cols)
        canvas[r * h:r * h + t.shape[0], c * w:c * w + t.shape[1]] = t
    Image.fromarray(canvas).save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--methods", default="fixed:128,otsu,adapt_gauss:31:10,sauvola:31:0.2,inkband,inkband_hy")
    ap.add_argument("--despeckle", type=int, default=0, help="成分の最小面積（0=無効）")
    ap.add_argument("--min-extent", type=int, default=0, help="成分の最小縦横（0=無効）")
    ap.add_argument("--grid", default="grid.png")
    a = ap.parse_args()

    outd = Path(a.outdir); outd.mkdir(parents=True, exist_ok=False)
    g = load_gray(a.image)
    rows = []
    panels = [("original", g)]
    specs = [s.strip() for s in a.methods.split(",") if s.strip()]
    for spec in specs:
        name, args = parse_spec(spec)
        tag = name if not args else name + "_" + "_".join(args)
        mask = METHODS[name](g, args)
        mask = despeckle(mask, a.despeckle, a.min_extent)
        binimg = np.where(mask, 0, 255).astype(np.uint8)
        fn = f"{tag}.png"
        Image.fromarray(binimg).save(outd / fn)
        m = metrics(mask)
        rows.append(dict(method=tag, file=fn, **{k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}))
        # 粒を赤で重ねた確認パネル
        lab, n = ndi.label(mask, structure=S8)
        small = np.zeros_like(mask)
        if n:
            idx = np.arange(1, n + 1)
            area = ndi.sum_labels(mask, lab, idx)
            ext = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start)
                            for s in ndi.find_objects(lab)])
            small = np.isin(lab, idx[(area < 70) & (ext < 13)])
        vis = np.stack([binimg] * 3, -1).astype(np.uint8)
        vis[small] = (255, 0, 0)
        panels.append((f"{tag} ink{m['ink_pct']:.1f}% comp{m['comps']} spk{m['small']}", vis))

    with open(outd / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    grid(panels, outd / a.grid)
    (outd / "methods.json").write_text(json.dumps(
        dict(image=str(Path(a.image).resolve()), shape=list(g.shape), despeckle=a.despeckle,
             min_extent=a.min_extent, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['method']:24s} ink{r['ink_pct']:6.2f}% comp{r['comps']:6d} small{r['small']:6d} "
              f"spk/kpx{r['speck_kpx']:7.2f} share{r['speck_share']:6.2f}% longskel{r['long_skel']:7d}")
    print(f"\n{outd}")


if __name__ == "__main__":
    main()
