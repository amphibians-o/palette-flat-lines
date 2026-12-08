#!/usr/bin/env python3
"""知覚に効く線の指標（Neon 相談 2026-12-08 の①に対応）。

  python metrics_pen.py <画像A> <画像B> <strokes.json> [--n 400]

A=処理前、B=処理後（同じ寸法）。strokes は B の線（または A の線）。出す指標:

  W10_90  線の断面のエッジ幅（px）。線に直交する明るさプロファイルで 10%→90% の距離。
          小さいほど「くっきり」。線のサンプル中央値。
  CV_w    線幅の変動係数（全 line/beta_edge ストロークの半径 r の std/mean）。
  C_edge  線際の局所コントラスト（線芯の暗さと、線の外 2〜4px の明るさの差 / 255）。
  D_break 線長 1000px あたりの途切れ（stroke_metrics の breaks を線長で正規化）。
  grad_max 線に直交する最大勾配（0〜255/px）の中央値。

座標・寸法は strokes のスケールに合わせる（画像寸法と違うときは比率で拡大）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import os  # noqa: E402
UPSTREAM = Path(os.environ.get("PEN_TRACE_UPSTREAM", Path(__file__).resolve().parent / "upstream"))
sys.path.insert(0, str(UPSTREAM / "v3"))
import stroke_metrics  # noqa: E402


def bilinear(g: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = g.shape
    xs = np.clip(xs, 0, w - 1.001); ys = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    ax = xs - x0; ay = ys - y0
    return (g[y0, x0] * (1 - ax) * (1 - ay) + g[y0, x0 + 1] * ax * (1 - ay)
            + g[y0 + 1, x0] * (1 - ax) * ay + g[y0 + 1, x0 + 1] * ax * ay)


def samples(doc: dict, sx: float, sy: float, n: int):
    """線ストローク上から等間隔に点と法線方向を取る。"""
    pts = []
    for s in doc["strokes"]:
        if s["tag"] not in ("line", "beta_edge"):
            continue
        P = np.array([[p["x"] * sx, p["y"] * sy, p["r"] * (sx + sy) / 2] for p in s["points"]], float)
        if len(P) < 3:
            continue
        d = np.diff(P[:, :2], axis=0)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(d, axis=1))])
        if L[-1] < 24:
            continue
        for t in np.linspace(2, L[-1] - 2, max(2, int(L[-1] // 24))):
            i = int(np.searchsorted(L, t))
            i = min(max(i, 1), len(P) - 1)
            p = P[i]
            v = P[i, :2] - P[i - 1, :2]
            nv = np.linalg.norm(v)
            if nv < 1e-6:
                continue
            nrm = np.array([-v[1], v[0]]) / nv
            pts.append((p[0], p[1], nrm[0], nrm[1], p[2]))
    if len(pts) > n:
        idx = np.linspace(0, len(pts) - 1, n).astype(int)
        pts = [pts[i] for i in idx]
    return pts


def profile_metrics(g: np.ndarray, pts, half=6.0, step=0.25):
    offs = np.arange(-half, half + 1e-9, step)
    W, grad, cedge = [], [], []
    for x, y, nx, ny, r in pts:
        prof = bilinear(g, x + nx * offs, y + ny * offs)
        lo = offs < -min(2.0, max(1.0, r))
        hi = offs > min(2.0, max(1.0, r))
        if lo.sum() < 2 or hi.sum() < 2:
            continue
        a, b = prof[lo].min(), prof[hi].max()   # 線は暗いので、内側=暗い / 外側=明るい
        if b - a < 25:      # コントラストが無い所（平坦部）は測らない
            continue
        norm = (prof - a) / (b - a)
        # 左側の立ち上がり（暗→明）
        left = offs < 0
        p_lo = offs[left][np.argmin(norm[left])]
        cross10 = offs[left][len(offs[left]) - 1 - np.argmax(norm[left][::-1] > 0.10)]
        cross90 = offs[left][len(offs[left]) - 1 - np.argmax(norm[left][::-1] > 0.90)]
        W.append(abs(cross90 - cross10))
        grad.append(np.max(np.abs(np.diff(prof) / step)))
        cedge.append((b - a) / 255.0)
    return (float(np.median(W)) if W else float("nan"),
            float(np.median(grad)) if grad else float("nan"),
            float(np.median(cedge)) if cedge else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img_a"); ap.add_argument("img_b"); ap.add_argument("strokes")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()

    A = np.asarray(Image.open(a.img_a).convert("L")).astype(np.float32)
    B = np.asarray(Image.open(a.img_b).convert("L")).astype(np.float32)
    doc = json.loads(Path(a.strokes).read_text(encoding="utf-8"))
    h, w = B.shape
    sx, sy = w / doc["image"]["width"], h / doc["image"]["height"]
    pts = samples(doc, sx, sy, a.n)
    if not pts:
        raise SystemExit("line ストロークが取れない")

    out = {}
    for name, g in (("A", A), ("B", B)):
        Wm, Gm, Ce = profile_metrics(g, pts)
        out[name] = dict(W10_90=round(Wm, 2), grad_max=round(Gm, 1), C_edge=round(Ce, 3))
    rs = np.array([p["r"] * (sx + sy) / 2 for s in doc["strokes"] if s["tag"] in ("line", "beta_edge")
                   for p in s["points"]])
    cv = float(rs.std() / rs.mean()) if rs.size else float("nan")
    m = stroke_metrics.metrics(doc)
    linepx = sum(s.get("len", 0) for s in doc["strokes"] if s["tag"] in ("line", "beta_edge")) or 1.0
    dbreak = 1000.0 * m["breaks"] / linepx
    print(json.dumps(dict(samples=len(pts),
                          A=out["A"], B=out["B"],
                          delta=dict(W10_90=round(out["B"]["W10_90"] - out["A"]["W10_90"], 2),
                                     grad_max_pct=round(100 * (out["B"]["grad_max"] / out["A"]["grad_max"] - 1), 1),
                                     C_edge=round(out["B"]["C_edge"] - out["A"]["C_edge"], 3)),
                          CV_w=round(cv, 4), D_break=round(dbreak, 3),
                          breaks=m["breaks"], linepx=round(linepx, 0)), ensure_ascii=False))


if __name__ == "__main__":
    main()
