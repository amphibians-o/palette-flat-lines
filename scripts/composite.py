#!/usr/bin/env python3
"""仕上げ: 清書線を元の色画像へ重ね、線をくっきりさせ、塗りのノイズを落として色味を安定させる。

    python composite.py <color.png> <strokes_final.json> -o <outdir> \
        [--base <安定化済み.png>] [--denoise nlmeans|epf|none] [--nl-h 6] \
        [--flatten 0.65] [--flat-std 6] [--line-gain 1.0] [--zoom x,y,w,h]

流れ:
  1. 色の土台 = --base（ref-stabilize の出力）か元画像
  2. ノイズ低減: nlmeans（圧縮ノイズ向け）/ edgePreservingFilter / none
  3. 平坦部の色をそろえる（--flatten）: 線で区切った領域のうち、内部の色ばらつきが小さい所だけ
     領域の中央値へ寄せる。グラデーションのある面は触らない（色味が動かない）
  4. 清書線（strokes_final.json）を被覆率で重ねる（アンチエイリアス付き、fill は使わない）

出力: <stem>_overlay.png / <stem>_diffx8.png / <stem>_sheet.png / composite.json
原本は読むだけ。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
import os  # noqa: E402
UPSTREAM = Path(os.environ.get("PEN_TRACE_UPSTREAM", HERE / "upstream"))
sys.path.insert(0, str(UPSTREAM / "v3"))
import longfit  # noqa: E402


def load_rgb(p: str) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def coverage(json_path: str) -> np.ndarray:
    doc = json.loads(Path(json_path).read_text(encoding="utf-8"))
    h, w = doc["image"]["height"], doc["image"]["width"]
    return np.clip(longfit.raster(doc["strokes"], (h, w), ss=4, fill=False), 0.0, 1.0)


def flat_boxes(l: np.ndarray, blocks: int = 32, flat_std: float = 6.0) -> list[tuple[int, int]]:
    """平坦なブロックの位置。前後で同じブロック集合を使わないと比較にならない（片方の画像で選び直さない）。"""
    out = []
    for y in range(0, l.shape[0] - blocks, blocks):
        for x in range(0, l.shape[1] - blocks, blocks):
            if l[y:y + blocks, x:x + blocks].std() < flat_std:
                out.append((y, x))
    return out


def hf_on(l: np.ndarray, boxes: list[tuple[int, int]], blocks: int = 32) -> float:
    hp = l - cv2.GaussianBlur(l, (0, 0), 1.2)
    vals = [hp[y:y + blocks, x:x + blocks].std() for y, x in boxes]
    return float(np.median(vals)) if vals else float("nan")


def oklab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    return np.stack([
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_], -1)


def auto_box(cov: np.ndarray) -> tuple[int, int, int, int]:
    """線が最も密な所（顔など）を中心にした拡大領域。"""
    h, w = cov.shape
    k = max(32, int(0.05 * min(h, w)) | 1)
    dens = cv2.blur((cov > 0.4).astype(np.float32), (k, k))
    dens[int(h * 0.62):, :] = 0.0   # キャラ資料は顔〜胴が上側。下半身（足元の細部）に引っ張られない
    dens[:, :int(w * 0.12)] = 0.0   # 左右の外側は文字・カラーガイド・ロゴ。拡大はキャラ側から取る
    dens[:, int(w * 0.88):] = 0.0
    cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    s = int(min(h, w) * 0.32)
    x = int(np.clip(cx - s // 2, 0, max(w - s, 0)))
    y = int(np.clip(cy - s // 2, 0, max(h - s, 0)))
    return x, y, s, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("color")
    ap.add_argument("strokes_json")
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--base", default=None, help="色の土台（ref-stabilize 等の安定化画像）")
    ap.add_argument("--denoise", default="nlmeans", choices=["nlmeans", "epf", "none"])
    ap.add_argument("--nl-h", type=float, default=6.0)
    ap.add_argument("--epf-sigma-s", type=float, default=24.0)
    ap.add_argument("--epf-sigma-r", type=float, default=0.12)
    ap.add_argument("--flatten", type=float, default=0.65, help="0=切る, 1=平坦部を中央値に")
    ap.add_argument("--flat-std", type=float, default=6.0, help="領域内の色ばらつきがこれ未満なら平坦とみなす")
    ap.add_argument("--line-gain", type=float, default=1.0, help="線の濃さ（1=ベタ黒）")
    ap.add_argument("--zoom", default=None, help="拡大する領域 x,y,w,h（元解像度）")
    ap.add_argument("--zoom-scale", type=float, default=2.0)
    ap.add_argument("--force", action="store_true", help="出力先が既にあっても上書きする（自前の再実行用）")
    ap.add_argument("--edge-sep", type=float, default=0.0, help="線の外側1-3pxの局所コントラスト（USM）強さ。0=切る")
    ap.add_argument("--line-sharp", type=float, default=0.0, help="線のAAを締める強さ。0=切る、1.5程度で1px幅に寄る")
    ap.add_argument("--palette", type=int, default=0, help="色数をN色に減らす（アニメ塗りのパレット化）。0=切る")
    ap.add_argument("--bilateral", type=float, default=0.0, help="量子化の前にエッジ保存平滑（sigmaColor）。段差の縞を抑える")
    ap.add_argument("--posterize", type=int, default=0, help="塗り面の明るさをN段に量子化（アニメ塗り寄り）。0=切る")
    ap.add_argument("--matte", type=float, default=0.0, help="ハイライトを抑えてマットに（0..1）")
    ap.add_argument("--sat", type=float, default=1.0, help="彩度の倍率（1.0=そのまま）")
    ap.add_argument("--contrast", type=float, default=1.0, help="コントラスト倍率（1.0=そのまま）")
    ap.add_argument("--replace-line", type=float, default=0.0, help="線の通り道の元の線を局所色で置き換える強さ。0=切る、0.8で元のAAを消す")
    a = ap.parse_args()

    outd = Path(a.outdir); outd.mkdir(parents=True, exist_ok=a.force)
    src = Path(a.color).resolve()
    base_img = load_rgb(str(Path(a.base).resolve() if a.base else src))
    cov = coverage(a.strokes_json)
    if cov.shape != base_img.shape[:2]:
        raise SystemExit(f"寸法不一致: strokes {cov.shape} vs image {base_img.shape[:2]}")

    # 2. ノイズ低減
    if a.denoise == "nlmeans":
        work = cv2.fastNlMeansDenoisingColored(base_img, None, a.nl_h, a.nl_h, 7, 21)
    elif a.denoise == "epf":
        work = cv2.edgePreservingFilter(base_img, flags=cv2.RECURS_FILTER,
                                        sigma_s=a.epf_sigma_s, sigma_r=a.epf_sigma_r)
    else:
        work = base_img.copy()

    # 3. 平坦部の色そろえ（線を境界にした領域のうち、内部ばらつきの小さい所だけ中央値へ）
    flat_regions = 0
    if a.flatten > 0:
        barrier = ndi.binary_dilation(cov > 0.25, iterations=1)
        lab, n = ndi.label(~barrier)
        out = work.astype(np.float32).copy()
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None:
                continue
            m = lab[sl] == i
            if m.sum() < 24:
                continue
            blk = work[sl][m]
            if blk.reshape(-1, 3).std(0).max() >= a.flat_std:
                continue
            med = np.median(blk.reshape(-1, 3), 0)
            sub = out[sl][m]
            out[sl][m] = sub * (1 - a.flatten) + med * a.flatten
            flat_regions += 1
        work = np.clip(np.round(out), 0, 255).astype(np.uint8)

    edge_band_px = 0
    # 3.5 線際マイクロ分離（線の外側 1-3px だけ帯域制限 USM。平坦部は触らない）
    if a.edge_sep > 0:
        core = cv2.dilate((cov > 0.10).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring = cv2.dilate((cov > 0.10).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        band = (ring & ~core).astype(np.float32)[..., None]
        blur = cv2.GaussianBlur(work, (0, 0), 1.0).astype(np.float32)
        work = np.clip(work.astype(np.float32) + a.edge_sep * band * (work.astype(np.float32) - blur), 0, 255)
        work = np.round(work).astype(np.uint8)
        edge_band_px = int(band.sum())

    # 3.55 画風の調整（フラット/マット）: 色は保ち、明るさの段と光沢だけ動かす
    if a.contrast != 1.0:
        work = np.clip((work.astype(np.float32) / 255.0 - 0.5) * a.contrast + 0.5, 0, 1) * 255
        work = work.round().astype(np.uint8)
    if a.matte > 0:
        # つや消し: 明るい上位だけを頭打ちにする（全体を暗くしない）。平均の明るさはほぼ動かさない
        lab_m = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
        Lm = lab_m[..., 0].astype(np.float32) / 255.0
        p80 = float(np.percentile(Lm, 80))
        over = np.clip((Lm - p80) / max(1.0 - p80, 1e-3), 0, 1)
        Lm2 = Lm - a.matte * 0.35 * over * (1.0 - p80)
        lab_m[..., 0] = np.clip(Lm2 * 255.0, 0, 255).round().astype(np.uint8)
        work = cv2.cvtColor(lab_m, cv2.COLOR_LAB2RGB)
    if a.sat != 1.0:
        hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * a.sat, 0, 255)
        work = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    posterized_regions = 0
    if a.palette > 1:
        work = np.asarray(Image.fromarray(work).convert("P", palette=Image.ADAPTIVE, colors=a.palette).convert("RGB"))
    if a.bilateral > 0:
        work = cv2.bilateralFilter(work, 9, a.bilateral, 9)
    if a.posterize > 1:
        barrier = ndi.binary_dilation(cov > 0.25, iterations=1)
        lab, n = ndi.label(~barrier)
        Lw = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        Lq = Lw.copy(); quad = 0
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None:
                continue
            m = lab[sl] == i
            if m.sum() < 64:
                continue
            v = Lw[sl][m]
            lo, hi2 = np.percentile(v, 8), np.percentile(v, 92)
            if hi2 - lo < 8:
                continue                     # 元から平坦な所は触らない
            step = max((hi2 - lo) / (a.posterize - 1), 1.0)
            q = np.clip(np.round((v - lo) / step) * step + lo, 0, 255)   # 段に寄せるだけ。範囲外へは潰さない
            Lq[sl][m] = q; quad += 1
        lab_img = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
        lab_img[..., 0] = np.clip(Lq, 0, 255).astype(np.uint8)
        work = cv2.cvtColor(lab_img, cv2.COLOR_LAB2RGB)
        posterized_regions = quad

    # 3.6 線の通り道の元の線を消す（重ねると元のAAと合成されて線が太るため）
    if a.replace_line > 0:
        corr = (cv2.dilate((cov > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).astype(np.float32)[..., None]
        flat = cv2.GaussianBlur(work, (0, 0), 3.0).astype(np.float32)
        work = np.clip(work.astype(np.float32) * (1 - a.replace_line * corr)
                       + flat * (a.replace_line * corr), 0, 255).round().astype(np.uint8)
        replace_px = int(corr.sum())

    # 4. 清書線を重ねる（被覆率で減光）
    c = cov
    if a.line_sharp > 0:                      # AA を締める（0.5 中心でコントラストを上げる）
        c = np.clip((cov - 0.5) * (1.0 + a.line_sharp) + 0.5, 0, 1)
    g = np.clip(c * a.line_gain, 0, 1)[..., None]
    out = np.clip(work.astype(np.float32) * (1.0 - g), 0, 255).astype(np.uint8)

    # 指標
    lb, la = (cv2.cvtColor(x, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) for x in (base_img, out))
    # 元画像で平坦なブロックを選び、線が載らないブロックだけを使う（線の逸脱とノイズ低減を混ぜない）
    boxes = [(y, x) for y, x in flat_boxes(lb, flat_std=a.flat_std)
             if cov[y:y + 32, x:x + 32].max() < 0.05]
    hf0, hf1 = hf_on(lb, boxes), hf_on(la, boxes)
    de = np.linalg.norm(oklab(base_img) - oklab(out), axis=-1)
    flat_de = float(np.median([de[y:y + 24, x:x + 24].mean() for y, x in boxes])) if boxes else float("nan")
    line_px = cov > 0.5
    line_darken = float(np.median(lb[line_px] - la[line_px])) if line_px.any() else float("nan")
    rec = dict(
        color=str(src), base=a.base, strokes=str(Path(a.strokes_json).resolve()),
        denoise=a.denoise, nl_h=a.nl_h, flatten=a.flatten, flat_regions=flat_regions,
        posterize=a.posterize, matte=a.matte, sat=a.sat, contrast=a.contrast, bilateral=a.bilateral,
        line_gain=a.line_gain, line_px=int(line_px.sum()),
        flat_hf_before=round(hf0, 2), flat_hf_after=round(hf1, 2),
        flat_hf_change_pct=(round(100 * (hf1 - hf0) / hf0, 1) if hf0 else None),
        flat_dE=round(flat_de, 2), line_darken=round(line_darken, 1),
        changed_pct=round(100 * float(np.abs(out.astype(int) - base_img).mean()) / 255, 2),
        edge_sep_band_px=edge_band_px, replace_px=locals().get("replace_px", 0),
        posterized_regions=posterized_regions, palette=a.palette)

    stem = src.stem
    Image.fromarray(out).save(outd / f"{stem}_overlay.png")
    diff = np.clip(np.abs(out.astype(int) - base_img).astype(np.int16) * 8, 0, 255).astype(np.uint8)
    Image.fromarray(diff).save(outd / f"{stem}_diffx8.png")

    # 並置シート: 元 / 仕上げ / 差分x8 / 拡大
    panels = [("original", base_img), ("overlay (clean lines + flat color)", out), ("diff x8", diff)]
    zoom_box = None
    if a.zoom:
        if a.zoom == "auto":
            zx, zy, zw, zh = auto_box(cov)
        else:
            zx, zy, zw, zh = [int(v) for v in a.zoom.split(",")]
        zoom_box = [zx, zy, zw, zh]
        s = a.zoom_scale
        crop = lambda im: np.asarray(Image.fromarray(im[zy:zy + zh, zx:zx + zw]).resize(
            (int(zw * s), int(zh * s)), Image.LANCZOS))
        panels.append((f"zoom x{s:g} original", crop(base_img)))
        panels.append((f"zoom x{s:g} overlay", crop(out)))
    rec["zoom"] = zoom_box

    def lab_panel(im, t, maxw=1400):
        p = Image.fromarray(im).convert("RGB")
        if p.width > maxw:                      # 大きい絵は並置用に縮める（縮めないと判読できない）
            p = p.resize((maxw, int(p.height * maxw / p.width)), Image.LANCZOS)
        d = ImageDraw.Draw(p)
        d.rectangle([0, 0, p.width, 14], fill=(255, 255, 255)); d.text((3, 2), t, fill=(200, 0, 0))
        return np.asarray(p)

    H = max(lab_panel(p, t).shape[0] for t, p in panels)
    W = sum(lab_panel(p, t).shape[1] for t, p in panels)
    canvas = np.full((H, W, 3), 255, np.uint8)
    x0 = 0
    for t, p in panels:
        lp = lab_panel(p, t)
        canvas[:lp.shape[0], x0:x0 + lp.shape[1]] = lp
        x0 += lp.shape[1]
    Image.fromarray(canvas).save(outd / f"{stem}_sheet.png")

    rec["output"] = str(outd / f"{stem}_overlay.png")
    (outd / "composite.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("color", "base", "strokes", "output")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
