#!/usr/bin/env python3
"""pen-trace-binarize の 1 ジョブ実行器。

phase A（既定）: 二値化 → 粒ゲート → トレース（clean/recall）→ judge 用シート作成
  python run_job.py <input.png> --outdir <新規dir> --profiles clean,recall
phase B（judge 後）: ops.json を適用 → 清書線のラスター化 → 並置シート → 処理記録
  python run_job.py <input.png> --outdir <同じdir> --finish --judge-profile clean

原本は読むだけで書き換えない。出力は --outdir に新規作成のみ（既存なら止まる）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from binarize import METHODS, DEFAULTS, load_gray
import gate as G

HERE = Path(__file__).resolve().parent
import os  # noqa: E402
UP = Path(os.environ.get("PEN_TRACE_UPSTREAM", HERE / "upstream"))
JST = timezone(timedelta(hours=9))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd or UP), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def panel(img: np.ndarray, label: str) -> np.ndarray:
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 14], fill=(255, 255, 255))
    d.text((3, 2), label, fill=(200, 0, 0))
    return np.asarray(im)


def side_by_side(items: list[tuple[str, np.ndarray]], out: Path, cols: int = 2, scale: float = 0.85):
    ps = []
    for label, a in items:
        if scale != 1.0:
            a = np.asarray(Image.fromarray(a).resize(
                (int(a.shape[1] * scale), int(a.shape[0] * scale)), Image.LANCZOS))
        ps.append(panel(a, label))
    h, w = ps[0].shape[:2]
    rows = (len(ps) + cols - 1) // cols
    canvas = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for i, p in enumerate(ps):
        r, c = divmod(i, cols)
        canvas[r * h:r * h + p.shape[0], c * w:c * w + p.shape[1]] = p
    Image.fromarray(canvas).save(out)


def osname() -> str:
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion")
        build = int(winreg.QueryValueEx(k, "CurrentBuildNumber")[0])
        disp = winreg.QueryValueEx(k, "DisplayVersion")[0]
        return f"Windows {'11' if build >= 22000 else '10'} {disp} (build {build})"
    except Exception:
        return f"{platform.system()} {platform.release()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--method", default="inkband")
    ap.add_argument("--method-args", default="0.62,150")
    ap.add_argument("--min-len", type=float, default=12.0)
    ap.add_argument("--ground", type=float, default=180.0)
    ap.add_argument("--profiles", default="clean,recall")
    ap.add_argument("--judge-profile", default="clean")
    ap.add_argument("--denoise", default="nlmeans", choices=["nlmeans", "epf", "none"])
    ap.add_argument("--flatten", type=float, default=0.65)
    ap.add_argument("--line-gain", type=float, default=1.0)
    ap.add_argument("--edge-sep", type=float, default=0.0)
    ap.add_argument("--line-sharp", type=float, default=0.0)
    ap.add_argument("--posterize", type=int, default=0)
    ap.add_argument("--matte", type=float, default=0.0)
    ap.add_argument("--sat", type=float, default=1.0)
    ap.add_argument("--contrast", type=float, default=1.0)
    ap.add_argument("--zoom", default="auto", help="拡大領域 x,y,w,h か auto（空文字で拡大なし）")
    ap.add_argument("--finish", action="store_true")
    a = ap.parse_args()

    src = Path(a.image).resolve()
    outd = Path(a.outdir).resolve()
    t0 = time.time()

    if not a.finish:
        outd.mkdir(parents=True, exist_ok=False)
        g = load_gray(str(src))
        args = [x for x in a.method_args.split(",") if x]
        mask = METHODS[a.method](g, args)
        binimg = np.where(mask, 0, 255).astype(np.uint8)
        Image.fromarray(binimg).save(outd / "binarized.png")
        specks, info = G.speck_mask2(mask, g, a.min_len, a.ground)
        clean = g.copy()
        if info["speck_px"]:
            from binarize import background
            B = background(g)
            clean[specks] = np.round(B[specks]).astype(np.uint8)
        Image.fromarray(clean).save(outd / "gated.png")

        prof = [p.strip() for p in a.profiles.split(",") if p.strip()]
        logs = {}
        for p in prof:
            rc, log = run([sys.executable, str(UP / "v3/trace_v3.py"), str(outd / "gated.png"),
                           "-o", str(outd / p), "--profile", p])
            logs[p] = dict(rc=rc, tail=log[-600:])
            if rc != 0:
                raise SystemExit(f"trace {p} failed:\n{log[-1500:]}")
        # judge 用シート（judge する profile だけ）
        jrc, jlog = run([sys.executable, str(UP / "v3/judge_sheet.py"), str(outd / "gated.png"), str(outd / a.judge_profile)])
        mrc, mlog = run([sys.executable, str(UP / "v3/merge_cands.py"), str(outd / "gated.png"), str(outd / a.judge_profile)])
        meta = dict(input=str(src), input_sha256=sha(src), shape=list(g.shape), host=platform.node(),
                    method=a.method, method_args=args, min_len=a.min_len, ground=a.ground,
                    gate=info, profiles=prof, judge_profile=a.judge_profile,
                    started=datetime.now(JST).isoformat(timespec="seconds"),
                    logs=logs, judge_sheet_rc=jrc, merge_cands_rc=mrc)
        (outd / "job.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(dict(gate=info, profiles=prof, outdir=str(outd)), ensure_ascii=False))
        print("次: judge_sheet.png と merge_atlas.png を見て "
              f"{outd / a.judge_profile / 'ops.json'} を書き、--finish で再実行")
        return

    # ---- phase B ----
    meta = json.loads((outd / "job.json").read_text(encoding="utf-8"))
    jp = meta["judge_profile"]
    ops = outd / jp / "ops.json"
    if not ops.exists():
        raise SystemExit(f"ops.json が無い: {ops}")
    rc, log = run([sys.executable, str(UP / "v3/apply_ops.py"), str(outd / jp), str(ops)])
    meta["apply_ops"] = dict(rc=rc, tail=log[-1500:])
    if rc != 0:
        raise SystemExit(f"apply_ops failed:\n{log[-1500:]}")
    vrc, vlog = run([sys.executable, str(UP / "v3/validate_strokes.py"), str(outd / jp / "strokes_final.json")])
    meta["validate"] = dict(rc=vrc, tail=vlog[-1200:])

    renders = {}
    for p in meta["profiles"]:
        js = outd / p / ("strokes_final.json" if p == jp else "strokes.json")
        if not js.exists():
            js = outd / p / "strokes.json"
        pre = outd / p / f"{p}_render"
        rrc, rlog = run([sys.executable, str(UP / "v3/render_v3.py"), str(js), "-o", str(pre),
                         "--original", str(outd / "gated.png")])
        doc = json.loads(js.read_text(encoding="utf-8"))
        ln = np.array([s.get("len", 0) for s in doc["strokes"] if s.get("tag") == "line"])
        if ln.size == 0:
            ln = np.zeros(1)
        renders[p] = dict(json=str(js), png=str(pre) + "_render.png", rc=rrc,
                          metrics=rlog.strip().splitlines()[-1] if rlog.strip() else "",
                          strokes=len(doc["strokes"]), line=int((doc.get("stats") or {}).get("line_strokes", 0)),
                          short=int((ln < 12).sum()), linepx=round(float(ln.sum()), 1))

    items = [("original", load_gray(str(src))), ("binarized (ink mask)", load_gray(str(outd / "binarized.png")))]
    for p in meta["profiles"]:
        items.append((f"{p}: cleaned lines", load_gray(renders[p]["png"])))
    side_by_side(items, outd / "sheet.png", cols=2, scale=0.85 if max(load_gray(str(src)).shape) > 900 else 1.0)

    meta["renders"] = renders

    # 仕上げ: 清書線を色画像へ重ねる（線密着・色味安定・平坦部のノイズ除去）
    fin_dir = outd / f"finish_{jp}"
    crc, clog = run([sys.executable, str(HERE / "composite.py"), str(src), str(renders[jp]["json"]),
                     "-o", str(fin_dir), "--denoise", a.denoise, "--flatten", str(a.flatten),
                     "--line-gain", str(a.line_gain), "--zoom", a.zoom, "--force",
                     "--edge-sep", str(a.edge_sep), "--line-sharp", str(a.line_sharp),
                     "--posterize", str(a.posterize), "--matte", str(a.matte),
                     "--sat", str(a.sat), "--contrast", str(a.contrast)], cwd=HERE)
    cjson = {}
    if (fin_dir / "composite.json").exists():
        cjson = json.loads((fin_dir / "composite.json").read_text(encoding="utf-8"))
    meta["composite"] = dict(rc=crc, tail=clog[-600:], dir=str(fin_dir), metrics=cjson)
    if crc != 0:
        print("composite failed:\n" + clog[-1200:])
    meta["finished"] = datetime.now(JST).isoformat(timespec="seconds")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    (outd / "job.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # 処理記録
    outs = ["binarized.png", "gated.png", "sheet.png",
            f"finish_{jp}/{src.stem}_overlay.png", f"finish_{jp}/{src.stem}_sheet.png"] \
        + [f"{p}/{p}_render_render.png" for p in meta["profiles"]]
    L = [f"# pen-trace-binarize 処理記録 — {src.stem}", "",
         f"- 実行マシン: `{meta['host']}` ({osname()}, Python {platform.python_version()})",
         f"- 開始: {meta['started']} / 終了: {meta['finished']} / 実測 {meta['elapsed_s']}s（phase B のみ）",
         f"- 入力: `{src}` sha256 `{meta['input_sha256']}` {meta['shape'][1]}x{meta['shape'][0]}（読み取りのみ）",
         f"- 二値化: method={meta['method']} args={meta['method_args']} → `binarized.png`",
         f"- 粒ゲート: 骨格長 < {meta['min_len']}px かつ 地 B >= {meta['ground']} の成分を地の明るさへ戻す "
         f"（成分 {meta['gate']['comps']} / 落とした粒 {meta['gate']['specks']} 個 {meta['gate']['speck_px']}px）→ `gated.png`",
         f"- トレース: profile={','.join(meta['profiles'])}（upstream {UP}）",
         f"- judge: `{jp}/judge_sheet.png` と `{jp}/merge_atlas.png` を見て `{jp}/ops.json` を記述 → apply_ops rc={rc}",
         f"- validate_strokes: rc={vrc} `{vlog.strip().splitlines()[-1] if vlog.strip() else ''}`", ""]
    L.append("## 出力")
    for o in outs:
        p = outd / o
        L.append(f"- `{o}` sha256 `{sha(p)}` {Image.open(p).size[0]}x{Image.open(p).size[1]}")
    L.append("")
    L.append("## 実測（線ストローク）")
    for p, r in renders.items():
        L.append(f"- {p}: 総{r['strokes']} / 線{r['line']} / 短い線(<12px) {r['short']} / 線長合計 {r['linepx']}px / {r['metrics']}")
    cj = meta.get("composite", {}).get("metrics") or {}
    if cj:
        L.append("")
        L.append("## 仕上げ（清書線を色へ重ねる）")
        L.append(f"- 設定: denoise={cj.get('denoise')} h={cj.get('nl_h')} / flatten={cj.get('flatten')}（適用領域 {cj.get('flat_regions')}）"
                 f" / line_gain={cj.get('line_gain')} / 線画素 {cj.get('line_px')}")
        L.append(f"- 平坦部の高周波std: {cj.get('flat_hf_before')} → {cj.get('flat_hf_after')}"
                 f"（{cj.get('flat_hf_change_pct')}%） / 平坦部の色差 ΔE={cj.get('flat_dE')}"
                 f" / 線の暗さ {cj.get('line_darken')}L / 変化量 {cj.get('changed_pct')}%")
        L.append(f"- 出力: `{cj.get('output')}`")
    L += ["", "## 生ログ", "```"]
    L += [f"apply_ops: rc={rc}", log.strip()[-800:], f"validate: rc={vrc}", vlog.strip()[-600:]]
    L += ["```"]
    (outd / "record.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(renders, ensure_ascii=False, indent=1))
    print(outd / "record.md")


if __name__ == "__main__":
    main()
