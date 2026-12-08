#!/usr/bin/env python3
"""統合 trial の前後を測る（1画像 or 複数）。

    python merge_trial.py <jobdir> [<jobdir> ...] [--max-gap 8] [--max-dev 6] [--apply]

jobdir = run_job.py の出力（<jobdir>/clean/strokes.json がある所）。
--apply を付けると ops_auto.json を作って apply_ops を実行し、strokes_final.json を更新する。
どちらの場合も stroke_metrics を before/after で出し、render_v3 で ink recall/precision も測る。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import os  # noqa: E402
UP = Path(os.environ.get("PEN_TRACE_UPSTREAM", HERE / "upstream"))
sys.path.insert(0, str(UP / "v3"))
import stroke_metrics  # noqa: E402


def m(doc) -> dict:
    r = stroke_metrics.metrics(doc)
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}


def render_quality(job: Path, strokes: Path, profile: str) -> str:
    pre = job / profile / "trial_render"
    p = subprocess.run([sys.executable, str(UP / "v3/render_v3.py"), str(strokes), "-o", str(pre),
                        "--original", str(job / "gated.png")],
                       cwd=str(UP), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (p.stdout or "").strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-200:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--profile", default="clean")
    ap.add_argument("--max-gap", type=float, default=8.0)
    ap.add_argument("--max-dev", type=float, default=6.0)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--allow-junction", action="store_true")
    a = ap.parse_args()

    for j in a.jobs:
        job = Path(j).resolve()
        out = job / a.profile
        s_json = out / "strokes.json"
        doc0 = json.loads(s_json.read_text(encoding="utf-8"))
        before = m(doc0)
        line = f"{job.name}: 候補ライン "
        if a.apply:
            r = subprocess.run([sys.executable, str(HERE / "pick_merges.py"), str(out),
                                "--max-gap", str(a.max_gap), "--max-dev", str(a.max_dev), "--write"]
                               + (["--allow-junction"] if a.allow_junction else []),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            first = (r.stdout or "").strip().splitlines()[0] if r.stdout else "pick failed"
            ar = subprocess.run([sys.executable, str(UP / "v3/apply_ops.py"), str(out), str(out / "ops_auto.json")],
                                cwd=str(UP), capture_output=True, text=True, encoding="utf-8", errors="replace")
            applied = [l for l in (ar.stdout or "").splitlines() if l.startswith("applied")]
            print(f"{job.name}\n  {first}\n  {applied[0] if applied else ar.stderr[-300:]}")
            if ar.returncode != 0:
                continue
        s_final = out / "strokes_final.json"
        after = m(json.loads(s_final.read_text(encoding="utf-8"))) if s_final.exists() else before
        key = ["n_lines", "breaks", "Lw", "long_pct", "cp100", "infl100"]
        print("  " + " / ".join(f"{k} {before[k]}→{after[k]}" for k in key if k in before))
        print("  ink " + (render_quality(job, s_final if s_final.exists() else s_json, a.profile)
                          if s_final.exists() else "n/a"))


if __name__ == "__main__":
    main()
