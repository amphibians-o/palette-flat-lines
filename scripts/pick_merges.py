#!/usr/bin/env python3
"""統合候補の決定的な選別（judge の代わりにする trial。上流の VLM judge を差し替える位置）。

`merge_cands.json` の各候補は「端どうしの隙間 gap(px)」と「接線の食い違い dev(度)」を持つ。
VLM の代わりに、幾何だけで確からしい組（間近で、ほぼ一直線に続く）だけを選ぶ。
上流 docs/design.md §3.3 のとおり幾何は安全網として弱い（別の線でも向きと隙間が合えば繋がる）ので、
これは**判定の代替ではなく trial**。効果は stroke_metrics の breaks / Lw / long_pct で測る。

    python pick_merges.py <outdir> [--max-gap 8] [--max-dev 6] [--allow-junction] [--write]

--write で <outdir>/ops_auto.json を書く（既存 ops.json は触らない）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--max-gap", type=float, default=8.0)
    ap.add_argument("--max-dev", type=float, default=6.0)
    ap.add_argument("--allow-junction", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    out = Path(a.outdir).resolve()
    cands = json.loads((out / "merge_cands.json").read_text(encoding="utf-8"))
    take, why = [], []
    for c in cands:
        kind_j = (not a.allow_junction) and ("junction" in c.get("kinds", []))
        ok = c["gap"] <= a.max_gap and c["dev"] <= a.max_dev and not kind_j
        why.append(dict(mid=c["mid"], gap=c["gap"], dev=c["dev"], kinds=c.get("kinds"), at=c.get("at"),
                        take=bool(ok), reason=("ok" if ok else
                                               ("junction" if kind_j else
                                                ("gap>%.0f" % a.max_gap if c["gap"] > a.max_gap else
                                                 "dev>%.0f" % a.max_dev)))))
        if ok:
            take.append(c["mid"])

    print(f"{out.name}: 候補 {len(cands)} / 採用 {len(take)} → {take}")
    for w in why:
        mark = "O" if w["take"] else "."
        print(f"  {mark} M{w['mid']:<3d} gap{w['gap']:5.1f} dev{w['dev']:5.1f} {str(w['kinds']):28s} {w['reason']}")

    if a.write:
        ops = {"merge": take, "accept_tone_edges": [], "drop_textures": [], "despeckle_cells": [],
               "despeckle_max_len": 16, "erase_cells": [], "reject_betas": [], "milli_cells": [],
               "verdict": "ok",
               "notes": f"決定的選別（gap<={a.max_gap}, dev<={a.max_dev}, junction除外）で {len(take)} 組。"
                        f"VLM judge の代替 trial。"}
        (out / "ops_auto.json").write_text(json.dumps(ops, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  wrote {out / 'ops_auto.json'}")


if __name__ == "__main__":
    main()
