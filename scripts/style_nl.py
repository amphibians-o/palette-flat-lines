#!/usr/bin/env python3
"""日本語の指示 → composite.py のパラメータ（画風の調整を言語で行う層）。

    python style_nl.py "もっとフラットでマットな感じ"

出力: 解釈したパラメータ（JSON）、人が読む要約、そのまま実行できる composite.py のコマンド例。
語彙はここに足していく（1語=1行、閾値は数値で）。
"""
from __future__ import annotations

import argparse
import json
import re

# (正規表現, {パラメータ: 値}, 説明)
RULES = [
    (r"もっと強くフラット|極端にフラット|完全にアニメ塗り|色数.*(8|少な)", {"palette": 8, "flatten": 1.0}, "8色パレット（最強）"),
    (r"アニメ塗りを強|パレット化|色数を減らす|アニメ塗り", {"posterize": 4, "flatten": 1.0}, "段を4に、平坦部を中央値へ"),
    (r"フラット|flat|平ら|段階を減らす", {"posterize": 6, "flatten": 1.0}, "明るさを6段に（アニメ塗り寄り）"),
    (r"フラットを弱|少しフラット", {"posterize": 10, "flatten": 0.8}, "段を10に（弱め）"),
    (r"マット|matte|つや消し|艶消し|光沢なし|テカリを消", {"matte": 0.7}, "ハイライトを沈める"),
    (r"もっとマット|強くマット", {"matte": 1.0}, "ハイライトをさらに沈める"),
    (r"光沢を残|ツヤを残|テカリは残", {"matte": 0.0}, "マットを切る"),
    (r"くっきり|シャープ|線を強く|線をはっきり", {"line_sharp": 1.5, "edge_sep": 1.0}, "線のAAを締め、線際のコントラストを上げる"),
    (r"線を柔らか|線を弱く", {"line_sharp": 0.0, "edge_sep": 0.0}, "線の強調を切る"),
    (r"淡く|柔らかく|コントラストを下げ", {"contrast": 0.95}, "コントラストを少し下げる"),
    (r"コントラストを上げ|眠い|ぼんやり", {"contrast": 1.06}, "コントラストを少し上げる"),
    (r"彩度を上げ|色を鮮やか", {"sat": 1.10}, "彩度 +10%"),
    (r"彩度を下げ|色を抑え|落ち着いた色", {"sat": 0.90}, "彩度 −10%"),
    (r"ノイズ|ざらつき|鱗|粒", {"__note__": "ノイズは composite では消えない。先に gpt-anime-denoise を通す"}, "前処理: denoise"),
]

DEFAULTS = {"flatten": 0.65, "palette": 0, "posterize": 0, "matte": 0.0, "sat": 1.0, "contrast": 1.0,
            "edge_sep": 1.0, "line_sharp": 1.5, "denoise": "none"}


def parse(text: str) -> tuple[dict, list[str]]:
    params = dict(DEFAULTS)
    notes, taken = [], set()
    for pat, kv, why in RULES:          # 上の規則（より具体的な言い方）が優先。同じキーは上書きしない
        if re.search(pat, text):
            for k, v in kv.items():
                if k == "__note__":
                    notes.append(v)
                elif k not in taken:
                    params[k] = v; taken.add(k)
            notes.append(f"{pat.split('|')[0]} → {why}")
    return params, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--show", action="store_true", help="composite.py のコマンド例を出す")
    a = ap.parse_args()
    p, notes = parse(a.text)
    print(json.dumps({"params": p, "notes": notes}, ensure_ascii=False, indent=1))
    if a.show:
        flags = " ".join(f"--{k.replace('_','-')} {v}" for k, v in p.items() if k != "denoise")
        print(f"\npython composite.py <色.png> <strokes_final.json> -o <新規dir> --denoise {p['denoise']} {flags}")


if __name__ == "__main__":
    main()
