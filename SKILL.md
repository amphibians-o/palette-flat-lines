---
name: palette-flat-lines
description: Use when 色をパレットに寄せて平坦化し輪郭を強める。
version: 0.1.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [lineart, palette, flatten, gpt-noise, anime, vector]
    triggers: [パレットに寄せる, フラットなアニメ塗り, 色数を減らす, 輪郭を強くする, 参照絵の整理]
---

# パレットに寄せて平坦化し、輪郭を強くする

アニメ調の設定資料・参照絵を、**基準パレットへ色を寄せ**（鮮やか色を潰さない）、
**塗りをフラットにし**、**線をベクターで引き直して重ねる**。GPT 系の粒状ノイズは先に落とす。

## When to Use

- 「もっとフラットでマットなアニメ塗りにしたい」「色数を減らしたいが鮮やかさは残したい」。
- 生成した参照絵のノイズ・鱗状テクスチャを、絵を描き直さずに整えたい。
- カラーガイド（指定色）に沿って色を固定したい。

## 手順（1枚＝1ジョブ）

1. **ノイズ除去**（任意・外部）: `gpt-anime-denoise`（MIT）の既定 `esrgan60_l0`。8MP CPU で約10分。
2. **線**: `run_job.py <画像> --outdir job --profiles clean`（upstream のトレーサ）。
3. **統合**: `pick_merges.py job/clean --max-gap 8 --max-dev 6 --write` → `ops_auto.json` を `ops.json` にして `run_job.py ... --finish`。
4. **色**: `palette_lock.py <色画像> -o pal --n 12 --vivid 6`（`--from`/`--hex` で固定も可）。
5. **合成**: `composite.py pal/*_pal.png job/clean/strokes_final.json -o finish --denoise none --flatten 0 --edge-sep 1.0 --line-sharp 1.5 --zoom auto`。
6. **検収**: `metrics_pen.py`（W10-90・最大勾配・線際コントラスト・途切れ密度）と `palette.json` の彩度、200%最近傍の並置。

## ノブ

| ノブ | 既定 | 意味 |
|---|---|---|
| `palette_lock --n / --vivid` | 12 / 6 | 面積 N 色＋彩度上位 M 色。`--vivid` を 0 にすると適応パレット相当（鮮やか色が消える） |
| `--from / --hex` | — | 基準パレットを画像か hex で固定 |
| `composite --flatten` | 0.65 | 平坦部を領域中央値へ寄せる（`--flatten 0` で切る） |
| `--posterize N` | 0 | 領域ごとに明るさを N 段へ（白背景の絵では効きが小さい） |
| `--matte` | 0 | 上位20%だけ頭打ち（全体は暗くしない） |
| `--edge-sep` / `--line-sharp` | 1.0 / 1.5 | 線の外側の局所コントラストと AA の締め |

言葉で指定するときは `style_nl.py "もっとフラットでマット"` でパラメータに翻訳できる。

## 落とし穴

- **適応パレットだけで色数を落とすと鮮やか色が消える**（実測: 最大彩度 0.28 → 0.033）。パレット・ロックを使う。
- `run_job.py --finish` は `ops.json` を適用する。統合の結果（`ops_auto.json`）を使うときは中身を `ops.json` に置く。
  統合の後に `--finish` を回すと統合が消えるので、仕上げの作り直しは `composite.py --force` で行う。
- `composite.py` の `--replace-line` は逆効果（線際コントラスト −0.13）。使わない。
- `--zoom auto` は左右の外側（文字・カラーガイド）を避けて選ぶ。狙った所を見たいときは `x,y,w,h` を明示。
- 線のエッジ幅（W10-90）は改善しない。この道具が上げるのは濃さ・局所コントラスト・途切れの少なさ。
- スクリプトは `PEN_TRACE_UPSTREAM` を見る（既定 `./upstream`）。上流は clone して無改変で使う。
