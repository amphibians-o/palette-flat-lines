# palette-flat-lines

サイト: https://amphibians-o.github.io/palette-flat-lines/ ／ 実測と比較画像つき。

アニメ調の設定資料・参照絵を、**カラーパレットに沿って色を寄せ、塗りをフラットにし、輪郭を引き直して強くする**ための小さなパイプライン。
GPT 系の画像生成で乗る粒状ノイズを先に落とし、色数は「適応パレット」ではなく**基準パレットに固定**する（鮮やかな色を潰さない）。

Numbers first（3840×2160 の設定資料 1 枚、CPU、手持ちの実測）:

| 段 | 実測 |
|---|---|
| ノイズ除去（外部ツール） | 平坦部の高周波std **0.28 → 0.00**、平坦部の色差 **ΔE 0.01** |
| 色の寄せ（palette-lock 18色） | 彩度の p99 **0.033 → 0.057**、最大彩度 **0.033 → 0.22**（元 0.28）、vivid画素 0.61%（元 0.75%） |
| 線の引き直し（クリーン） | 線 **2,390 本**、途切れ 793 → **695**、線の最大勾配 **+41%**、線の再現 98.2% / 適合 99.7% |
| 合成（色に線を重ねる） | 画素変化 2.5〜4.2%、平坦部 ΔE 0.00〜0.01、エッジ幅（10-90%）は悪化しない |

> 適応パレット（8〜12色）だけを使うと、紫や金のような小面積の鮮やか色が近い色に吸収されて **最大彩度が 0.03 まで落ちる**。
> 本リポジトリの `palette_lock.py` は「面積で N 色＋彩度上位から M 色」を確保してから寄せるので、色数が少なくても鮮やかさが残る。

## 何をするか（順序が大事）

```
① ノイズ除去（任意・外部）      gpt 系の魚鱗状のテクスチャを落とす
② 線の引き直し（ベクター）      vlm-judged-pen-trace の決定的トレーサで中心線を作る
③ 統合（任意・決定的）          近接して一直線に続く端を 1 本にする
④ 色の寄せ（パレット固定）      基準パレットへ Lab 最近傍で寄せる
⑤ 合成                          ④の色に②の線を被覆率で重ねる（アンチエイリアス付き）
```

②③は上流 `vlm-judged-pen-trace`（MIT）をそのまま使う。①は `gpt-anime-denoise`（MIT）を推奨（同梱しない）。
④⑤がこのリポジトリの本体。

## 使い方

```bash
# 0) 依存（Python 3.11+）
python -m venv .venv && . .venv/Scripts/activate     # Windows
pip install -r requirements.txt

# 0') 上流トレーサを取得（②③で使う。無改変で使う）
git clone https://github.com/nekomimianko/vlm-judged-pen-trace upstream
git -C upstream checkout c878b2e
export PEN_TRACE_UPSTREAM=$PWD/upstream     # 既定は ./upstream

# ① ノイズ除去（任意。別 venv 推奨）
#    https://github.com/CXP-2024/gpt-anime-denoise
python denoise.py input.png --out cleaned            # 既定 = esrgan60_l0

# ② 線を引く（クリーン）
python scripts/run_job.py cleaned/input_esrgan60_l0.png --outdir job --profiles clean

# ③ 統合（決定的選別。gap<=8px / dev<=6deg）
python scripts/pick_merges.py job/clean --max-gap 8 --max-dev 6 --write
cp job/clean/ops_auto.json job/clean/ops.json
python scripts/run_job.py cleaned/input_esrgan60_l0.png --outdir job --finish --judge-profile clean

# ④ パレット固定（N=12 + 彩度上位6）／カラーガイドに合わせるなら --from か --hex
python scripts/palette_lock.py cleaned/input_esrgan60_l0.png -o pal --n 12 --vivid 6
#     python scripts/palette_lock.py ... --from color_guide.png
#     python scripts/palette_lock.py ... --hex "#ffffff,#141414,#c8a24a,#7b4bd6"

# ⑤ 色に線を重ねる（線は②の結果を使い回す）
python scripts/composite.py pal/input_esrgan60_l0_pal.png job/clean/strokes_final.json \
    -o finish --denoise none --flatten 0 --edge-sep 1.0 --line-sharp 1.5 --zoom auto
```

出力:

| ファイル | 中身 |
|---|---|
| `pal/*_pal.png` / `palette.json` / `palette_sheet.png` | パレットに寄せた色画像・パレット定義（hex / Lab / 彩度 / 占有率）・見本 |
| `finish/*_overlay.png` | 仕上げ（色＋線） |
| `finish/*_sheet.png` | 元 / 仕上げ / 差分×8 / 拡大 の並置 |
| `job/clean/strokes_final.json` / `.clip` | ベクター正本（.clip は CLIP STUDIO PAINT 用） |

## 色の決め方（3通り）

| 方法 | 使いどころ |
|---|---|
| `--n 12 --vivid 6`（元絵から自動） | 元の色味を残したまま色数を落とす |
| `--from guide.png`（基準画像から） | カラーガイド・別カットの色に合わせる |
| `--hex "#..."`（明示） | 設定資料の COLOR GUIDE の値をそのまま固定する（勝手に色が動かない） |

## 測り方

- `scripts/metrics_pen.py A.png B.png strokes_final.json` … 線断面のエッジ幅 `W10_90`、最大勾配、線際コントラスト、途切れ密度
- `palette_lock.py` の `palette.json` … 前後の彩度（p99 / 最大 / vivid 画素率）と各色の占有率
- `composite.py` の `composite.json` … 平坦部の高周波std と ΔE（平坦部だけで測る。全画素平均は線の再構成で増えるので使わない）

## 限界（正直な線）

- 線のエッジ幅（W10-90）は**良くならない**。基本は元の 0.75px と同じで、合成の当て方によっては 1.0px に広がる。
  このリポジトリが上げるのは「線の濃さ・局所コントラスト・途切れの少なさ」であって、解像感そのものではない。
- 色数削減は**見た目の再設計**。`--n 8` まで落とすと紫・金の階調は犠牲になる（だから palette-lock を使う）。
- 3840×2160 の複雑な絵はトレースに 2〜10 分かかる（CPU）。8MP のノイズ除去は CPU で約 10 分。
- RGB 8bit 前提。CMYK・16bit・透過は各自で変換してから渡す。

## クレジット（このリポジトリが立っている上流）

このリポジトリは**単体では成立しない**。以下の上流の設計と実装の上に、色と合成の層だけを足している。

| 上流 | 何を使っているか | ライセンス |
|---|---|---|
| [vlm-judged-pen-trace](https://github.com/nekomimianko/vlm-judged-pen-trace)（nekomimianko さん） | 決定的トレーサ v3（レイヤ分離・線/ベタ/トーンの分離・ストローク生成・統合の適用・ベクター書き出し）。**判断は選択式の ops に閉じる**という設計に従っている | MIT |
| [vendor/clipvec](https://github.com/nekomimianko/vlm-judged-pen-trace)（同上に同梱） | .clip 書き出し | MIT |
| [gpt-anime-denoise](https://github.com/CXP-2024/gpt-anime-denoise)（CXP-2024 さん / Bilibili [hihihihi202](https://space.bilibili.com/3546568969947566) さん） | GPT 画像の魚鱗状ノイズ除去（①の推奨手順）。**同梱していない**。既定 `esrgan60_l0` をそのまま使う | MIT |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（Xintao Wang さん） | 上記①が使う超解像モデル（`RealESRGAN_x4plus_anime_6B`）。本リポジトリは重みを同梱しない | BSD-3-Clause |
| NumPy / SciPy / scikit-image / OpenCV / Pillow | 画像処理の基盤 | 各 BSD 系 |

計測・実装・リポジトリ作成は **Hermes Agent（DeepSeek-V4.1-Flash-1017）** が担当した。

## ライセンス

MIT（`LICENSE`）。上流の著作権表示は `THIRD_PARTY.md` にまとめてある。上流のコードは同梱せず、利用者が自分で clone する形にしている。
