# THIRD_PARTY — 上流のクレジットとライセンス

このリポジトリは上流の実装・設計の上に、色の寄せ（palette lock）と合成（composite）の層だけを足している。
**上流のコード・重みは同梱していない**（利用者が各自 clone / 取得する）。

## vlm-judged-pen-trace

- 提供: nekomimianko（https://github.com/nekomimianko/vlm-judged-pen-trace）
- 使用: 決定的トレーサ v3（`v3/trace_v3.py` ほか）、統合の適用（`apply_ops.py`）、ベクター書き出し
- 参照した設計: 「座標と閾値は決定的トレーサが持ち、判定は選択式の ops に閉じる」という役割分担
- ライセンス: MIT
- 取得: `git clone` して `PEN_TRACE_UPSTREAM` で指定。**改変しない**（このリポジトリは外側だけを持つ）

```
MIT License
Copyright (c) nekomimianko
（全文は上流リポジトリの LICENSE を参照）
```

## vendor/clipvec（上流に同梱）

- 用途: `.clip`（CLIP STUDIO PAINT）書き出し
- ライセンス: MIT（全文は上流 `vendor/clipvec/LICENSE`）

## gpt-anime-denoise

- 提供: CXP-2024（https://github.com/CXP-2024/gpt-anime-denoise）／ Bilibili: hihihihi202
- 使用: 手順①のノイズ除去（既定 `esrgan60_l0` = Real-ESRGAN(anime) 60% + L0 0.001）
- ライセンス: MIT（Copyright (c) 2026 CXP-2024）
- 同梱していない。作者の指示どおり、成果物で credit を明記する。

## Real-ESRGAN

- 提供: Xintao Wang（https://github.com/xinntao/Real-ESRGAN）
- 使用: 上記①が使う超解像モデル `RealESRGAN_x4plus_anime_6B`
- ライセンス: BSD-3-Clause
- 重みは同梱しない（ツールが初回に取得する）。

## 依存ライブラリ

NumPy（BSD-3）、SciPy（BSD-3）、scikit-image（BSD-3）、OpenCV（Apache-2.0）、Pillow（HPND）。
いずれも pip で入る形で利用し、コードを同梱しない。
