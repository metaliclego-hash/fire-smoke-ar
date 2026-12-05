# fire-smoke-ar

火災の「高さ」を原寸で体感する AR。上部のボタンで切り替えます。

1. **炎の高さ 1.5m** … 消火器で初期消火できる炎の高さの目安。炎は揺らめきますが、高さは常に 1.50m のままです（横に 1.5m の赤白ポール付き）。
2. **煙 床から20cm** … 床から 20cm より上（〜2.4m）に煙が充満した状態。20cm の境目に黄色の線。四つんばい・ほふく前進で低い姿勢を保つ高さを確認できます。

高さが大切なので、AR では拡大・縮小できません（`ar-scale="fixed"`：iPhone は AR Quick Look の `allowsContentScaling=0`、Android は Scene Viewer の `resizable=false`）。

- `index.html` … ARページ。iPhone/iPad は AR Quick Look（USDZ）、Android は Scene Viewer / WebXR（GLB）
- `out/fire.*` / `out/smoke.*` … 3Dモデル
- `tools/build_models.py` … モデルの生成（炎・煙の絵もこの中で描いています）

```
py tools/build_models.py
```

寸法は `tools/build_models.py` の先頭（`FLAME_H`, `SMOKE_Y0`, `SMOKE_Y1`, `SMOKE_SIZE`）。モデルを作り直したら `index.html` の `V` を上げてください（スマホのキャッシュ対策）。
必要なもの: Python 3, numpy, pillow, usd-core
