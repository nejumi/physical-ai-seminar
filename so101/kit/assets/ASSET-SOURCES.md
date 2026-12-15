# SO-101 ペン投入環境

マクニカ「SO-ARM101 / GR00T 体験ワークショップ」ハンズオン資料のp.33に写った赤いペンと作業台を参照した。p.23の備品表にあるサンワサプライ 100-MR194M（天板 600 × 250 mm、高さ 95 mm）を尺度とし、p.33で見える天板の四隅からカメラを推定した。p.63の青いペンは別の配置である。

ペンの長さは約142 mm、中央の胴は直径約17 mm、太いキャップは最大約25 mm。長軸上の20断面から表示用メッシュを作り、把持の衝突判定には7区画を用いた。トレーは幅約166 mm、カップの外径は約84 mm、高さは約72 mm。いずれも画像からの推定値である。見えない面の形状・模様、カップの厚さ、摩擦、ペンの質量（25.1 g）は仮定。ペンの型番は特定できていない。質量の参考値は[ゼブラのハイマッキー](https://www.zebra.co.jp/pro/detail/mackee/)による。

SO-101の関節定義・外形メッシュは [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/robotstudio_so101) に収録された The Robot Studio のモデルに基づく。ライセンスは同梱の SO101-LICENSE を参照。
