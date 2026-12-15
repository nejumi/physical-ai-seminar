# ロボットの模倣学習と強化学習

マクニカ・CoreWeave共催 Physical AIセミナーの教材です。当日は、W&Bに記録した動画とグラフを使います。公開実験はアカウント登録なしで閲覧できます。

## 実習

### 1　SO-101でペンをカップに入れる

**[W&Bでペン投入の実験を開く](https://wandb.ai/wandb-japan/so101-pen-grpo?nw=nbz3r6u832d)**

1. 最上段の動画で、指を開いたあとのペンの動きを比べます。左が強化学習の前、右が12回更新した後です。
2. 「配置別の結果」で「学習前」と「3回目」を比べます。成功数はどちらも32通りのうち4件です。両方で成功した配置は何番でしょうか。
3. 「初回の学習記録」で、更新が1の4行を見ます。どれも投入には失敗しました。報酬の差はどの動作から生まれたでしょうか。
4. 同じ表で「更新」が11の4行を見ます。投入できたのは2回目だけです。平均点を上回った試行はほかにもあるでしょうか。

<details>
<summary>実験結果と比較条件</summary>

| 操作方法 | 強化学習前 | 12回更新後 |
| --- | ---: | ---: |
| 実演をGR00Tで補正（初回） | 4/32 | 7/32 |
| 同じ条件で再学習（2回目） | 4/32 | 7/32 |
| 同じ条件で再学習（3回目） | 4/32 | 4/32 |
| GR00T単独 | 0/32 | 0/32 |
| 実演をそのまま再生 | 8/32 | 学習なし |

学習前と3回目の両方で成功したのは14番だけです。最初の4試行では、1回目と3回目にペンを約14cm持ち上げ、報酬が平均を上回りました。

11回目の更新では、2回目が1.81点、3回目が0.82点で、どちらも平均の0.76点を上回りました。3回目は投入に失敗しましたが、ペンを14.0cm持ち上げました。

GR00T N1.7の模倣学習には、MuJoCo上で収集した24本の成功例を使いました。補正ありの条件では、どの配置でも同じ1本の実演を再生し、モデルが生成した動作を小さな補正量に変換して加えます。学習と評価の配置を分け、評価では毎回同じ32通りを使います。初回は3件増えましたが、実演の再生だけで成功した8件を上回っていません。ここでの数値はシミュレーションでの結果です。

</details>

[比較動画](so101/recorded/comparison.mp4) · [配置別の記録](so101/recorded/) · [シミュレーションの寸法と仮定](so101/kit/assets/ASSET-SOURCES.md)

**模倣学習からやり直した場合**　上の3回は同じ模倣学習済みモデルから始めています。別途、公開コードで実演24本から模倣学習を900ステップ実行し、GRPOで12回更新した[動作検証の記録](so101/verification/retrained.json)では、成功数は4件から3件になりました。模倣学習をやり直すと、強化学習の開始時点で成功する配置も変わります。

### 2　π0.5で複数の操作を続けて行う

**[W&BでLIBERO-Longの実験を開く](https://wandb.ai/wandb-japan/art-embodied-pi05-positive-control-reference/runs/t0a9mnd3)**

Chartsで縦軸を `validation/success_rate`、横軸を `experiment/update` に設定します。学習開始時、250回目、300回目の成功率を比較し、`media/simulation/eval` の動画で物をつかむ瞬間と放す瞬間を確認します。

## 参考　ご自身で試す場合

| 教材 | Google Colab | 内容 |
| --- | --- | --- |
| [SO-101・GR00T N1.7](so101.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nejumi/physical-ai-seminar/blob/main/so101.ipynb) | 実演24本からの模倣学習とGRPO |
| [π0.5・LIBERO-Long](pi05.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nejumi/physical-ai-seminar/blob/main/pi05.ipynb) | 学習曲線の確認、4軌跡で最大1回の更新 |

どちらも初期設定では、CPUで記録を読みます。GPUで学習する場合のみ、各Notebookの準備事項を確認し、`RUN_GPU = True` に変更してください。Colabでの学習可否は、割り当てられたGPU、メモリ、空き容量などに依存します。手元のJupyterでも、リポジトリ直下からPython 3、pandas、matplotlib、IPythonで記録を確認できます。

ペン投入では、[実演の生成](so101/find_demonstrations.py)、[データ変換](so101/sft/make_dataset.py)、[模倣学習](so101/imitation.py)、[GRPO](so101/run.py)、[評価](so101/workshop.py) のコードを公開しています。同梱の[実演データ](so101/demonstrations/)から始められます。`SHORT_RUN = True` は模倣学習2ステップ、GRPO 1更新、評価4配置の動作確認用です。通常設定ではそれぞれ900ステップ、12更新、32配置です。乱数や実行環境により、成功した配置や成功数は変わります。

π0.5の[短縮レシピ](libero/recipe.py)では4軌跡のみを収集します。公開実験の[元レシピ](https://github.com/wandb/ART-Embodied/blob/7f857bf4c9f7145125b3ae0e25402d0a636512f3/examples/embodied/pi05_libero_long_flow_sde_grpo_rlinf_reference_1024.yaml)は1更新あたり1,024軌跡です。

## モデルと利用条件

各モデルの重み、模倣学習後のチェックポイント、学習済みLoRAは同梱していません。学習時は各自の権限で公式の配布元から取得します。学習した重みとLoRAは実行環境に保存されます。

- [GR00T N1.7](https://huggingface.co/nvidia/GR00T-N1.7-3B) · [Cosmos Reason 2](https://huggingface.co/nvidia/Cosmos-Reason2-2B) · [NVIDIAの利用条件](so101/NVIDIA-LICENSE.txt) · [Notice](so101/Notice.txt)
- [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) · [ART-Embodied](https://github.com/wandb/ART-Embodied) · [PaliGemma](https://huggingface.co/google/paligemma-3b-pt-224)
- [SO-101のモデルとライセンス](so101/kit/assets/SO101-LICENSE)

Built on NVIDIA Cosmos
