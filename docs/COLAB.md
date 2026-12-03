# Google Colab Pro 実行手順

1. GitHub上の`notebooks/train_colab.ipynb`をColabで開きます。GoogleアカウントへのサインインとDriveアクセス許可が求められたら、Colabの画面で完了してください。
2. `ランタイム → ランタイムのタイプを変更 → GPU`を選び、Notebookを上から実行します。最初のセルはGPU、VRAM、CUDA、PyTorchとBF16対応を確認し、GPUがなければ止まります。
3. Notebookは固定commitを取得し、依存を導入してDriveをmountします。`/content`を一時作業領域、`MyDrive/MAP44M/`を永続保存先にします。
4. `secemp9/arxiv-complete`のsample subsetから最大256論文を取得します。`paper_text`相当の本文とLaTeX構造だけを読み、`license`がCC BY 4.0/CC0の記録だけを選別します。論文単位でtrain/validation/testを分け、Tokenizerはtrain splitだけから作ります。データカードはライセンスが論文ごとに異なり、データセット全体のCC0指定は論文に適用されないと明記しています。Notebookのフィルタを確認しても、利用権判断は別途必要です。
5. モデルparameter count、各splitの非空性、Tokenizer/corpus hashesを監査します。評価集合が空なら学習前に失敗します。
6. 10-stepのGPU benchで実測損失、tokens/sec、VRAM peakを表示し、さらに10-stepの更新・保存再開smokeを行います。GPUメモリ不足の場合は、microbatchを下げ、同じ有効batch token数を保つようgradient accumulationを増やします。
7. 本学習はtoken上限と実行時間上限を持ちます。各checkpoint確定時にDriveへsnapshotを作成し、SHA-256確認後に一時フォルダを確定し、`committed.json`を原子的に差し替えます。前snapshotは新しいpointerが確定するまで残ります。checkpointにはmodel、optimizer、LR schedule設定、Python/Torch/CUDA RNG、sampler cursor/permutation、scaler状態とtoken countersを含みます。
8. ランタイム切断後はNotebookを再接続し、上から実行します。同じsource・Tokenizer・splitを再構成し、commit済みDrive checkpointのhashとdata/config identityを検証してから`resume`します。コピー途中で切断したsnapshotはpointerに載らず採用されません。

## 設定の意味

| 設定 | 意味 |
| --- | --- |
| `seq_len`, `precision`, `learning_rate`, data revision/split | 学習内容・科学的比較に影響。変更時は別runとして記録 |
| `MAX_TRAIN_TOKENS` | 総処理トークン数の予算上限。学習量として記録する。同じcheckpoint・data・学習configで既存runを続ける場合は上限を引き上げられ、optimizer/scheduler状態を維持してresumeする |
| `micro_batch_size`, 有効batchを保つ`gradient accumulation` | VRAMと速度に関わる実行効率。演算順の差によりbitwise一致は保証しない |
| `checkpoint_steps`, `checkpoint_seconds`, `evaluation_interval_steps` | 保存頻度・評価頻度。Drive I/Oや実行時間に関わる |

基本モデル構造は固定で、parameter数は44,577,280です。GPU名・VRAM・速度・実際の損失値はNotebook実行時の表示を記録してください。この開発環境にはColab GPU割当がないため、CUDA forward/backward、実GPU学習、Colab切断からの復旧は未検証です。Colabの割当・利用枠も保証されません。
