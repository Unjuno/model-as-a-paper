# Google Colab ProでMAP-44Mを学習する

1. [学習NotebookをColabで開く](https://colab.research.google.com/github/Unjuno/model-as-a-paper/blob/feat/trainable-map44m/notebooks/train_colab.ipynb)。研究用のGoogleアカウントで「ランタイム → ランタイムのタイプを変更 → GPU」を選び、セルを上から実行する。最初に実機のGPU、VRAM、CUDA、PyTorch、ネイティブBF16を表示する。CUDAを利用できる場合だけ学習が進む。
2. NotebookがGitの固定コミットを取得し、ColabのCUDA版PyTorchを使って依存を導入する。Driveマウントを承認する。作業領域は `/content`、保存先は `MyDrive/MAP44M/paper-text-cee89483`。研究中の重み・生成例・本文は個人のマイドライブに置く。
3. 全50シャードの `paper_text` から固定した小規模分割を準備する。初回は全件索引の取得に時間がかかる。利用根拠、版の欠損、論文単位の分割、同一本文と類似本文、Tokenizerを監査する。固定済みの旧Tokenizerは旧trainのみで構築した。親モデルの復元元は `MyDrive/MAP44M/run-001`。別の研究者がゼロから始める場合は初期化セルの `INITIALIZATION = 'from-scratch'` を選ぶ。
4. 10回GPUで更新してDriveに保存し、新規のローカルディレクトリに復元して通算20回まで更新する。有限損失、再開前後の処理量、ピークGPUメモリ、更新時とDrive込みの速度を表示する。
5. 全件準備セルで全50シャードの本文と配布元SHA-256を照合する。非商用研究に利用可能な論文を選び、内容検査と類似判定の結果を保存する。原資料とPDFは取得しない。Driveに準備済みのコーパスがあれば使う。追加の個別許諾や適用例外を確認した場合は、根拠ファイルのパスを `EVIDENCE` に指定する。データとrunの保存先は根拠ファイルのハッシュごとに分かれる。
6. 本学習の既定目標は採用trainの次トークン予測対象を1巡すること。各Colabセッションは既定6時間を上限に保存して終了する。最大トークン数を指定した場合は先に達した上限で終了する。再接続後は同じ設定で上から実行する。新しいrunの処理量は親モデルの1,000万トークンと別に記録する。
7. 固定した要旨・導入・方法・考察の続き生成と反復率を最後のセルで確認する。生成本文はDriveの `continuations-*.json` に保存される。validationでモデルを比較し、選択後に全testを使う。

## 設定

| 設定 | 学習への影響 |
| --- | --- |
| データ、Tokenizer、sequence length、学習率、学習率スケジュール、精度、有効バッチトークン数 | 学習条件。変更時は新しいrunとし、親の識別情報を残す |
| 最大トークン数 | そのrunの累積学習量に対する上限。継続時に引き上げられる |
| microbatchとgradient accumulation | 有効バッチと文脈長を一定にしてVRAMと速度を調整する。演算順による数値差はあり得る |
| checkpoint・評価間隔、Drive転送間隔、1回の最大実行時間 | 保存・観測と運転の条件。評価間隔は比較プロトコルとしてrunに固定している |

Driveには重み、Adam、学習率を決める設定と処理量、Python・Torch・CUDAのRNG、samplerとバッチ途中の読取位置、FP16 scalerを保存する。確定済み世代をSHA-256で検証し、全データが揃った時点で `committed.json` を更新する。実行中はrun単位のwriter lockを保持する。強制切断で残ったlockは、同名runが他のColabセッションで停止していることを確認した後で解除する。

全件の索引、検証済みトークン区画、最終ブロックと保存世代にDrive容量が必要になる。元の50シャードは圧縮70.27 GB。初回の本体準備は1シャードずつ処理できる。準備中に切断された場合は、確定済み区画のハッシュを検証して続ける。全件の学習には複数のColabセッションが必要になる。[データ利用の判断・規模・評価結果](PAPER_TRAINING_PLAN.md)
