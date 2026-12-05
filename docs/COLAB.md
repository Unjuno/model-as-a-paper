# Google Colab ProでMAP-44Mを学習する

1. [学習NotebookをColabで開く](https://colab.research.google.com/github/Unjuno/model-as-a-paper/blob/feat/trainable-map44m/notebooks/train_colab.ipynb)。研究用のGoogleアカウントで「ランタイム → ランタイムのタイプを変更 → GPU」を選び、セルを上から実行する。最初に実機のGPU、VRAM、CUDA、PyTorch、ネイティブBF16を表示する。CUDAを利用できる場合だけ学習が進む。
2. NotebookがGitの固定コミットを取得し、ColabのCUDA版PyTorchを使って依存を導入する。Driveマウントを承認する。作業領域は `/content`、保存先は `MyDrive/MAP44M/paper-text-cee89483`。研究中の重み・生成例・本文は個人のマイドライブに置く。
3. 全50シャードの `paper_text` から固定した小規模分割を準備する。初回は全件索引の取得に時間がかかる。利用根拠、版の欠損、論文単位の分割、同一本文と類似本文、Tokenizerを監査する。固定済みの旧Tokenizerは旧trainのみで構築した。親モデルの復元元は `MyDrive/MAP44M/run-001`。別の研究者がゼロから始める場合は初期化セルの `INITIALIZATION = 'from-scratch'` を選ぶ。
4. 10回GPUで更新してDriveに保存し、新規のローカルディレクトリに復元して通算20回まで更新する。有限損失、再開前後の処理量、ピークGPUメモリ、更新時とDrive込みの速度を表示する。
5. 全件準備セルで全50シャードの本文と配布元SHA-256を照合する。非商用研究に利用可能な論文を選び、内容検査と類似判定の結果を保存する。原資料とPDFは取得しない。Driveに準備済みのコーパスがあれば使う。追加の個別許諾や適用例外を確認した場合は、根拠ファイルのパスを `EVIDENCE` に指定する。データとrunの保存先は根拠ファイルのハッシュごとに分かれる。
6. 本学習の既定目標は採用trainの次トークン予測対象を1巡すること。各Colabセッションは既定6時間を上限に保存して終了する。最大トークン数を指定した場合は先に達した上限で終了する。再接続後は同じ設定で上から実行する。新しいrunの処理量は親モデルの1,000万トークンと別に記録する。
7. 新規1,000万・5,000万・1億・5億トークンと、以後5億トークンごと、各セッション終了時に、要旨・導入・方法・考察の固定プロンプトで続き生成と反復率を記録する。生成本文はDriveの `continuations-*.json` に保存される。初期重みは `initial.json` で保管する。最終セルで `SCORE_ALL_VALIDATION` を有効にすると、選んだチェックポイントと初期重みを全validationの同一条件で比較する。モデル選択後に `FINAL_MODEL_SELECTED` を有効にして全testを採点する。完了した論文ごとの結果はDriveに保存され、再接続時に検証して続けられる。

## 認証済みWSLからCLIで実行する

対象ブランチを開いたWSLのリポジトリで実行する。`sessions` で同じrunのセッションを確認し、すでに実行中ならその名前で状態を確認する。新規セッションの例はTesla T4を指定している。Driveの同意が必要な場合は `drivemount` が表示するリンクを研究用アカウントで開く。長時間のセルを含むため、CLIの無出力タイムアウトを解除し、学習時間はNotebookの `MAX_RUNTIME_SECONDS` で管理する。[Google公式Colab CLI](https://github.com/googlecolab/google-colab-cli#workspace-notebook-execution-with-drive-integration)

```bash
colab --auth=adc sessions
colab --auth=adc usage
colab --auth=adc new -s map44m-paper --gpu T4
colab --auth=adc drivemount -s map44m-paper
cp notebooks/train_colab.ipynb /tmp/map44m_train.ipynb
colab --auth=adc exec -s map44m-paper --timeout 0 -f /tmp/map44m_train.ipynb
```

Drive保存後にセッションを閉じる。再開時は同じ `STORE` と `RUN_NAME` を使う。

```bash
colab --auth=adc stop -s map44m-paper
colab --auth=adc usage
```

## 設定

全件評価のセルでは、validationの実際の節見出しと書き出しからも続き生成を行う。同じ箇所の著者本文と4-gram反復率を比較し、書き出しと生成本文はDriveの `paired-validation-*.json` に保存する。

| 設定 | 学習への影響 |
| --- | --- |
| データ、Tokenizer、sequence length、学習率、学習率スケジュール、精度、有効バッチトークン数 | 学習条件。変更時は新しいrunとし、親の識別情報を残す |
| 最大トークン数 | そのrunの累積学習量に対する上限。継続時に引き上げられる |
| microbatchとgradient accumulation | 有効バッチと文脈長を一定にしてVRAMと速度を調整する。演算順による数値差はあり得る |
| `torch.compile` | 実行性能だけの設定。L4/BF16・T4/FP16・PyTorch 2.14.1+cu130で実論文pilotを比較済み。Notebookはこの組合せだけ自動有効化し、他のGPU・版ではeagerを使う。metricsとcheckpoint runtimeへ記録され、同じ学習条件でresume時に切替可能 |
| checkpoint・評価間隔、Drive転送間隔、1回の最大実行時間 | 保存・観測と運転の条件。評価間隔は比較プロトコルとしてrunに固定している |

Notebookの初期学習条件は`configs/map44.json`と合わせ、sequence length 1,024から4億train tokens後に2,048へ切り替え、有効batchを32,768予測tokens/update、learning rateを0.0006とする。全trainを一巡する設定で、更新前1% warmup・末尾10% cooldownをrun内の総token数から計算する。これらは学習内容を決める条件なので、途中で変える場合は既存runを再開せず、新しいrunにする。

microbatch 8はL4/T4の両方で、同じsequence lengthと32,768 tokens/updateを保って測定した。L4はmicrobatch 16へ増やしても速度はほぼ変わらずVRAMだけ増え、T4では2,048/microbatch 16がOOMになった。Notebookはmicrobatch 8を基準とし、gradient accumulationで有効batchを維持する。

Driveには重み、Adam、学習率を決める設定と処理量、Python・Torch・CUDAのRNG、samplerとバッチ途中の読取位置、FP16 scalerを保存する。新規の保存では学習設定、Tokenizer、学習ログ、作成済みの実行報告にも個別のSHA-256を記録する。転送後に照合して `committed.json` を更新し、復元時にも検証する。実行中はrun単位のwriter lockを保持する。強制切断で残ったlockは、同名runが他のColabセッションで停止していることを確認した後で解除する。

全件の索引、検証済みトークン区画、最終ブロックと保存世代にDrive容量が必要になる。元の50シャードは圧縮70.27 GB。初回の本体準備は1シャードずつ処理できる。準備中に切断された場合は、確定済み区画のハッシュを検証して続ける。全件の学習には複数のColabセッションが必要になる。[データ利用の判断・規模・評価結果](PAPER_TRAINING_PLAN.md)
