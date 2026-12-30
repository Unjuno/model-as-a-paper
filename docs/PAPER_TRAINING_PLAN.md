# MAP-44M 論文本文の学習計画と比較基準

目標は、論文の書き出しに続けて、主題が一貫した本文・段落・節を生成すること。MAP-44Mの44,577,280パラメータを維持し、学習信号は論文本文の次トークン予測とする。

## 90.37億トークン時点の保存と生成評価

275,778更新で9,036,693,504トークンを処理した。採用した訓練集合1周分（25,125,842,579）の35.97%に相当する。Driveの確定記録と最新記録の重みハッシュが一致し、重みと付属4ファイルのSHA-256をGoogle側の値と照合した。5ファイルとも非共有だった。

| 処理トークン | 検証NLL（固定32窓） | 温度0.8の反復率 | 貪欲生成の反復率 | 温度0.8の最長一致語数（節順） |
|---:|---:|---:|---:|---|
| 8,000,012,288 | 1.4680 | 26.5% | 72.2% | 11 / 5 / 13 / 9 |
| 8,500,019,200 | 1.5007 | 23.5% | 74.3% | 3 / 7 / 5 / 4 |
| 9,000,026,112 | 1.5114 | 6.9% | 85.4% | 3 / 3 / 3 / 3 |
| 9,036,693,504 | 1.4868 | 6.6% | 81.0% | 2 / 2 / 2 / 2 |

固定4件、seed 17、各192トークンで、出力内の重複トークン4-gram割合の中央値を比較した。最長一致は句読点やLaTeX命令をまたがずに重複した英単語列の長さ。最新の温度0.8での反復率は節順に10.1%、2.1%、3.2%、11.1%だった。

80億時点から温度0.8で反復が減った一方、貪欲生成の反復は増えた。検証NLLは90億時点から改善したが80億時点を上回る。正解本文を条件とするNLLと自己生成履歴を条件とする反復率は別々に追跡する。単一seedの短い生成だけでは、反復の原因や長い論旨の一貫性は確定できない。全validation・testの評価は未完了。

## 2026-12-29　80億トークン時点の反復の内訳

244,141更新（8,000,012,288トークン）でDriveの重みと付属4ファイルのSHA-256を照合した。固定32窓の検証NLLは75億時点の1.4931から1.4680に低下した。固定4件のトークン4-gram反復率の中央値は温度0.8で20.4%から26.5%、貪欲生成で64.8%から72.2%に上昇した。

| 節 | 温度0.8の反復率 | 重複した英語4語列 / 全4語列 | 重ならない最長一致の語数 |
|---|---:|---:|---:|
| 要旨 | 23.8% | 12 / 59 | 11 |
| 導入 | 9.0% | 3 / 64 | 5 |
| 方法 | 31.2% | 13 / 64 | 13 |
| 考察 | 29.1% | 14 / 69 | 9 |

各生成の内部で英字列を小文字化し、句読点、数字、LaTeXコマンドなどをまたぐ一致を除いた。方法と考察にはLaTeXコマンドがなく、語句にも反復が残った。導入では統計物理から機械学習へ話題が移る兆候があった。各節1件のため傾向の一般化はできない。

非公開の評価JSONを引数に `python -m scripts.continuation_word_repeats` を実行すると、元のサンプル順に語数の集計を出力する。元の生成文やプロンプトは出力しない。

## 2026-12-29　L4での再開後の節別評価

同じ学習設定と実行ソース `ffc3e64` で207,575更新から再開した。228,882更新（7,500,005,376トークン、train 1巡の29.8%）で、Drive上の確定世代の重みと付属4ファイルのSHA-256を照合した。

検証窓の識別子、抽出方法、窓数、生成プロンプト、温度、シードが3時点で一致した。各節は温度0.8で1件ずつ。反復率は生成した192トークン中の重複4-gramの割合で、中央値は4節について温度別に集計した。

| 累計トークン | 32窓の検証NLL | 要旨 | 導入 | 方法 | 考察 | 温度0.8の中央値 | 貪欲生成の中央値 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,801,817,600 | 1.4744 | 16.9% | 8.5% | 12.7% | 4.8% | 10.6% | 79.6% |
| 7,000,031,232 | 1.5173 | 2.1% | 25.9% | 21.2% | 9.0% | 15.1% | 73.3% |
| 7,500,005,376 | 1.4931 | 12.7% | 28.0% | 9.0% | 38.6% | 20.4% | 64.8% |

70億から75億で温度0.8の考察の反復率は29.6ポイント上昇し、方法では12.2ポイント低下した。全24出力で空出力と不正なUTF-8はなかった。各節1シードのため、論文全般での品質変化は判断できない。全validation、test、実際の論文の続きとの比較は未完了。

## 2026-12-29　Colab L4での本学習の中間結果

実行ソース `ffc3e64`。4,547,903,488から6,801,817,600トークン（207,575更新、train 1巡の27.1%）まで進み、実行時間の上限で停止した。最初の再開区間はDrive保存込みで61,729トークン/秒、GPUメモリのピークは7,828 MiB。最終世代の重みと付属4ファイルのSHA-256をDrive側と照合した。

| 累計トークン | 固定32窓の検証NLL | 温度0.8の反復率 | 貪欲生成の反復率 |
|---:|---:|---:|---:|
| 5,000,003,584 | 1.5069 | 12.4% | 66.1% |
| 5,500,010,496 | 1.4959 | 17.7% | 75.7% |
| 6,000,017,408 | 1.5063 | 17.5% | 83.1% |
| 6,500,024,320 | 1.4942 | 21.2% | 74.3% |
| 6,801,817,600 | 1.4744 | 10.6% | 79.6% |

反復率は固定4プロンプトでの重複4-gram比率の中央値。各条件で最大192トークン、乱数シード17。最終8件に空出力や不正なUTF-8はなく、同一トークンの連続は最大2回。貪欲生成の反復は強く、温度0.8の変動も大きい。論旨の一貫性、全validationとtestの評価、最終モデルの採否は未確定。

## 2026-12-28　Colab L4での演算測定

本学習は引き続き4,547,903,488トークン地点。G4を指定したところ、空きがなくA100 80GBが割り当てられたため学習前に解放した。GPUは接続後に `torch.cuda.get_device_name()` で特定し、同じセッションのリソース欄で消費率を確認する。

L4（22.03 GiB、CUDA 13.0、PyTorch 2.14.1+cu130、BF16）ではDrive接続が完了しなかったため、一時セルで演算速度だけを測定した。固定版 `ffc3e64` のMAP-44Mを各条件でseed 17から初期化。語彙全体から一様に抽出したGPU上の整数列（2×8×2,049）を再利用し、入力と正解を1位置ずらした。文脈長2,048、microbatch 8、勾配累積2、勾配クリップ1、fused AdamW、学習率0.0006。各更新でGPUを同期し、準備4更新を除いた20更新の655,360予測対象を合計秒数で割った。測定モデルは保存していない。

| 実行方法 | 予測対象トークン/秒 | ピーク割当 MiB |
| --- | ---: | ---: |
| 通常 | 45,872 | 9,809 |
| torch.compile | 73,667 | 7,812 |

この測定ではコンパイルで約1.61倍になった。残り20,577,939,091トークンを同じ速度で処理すると約77.6時間。当時の表示2.73 CU/時で約212 CUに相当する。コンパイル準備・論文読み込み・Drive保存・検証は含まない。下記のA100本学習とは測定範囲が異なるため、GPU間の費用効率の順位は未確定。再開後は同じ文脈長の本学習区間で、保存トークン数の増分をDrive入出力込みの経過時間と消費CUそれぞれで割って比較する。

## 2026-12-27　A100での本学習と中間評価

学習対象25,125,842,579トークンのうち **4,547,903,488（18.10%）** を処理し、時間上限で保存して停止した。残りは20,577,939,091。全validation・全testは1巡後に実施する。以下は途中経過であり、論文生成の品質目標は未達。

非共有Driveの確定データで本学習を開始した。Colabの新しいA100-SXM4-40GBで20更新の試験チェックポイントを復元し、重みとAdamWの更新、損失・勾配、処理量を確認。今回の試験の追加更新は0回。本学習は別の初期重みから開始し、更新前の保存物のSHA-256をGoogle側でも照合した。

実行条件は `ffc3e64`、PyTorch 2.14.1+cu130、BF16、microbatch 16、32,768予測対象/更新、コンパイル有効。予測対象25,125,842,579の1巡を通じて同じスケジュールを使う。

文脈長1,024では勾配を2回累積し、2,048では1回で更新した。学習率の上限は0.0006。実行時間の設定だけをこのセッション向けに20,340秒とした。下表の速度は更新ログに基づく予測対象トークン/秒、VRAMはPyTorchのピーク割当。

| 文脈長 | 更新番号 | 更新速度の中央値 | 処理量÷更新時間の合計 | VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1–12,208 | 257,873 | 236,500 | 7,817 MiB |
| 2,048 | 12,209–138,791 | 253,098 | 245,101 | 14,604 MiB |

13区間のDrive入出力込みの所要時間は計19,832.3秒、平均229,318トークン/秒。区間の外で行った生成評価や起動は含まない。同じ速度なら残りの学習だけで約24.9時間。GPU割当、再接続、評価時間によって変わる。

全138,791更新で損失と勾配ノルムは有限。最初と最後の100更新の平均損失は8.0206と1.2953。1,000更新ごとの検証は138回。全区間で次の開始位置が前の保存位置に一致した。最新の重みと付属ファイル計5点はDrive側のSHA-256と照合し、別の作業ディレクトリへ復元した。重みとAdamWのモーメントの有限性、更新回数、学習率、samplerの消費量、乱数状態の存在、設定・データ・Tokenizerの一致を検査した。

- 初期チェックポイント SHA-256 `3ebc8bae0c595f75f702b2419c6159aa76efa3ffb79d0ef9fa235edb0e032a38`
- 今回の終了時 SHA-256 `9cf4ed67d1afb2e127cd4a43fff01017244d45bf533c70e023c84f382704a61a`
- データ識別子 `b4aab2746f55d303b8abce5399836d63fd08d9a65538ae7cb06d487f77a9707b`

### 固定した短い書き出しでの経過

検証用1,379,481窓から等間隔に32窓を抽出し、文脈長1,024で比較した。反復率は要旨・導入・方法・考察の固定プロンプト各1件、最大192トークンの出力で、重複する4-gramの割合の中央値。UTF-8不正出力は両温度の合計。初期の温度0.8では全件が不正で、反復率だけを品質指標にはできない。

| 予測対象 | 32検証窓のNLL | BPB | greedy反復 | 温度0.8の反復 | UTF-8不正出力 |
|---:|---:|---:|---:|---:|---:|
| 0 | 9.8455 | 6.1137 | 99.5% | 0.0% | 4/8 |
| 10,027,008 | 5.4123 | 3.3608 | 98.9% | 0.0% | 3/8 |
| 50,003,968 | 2.9669 | 1.8424 | 86.2% | 6.9% | 0/8 |
| 100,007,936 | 2.1605 | 1.3416 | 88.4% | 9.3% | 0/8 |
| 500,006,912 | 1.6558 | 1.0282 | 79.4% | 11.1% | 0/8 |
| 1,000,013,824 | 1.5705 | 0.9753 | 70.9% | 10.1% | 0/8 |
| 1,500,020,736 | 1.5537 | 0.9648 | 71.7% | 13.5% | 0/8 |
| 2,000,027,648 | 1.5429 | 0.9581 | 73.3% | 10.1% | 0/8 |
| 2,500,001,792 | 1.5055 | 0.9349 | 73.0% | 7.9% | 0/8 |
| 3,000,008,704 | 1.5119 | 0.9389 | 71.7% | 15.6% | 0/8 |
| 3,500,015,616 | 1.5161 | 0.9415 | 68.3% | 9.5% | 0/8 |
| 4,000,022,528 | 1.5058 | 0.9351 | 65.3% | 12.2% | 0/8 |
| 4,500,029,440 | 1.4895 | 0.9250 | 74.6% | 8.5% | 0/8 |
| 4,547,903,488 | 1.4873 | 0.9236 | 75.4% | 12.7% | 0/8 |

### 検証範囲を広げた確認

32窓のNLLが25億から35億まで上昇したため、事後に25億を比較点に選んだ。Colabの一時評価セルで `evaluate(model, WindowDataset(data, 'validation', 1024), 512, batch_size=8, selection='spread')` を使用した。全3世代とも同じ512窓、517,236予測対象、本文1,207,161バイト。32窓の標本と一部が重なる。

| 予測対象の累計 | NLL | BPB |
| ---: | ---: | ---: |
| 0 | 9.8532 | 6.0906 |
| 2,500,001,792 | 1.5434 | 0.9540 |
| 4,547,903,488 | 1.5281 | 0.9446 |

この標本では終了時のNLLは25億時点より0.0153低い。差の統計的な有意性や全検証集合での改善は未確認。

### 検証論文の書き出しでの比較

`scripts.compare_validation_passages` の `map44m-passage-v1` を使用。検証論文11本の計12箇所で、見出しと冒頭12語に続く192トークンを初期・終了時の両方で生成した。seed 17、各温度で同じ12件。表は4-gram反復率の中央値。著者の続きも同じ長さで計算した。

| 節 | 件数 | 著者 | 終了時 greedy | 終了時 温度0.8 |
| --- | ---: | ---: | ---: | ---: |
| 要旨 | 3 | 2.65% | 52.38% | 17.99% |
| 導入 | 3 | 6.35% | 83.07% | 6.35% |
| 方法 | 3 | 1.59% | 62.43% | 7.41% |
| 考察 | 3 | 2.12% | 74.60% | 16.93% |
| 全体 | 12 | 2.38% | 68.52% | 12.17% |

初期のgreedyは中央値98.94%、温度0.8は0%だが12件すべてに置換文字があった。終了時は空出力も置換文字もなかった。反復率50%以上はgreedyで9/12、温度0.8で1/12。greedyは全節で中央値が50%以上であり、生成品質は不合格。

温度0.8の各出力を三分割して主題語の推移を確認した。画像分類などで関連語が続く例がある一方、考察では冒頭と後半で話題が離れる例、導入では語の断片が反復する例があった。これは語彙による予備点検で、論証の一貫性、数式・引用の妥当性、科学的正確性は未検証。反復の原因を学習量だけに帰することはできない。

重みと生成例は非共有Driveに保持した。再開時は同じDrive・データ・設定で `MAX_TRAIN_TOKENS = None` を維持し、`MAX_RUNTIME_SECONDS` を残りの利用枠に合わせる。最新の確定世代を復元してから学習を続ける。

## 2026-12-26　A100での動作確認と本学習の条件

固定した全50シャードの本文審査後に、明示ライセンスを確認した657,912本を採用した。未確認の法定例外候補2,081,672本は監査台帳に残した。学習・検証・テストは論文単位で分け、保留分を学習に使わない。原論文の版を特定できない行は版不明のままとした。

| 分割 | 論文数 | 開始記号を除く予測対象 |
| --- | ---: | ---: |
| 学習 | 592,448 | 25,125,842,579 |
| 検証 | 32,757 | 1,395,767,423 |
| テスト | 32,707 | 1,385,844,853 |

**動作確認**には上記から固定抽出した298本だけを使った。学習200本、検証48本、テスト50本で、旧216本の試験とは別の実験である。Colabで `36e23a5594b4121ca58c961d0416f54327ba6c3c`、NVIDIA A100-SXM4-40GB、PyTorch 2.14.1+cu130、CUDA 13.0、BF16、seed 17、学習率上限0.0006、1,024位置、microbatch 8、32,768予測対象/更新を使用した。モデルの固有パラメータは44,577,280。

- 初期状態を保存し、10更新で327,680トークン。Driveから別の作業ディレクトリへ復元し、通算20更新で655,360トークン。Google側でも初期・10・20更新のチェックポイントのSHA-256を確認した。
- 学習損失は1、10、20更新で9.85569、7.82689、7.47423。全更新の損失と勾配ノルムは有限。重みの変化とAdamWの更新回数を確認。更新速度の中央値は114,537トークン/秒、ピーク割当は5,329 MiB。Drive入出力を含む各区間は13,238、9,810トークン/秒だった。
- 同じ初期条件から20更新を連続実行した比較で、サンプラー位置と処理量、学習率は一致した。最大絶対差は学習損失で6.96×10⁻⁵、勾配ノルムで0.00284、重みで2.18×10⁻⁵。GPUのビット単位の一致は確認できなかった。
- 全48本の動作確認用validation（1,354窓、1,364,743予測対象）で初期状態から20更新までのNLLは9.86796 → 7.30500、BPBは5.99832 → 4.44035。テストは未使用。
- 要旨・導入・方法・考察の固定した4つの書き出しで、20更新後のgreedy出力は全4件が空白のみで、同一トークンが192回続いた。greedyの4-gram反復率は約99.47%。温度0.8では各15.34%で、同じトークンが最長16回続いた。この時点の生成品質は不合格。損失低下だけで論文生成能力や崩壊原因は判定できない。

**速度の測定**では毎回同じ初期条件から始め、文脈長を固定して2更新の準備後に8更新の中央値を比較した。コンパイル後はさらに各80更新の所要時間も測定した。速度の単位は予測対象トークン/秒。表のVRAMはPyTorchのピーク割当である。

| 文脈長 | 通常実行 8 | 通常実行 16 | コンパイル 16 | コンパイル後80更新の総処理量÷時間 | 同80更新のVRAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 114,451 | 137,648 | 258,928 | 256,287 | 7,811 MiB |
| 2,048 | 132,693 | 141,381 | 254,333 | 252,391 | 14,596 MiB |

A100のコンパイル時の初回更新は各75.5秒、87.2秒だった。短い試験は通常実行とし、上記の実測環境での本学習はmicrobatch 16とコンパイルを既定にした。文脈長は最初の4億トークンまで1,024、それ以降は2,048。更新だけで1巡約27.6時間という値は短期測定からの外挿であり、初回コンパイル・コーパス読込・Drive保存・評価・再接続は含まない。

本学習は独立した初期重みで開始する。初期と各観測時点で同じ32検証窓の損失と、2つの温度での反復・空白・UTF-8の妥当性を比較する。検証用サンプルの改善は全検証・テストの代用にはならない。生成文と重みは非共有のDriveに保存する。

### 本学習用データの確定と再開時の照合

全50シャードを対象とした本文審査後の母集団は2,739,584本で、マニフェストのSHA-256は `e4874dcff84ce1bd6830cf93561ac6970c9f61060c48a21db1a6ec1d4b0fd697`。このうち、採用した657,912本のライセンス表記は次のとおり。個別許諾による追加は今回0本。

| 表記 | 件数 |
| --- | ---: |
| CC BY 4.0 | 483,539 |
| CC BY 3.0 | 5,664 |
| CC BY-SA 4.0 | 25,202 |
| CC BY-NC-SA 4.0 | 52,527 |
| CC BY-NC-SA 3.0 | 4,251 |
| CC BY-NC-ND 4.0 | 68,784 |
| CC0 1.0 | 17,945 |

元の監査結果を採用条件で絞った集合と本学習用の記録を、論文ID、グループ、本文SHA-256、分割、元シャード、リビジョン、ライセンス、長さで双方向に照合した。重複を区別する差集合は両方向とも0件。論文ID、グループ、本文SHA-256はそれぞれ657,912種類。版番号の記載は0件で、全論文の最新版確認まではできていない。

非共有Driveで3,346ブロック、合計55,816,225,534バイトを照合した。ファイルごとに保存先、サイズ、Google側のSHA-256と共有状態を確認し、一覧に重複・欠落・未照合は各0件。論文索引、Tokenizer、監査記録を照合してから最後に `manifest.json` を保存した。本学習用マニフェストのSHA-256は `b4aab2746f55d303b8abce5399836d63fd08d9a65538ae7cb06d487f77a9707b`。動作確認用のマニフェストは `be76c072290944279010b91e503ad78c097382623fa68432b074ca44fec08548`。

固定プロンプトでの観測に加えて、`scripts.compare_validation_passages` で検証論文11本の要旨・導入・方法・考察から各3件、計12件の書き出しを選択できることを確認した。全件で参照用の続きは192トークン。学習集合・テスト集合に同じ論文IDは含まれていない。選択の確認とモデルの出力評価は別に記録する。

## 以前の216本での予備実験

既存のColab実験は `secemp9/arxiv-complete` の `sample` から選んだ216本を使った。trainは196本で1回分の予測対象は7,898,907トークン。10万トークンの保存点を復元し、Tesla T4で1,000万トークンまで実際に更新した。ログは2,442更新で累積数と連続し、全学習損失と勾配ノルムは有限。最初と最後の各100更新の平均学習損失は7.5711と2.6814だった。更新時の速度の中央値は5,474トークン/秒、PyTorchで計測したピークGPUメモリは1,213.3 MiB。Drive転送を含む運転全体の速度は今後の実測対象とする。

両チェックポイントをSHA-256で確認し、同じTokenizer、文脈長512、CPU・FP32で全評価区間を再採点した。NLLは予測トークンあたりの自然対数損失、BPBは本文1バイトあたりのビット数。

| 評価集合 | 論文 | 区間 | 予測トークン | NLL 10万 → 1,000万 | BPB 10万 → 1,000万 |
| --- | ---: | ---: | ---: | ---: | ---: |
| validation | 8 | 464 | 235,989 | 8.0622 → 3.0268 | 5.0277 → 1.8876 |
| test | 12 | 913 | 464,036 | 7.6403 → 3.0430 | 4.4208 → 1.7607 |

全20本で個別NLLも下がった。学習中に244回記録したvalidation値は、並び順で最初の1本の先頭16区間に限られる。上表は全8本を評価した結果である。

要旨、統計物理の導入、グラフに関する手法、考察の4つの書き出しで、質問用区切りを付けずに最大192トークンずつ生成した。10万時点のgreedy生成は4件とも同一トークンを192回反復。1,000万時点では英語・数式・引用コマンドが現れたが、4件とも語句が循環した。導入では節を予告する同じ英語の句が続いた。生成4-gramのうち同じ列の2回目以降が占める割合は最終greedyで63.0–88.4%、温度0.8・seed 17で4.2–9.5%。温度を変えても数式の整合性、出典、段落の論旨には問題が残る。学習量だけが原因かはこの比較からは判定できない。

保存トークンから復元した216本の本文・SHA-256・ライセンスを固定版の配布ファイルに照合した。全216本にLaTeXの文書クラスと節があった。論文ID、group、本文SHA-256のsplit間重複は0件。splitをまたぐ全4,016組の英数字5-gram Jaccardの最大は0.02761だった。Tokenizer作成に記録された入力IDはすべてtrainに属する。arXivの原論文の版番号は216本とも不明である。

## 全体を起点にした本学習

1. **全件台帳と研究利用の根拠を固定する。** 配布版 `cee894837962fede5612cccf2a4c7cacf49b4c3a` の全50シャードは圧縮70,271,591,224バイト。全2,856,227行のID・本文ハッシュ・ライセンス・組立方式・分野を走査した。canonical ID（末尾の `vN` を除去）ごとに異なる本文SHA-256が複数ある版曖昧IDは0件。完全重複による余剰12,223行をまとめ、2,844,004本文をtrain 2,559,808、validation 141,959、test 142,237に分割した。全216本の旧所属を保持した。ただし出典に正確な原論文version情報がないため、版の時系列や最新版の選別は保証しない。配布元による全本文の計測はUTF-8で247,014,274,151バイト。ローカルで本文とハッシュを独立に再走査する。索引への掲載は利用許諾の確認と別の操作である。[固定データカード](https://huggingface.co/datasets/secemp9/arxiv-complete/blob/cee894837962fede5612cccf2a4c7cacf49b4c3a/README.md)
2. **本文を検査してトークン化する。** シャードごとに台帳のIDとUTF-8本文SHA-256を照合する。原文の数式、改行、マクロを保つ。空本文、撤回票だけの行、PDFラッパー、複数原稿が連結された行を区別し、実際の本文・LaTeX構造と除外理由を記録する。候補全体で近重複候補を抽出し、split間で同一原稿を含むグループは隔離する。既存Tokenizerを凍結し、採用したtrainの実トークン数、シャード別バイト数、除外件数を確定する。正確な原論文versionが得られない行を版間の訂正評価に使わない。
3. **全trainを読み切れる入力経路を作る。** 訓練用の本文は `paper_text.text` に限定する。各シャードの確定出力、全体manifest、Tokenizer、splitのハッシュをDriveに保存し、Colabの一時ディスクに必要なブロックを置く。サンプル用CLIの前方数シャード・JSONL 256 MiB上限を拡大するだけでは実現できない。全trainの各区間を重複なく巡回し、バッチ末で分割した区間の残りと次の読取位置を保存する。受入試験は小規模データの通し運転と途中再開で、対象トークンの欠落・二重処理がともに0件となること。
4. **既存pilotと分離した本学習を始める。** 1,000万トークン時の旧checkpointは比較資料として保管し、216本pilotの重みは本学習へ引き継がない。旧pilotのsplit・本文と全件コーパスの関係が全て証明されていないため、本学習は44,577,280パラメータの初期状態から始める。GPUスモーク試験はpilot上の別runとし、その重みを本学習に流用しない。本学習のDrive run IDはコーパスmanifest・全学習設定・初期化方式から作り、異なる科学的条件のcheckpointを誤ってresumeしない。同じrunの再接続ではoptimizer・scheduler・RNG・sampler・token countersを一緒に復元する。Drive snapshotは全ファイルとSHA-256を確認してからcommit pointerを切り替え、初期・最新・直前の確定点だけを残す。古いsnapshotの削除はpointer切替後に限る。
5. **全trainを一巡し、品質を比較する。** 学習上限は採用済みtrainの実ターゲット数一巡とする。実際のGPU、実効tokens/s、VRAM、Drive転送時間から残時間を更新する。1% warmup・末尾10% cooldownは現在のNotebookの初期条件であり、全コーパスでは未検証として設定・token scheduleをcheckpointに記録する。500M tokenごとに固定した節の続きをgreedy・seed固定の温度付き生成で確認し、反復率、空出力、文章の一貫性、LaTeX環境、引用・数式の不自然さを記録する。非有限lossや明白な反復崩壊なら直前の健全なcheckpointで止める。全trainを一巡した後、初期checkpointと本学習checkpointを同一条件で全validationのNLL/BPBおよび節別生成に比較し、testは最後に一度だけ評価して選択には使わない。旧216本pilotのtest結果は、今回のtestとは別の既知結果として扱う。
6. **容量と完了条件を分けて管理する。** セッションごとに利用可能なGPUで実測し、所要時間は残りの予測対象トークン数÷実効速度で更新する。チェックポイント転送・検証・再接続を含む時間とColab利用量を記録する。5億は中間評価点。全採用trainの1巡は全論文・全対象区間の消化記録で判定し、論文生成の達成度は上記の評価で別に報告する。

### 全候補の本文構造クロス監査

固定版本文統計と日本法候補台帳を全件照合し、候補2,844,004本のIDが本文統計にすべて存在し、train 2,559,808・validation 141,959・test 142,237の分割件数が一致することを確認した。原文を含まない監査結果は `artifacts/paper-text/body-census/candidate_structure_audit.json` にある。

構造フラグは互いに重ならない優先順で、単一のbegin/end対2,657,045本、追加endマーカー55,182本、追加beginマーカー49,028本、両方複数16,280本、マーカー欠落26,831本、fallback組立32,786本、短文またはNUL 6,852本だった。これらは記述的な区分で、採否判定ではない。データカードによればfallbackはTeXファイルをパス順に連結した行である一方、markerの単純判定ではコード例等を区別できず、documentclassやbegin markerのない行にもplain TeXの完全な文書が含まれる。[固定データカード](https://huggingface.co/datasets/secemp9/arxiv-complete/blob/cee894837962fede5612cccf2a4c7cacf49b4c3a/README.md)

この監査を受け、`body_quality` v2は複数マーカーを一律除外せず、最初のbeginから最後のendまでの内容で判定する。マーカーのない文書もdocumentclass/documentstyle、plain TeX終端、および節・題名等の構造が揃えば候補に含める。短文/NUL、fallback連結、片側マーカー、構造根拠がない行は別のレビュー区分に残す。**現在動いている全件tokenizeプロセスはv1コードを読み込んで開始したため、その出力だけでは最終コーパスにできない。** 完了後にv2基準で除外候補を再判定し、採用した本文を追加した統合・分割・近重複監査を行うまで、最終コーパス量を確定しない。

## 全50シャードで測ったデータ量

全50シャードから各4本を抽出した権利審査前のtrain全体調査では、200本の実測が8,085,890予測トークン、全2,559,808本への層別推定が100,170,191,270トークン（標準誤差6,841,184,462）だった。

全件候補台帳から旧216本を除き、同じ50シャードの各trainから4本、validationとtestから各1本を固定抽出した。本学習と同じ本文検査と節の確認を通った270本はtrain 184本・7,914,256予測トークン、validation 41本・1,490,875、test 45本・1,862,283。全50シャードが含まれる。異なるsplitの17,669組で英数字5-gram Jaccardの最大は0.08425、0.8以上は0組。旧コーパスとのsplit横断21,388組でも0.8以上は0組だった。固定Tokenizerでパックしたブロック、索引、監査、manifestの合計は23,181,532バイト。この標本は本文処理の動作確認用で、30条の4候補を法的に確定したものではない。

以前のCC等の限定候補だけに対する層別推定は26,315,713,532予測トークン（標準誤差2,080,707,972）だった。現在は全件を候補とするため、この値を全体量として使わない。権利根拠を問わず本文量を推定した100,170,191,270トークン（標準誤差6,841,184,462）も本文品質・重複除外後の確定値ではない。全件の本文・近重複審査後に採用トークン数を記録する。

### 全50シャードを代表する少量データでの実測

旧1,000万トークンの親モデルを保持し、新しいoptimizerとsamplerで81,920トークン（20更新）を学習した。Colab CLIで割り当てられたTesla T4は14.56 GiB、CUDA 13.0、PyTorch 2.14.1+cu130。FP16、文脈長512、microbatch 4、更新あたり4,096トークンで、全更新の損失と勾配は有限、重みが変化した。最初と最後の学習損失は3.04704と2.95947。更新時の中央値は25,209トークン/秒、PyTorchのピークは1,936.2 MiB。初期化・確認・ローカル保存を含む実行は29.15秒。私有Driveへの転送時間はこの値の外で測る。

同じ41論文・2,935区間・1,490,875予測トークンを、親と20更新後の両方についてT4のFP32、文脈長512、評価microbatch 8で全件再採点した。validation NLLは2.90242から2.89318、BPBは1.95591から1.94968へ低下し、全41論文でNLLが改善した。固定4プロンプトのgreedy生成は20更新後も4-gram反復率57.7–86.2%。温度0.8・seed 17では7.4–12.7%だった。新しいtestの本文をモデル選択用に採点していない。重みと生成本文は私有Driveが永続保存先となる。

確定した20更新時点の22ファイル・535,653,278バイトを実際に私有Driveから読み戻し、空の作業ディレクトリでSHA-256、設定、データ、ログを照合した。新しい学習プロセスで81,920トークンから5回更新し、累積102,400トークンに到達。復元直後との重みの差、有限な損失と勾配を確認した。再開分の更新時中央値24,899トークン/秒、ピーク1,937.3 MiB。25更新時点の全validationはNLL 2.88879、BPB 1.94672。greedyの4-gram反復率は57.7–86.2%で、温度0.8の手法プロンプトでは36.5%に上がった。損失と文章の反復は異なる方向に変化し得る。

25更新の保存点も私有Driveから全22ファイル・535,655,189バイトを読み戻した。別のローカルディレクトリに復元した結果、累積102,400トークン、25更新、学習設定、コーパス、ログが一致した。確定した重みと学習状態のSHA-256は `d7bfcec1ebe8ec556f3d482be44b2f758a755a5ad08edf19158c9804a44e588e`。この検証後にT4セッションを解放した。

同じ書き出しに続く著者本文との比較も行った。固定validationの41本を本文ハッシュに基づく順で調べ、要旨3件、導入3件、方法1件、考察3件の計10箇所を7論文から選んだ。各箇所は節見出しと本文の先頭をモデルに与え、続く192トークンを著者本文と対にした。モデルや生成結果は抽出に使っていない。手法の見出し名に合い、長さも足りる箇所は1件だった。CPU・FP32で計40本の続きを生成し、すべて192トークンに到達した。

| 同じ10箇所における4-gram反復率の中央値 | 著者本文 | 親モデル | 25更新後 |
| --- | ---: | ---: | ---: |
| greedy | 3.44% | 80.16% | 81.48% |
| 温度0.8・seed 17 | 3.44% | 10.58% | 6.08% |

25更新後のgreedyは10箇所すべてで著者本文より反復が多かった。温度0.8では10箇所中6箇所で著者本文を上回った。数値はこの固定標本での語句の反復を表す。論旨・数式・出典の妥当性は別に評価する。書き出しと生成本文を含む個票は研究者の私有Driveに保存した。

同じ親重み、入力順、FP16、4,096トークン/更新を使い、各条件2更新のwarmup後に10更新を測った。microbatch 4（累積2回）は22,181トークン/秒・1,936 MiB、microbatch 8（累積1回）は25,402トークン/秒・2,869 MiB。平均損失はそれぞれ3.066188と3.066198。microbatch 8はこのT4・固定有効バッチ・文脈長512で約14.5%速く、NotebookのT4既定に採用した。これは実測した実行性能の改善であり、未測定GPUに対する最適性を示さない。

設定ファイルの32,768トークン/更新でも2更新のwarmup後に各8更新を計測した。microbatch 8/16/32は順に29,785/31,177/31,693トークン/秒、ピーク3,070/5,319/9,798 MiB。同じトークン数を処理したときのAdam更新回数が4,096トークン設定の8分の1になるため、品質の比較は別途必要。NotebookのT4既定値は4,096トークン・microbatch 8とした。

約263億トークンは、後述する限定候補のパイロット推定であり、全件候補に対する見積もりではない。25,209トークン/秒を当てはめると約290 GPU時間（約12.1日連続計算）、32,768トークン/更新の短い比較で得た31,693トークン/秒なら約231 GPU時間（約9.6日）となる。後者は更新頻度が8分の1になる別の学習条件で、同等の品質は未検証である。

旧45.6日値は層別推定100,170,191,270 tokenをT4・25,402 tokens/sで単純に割った値で、実測完了時間ではない。続くv1 tokenizationの86.62B train target・T4約39.5日/L4約16.0日は、近重複・本文再審査前のpack概算だったため、**本番の確定量や所要時間として扱わない**。

### 全件コーパス確定値（2026-12-05）

全50 shardの固定revision `cee894837962fede5612cccf2a4c7cacf49b4c3a`をv2本文レビュー・類似度審査後にpackし、独立SHA-256検証を完了した。対象は `paper_text/` 内のpaper本文のみ（全2,856,227配布行を調査、完全重複12,223行を統合、2,844,004候補ID）。固定tokenizer hashは `302a77d4e808f1a5f5bf98730dcb7a0f4886649bdfa7af05d0f8632082c358ee`。最終splitはtrain 2,465,865本・91,289,511,599予測target、validation 136,767本・5,085,728,374 target、test 136,952本・5,054,463,262 target。保存済み全token IDは101,432,442,819（uint16、202,864,885,638 bytes）。trainを一巡する計画量は**91.29B target tokens**である。固定データ全体のmanifest/files SHA-256は `e4874dcff84ce1bd6830cf93561ac6970c9f61060c48a21db1a6ec1d4b0fd697`。

全50 shard・2,739,584採用paperの境界補正で126,578本・5,635,822,935 tokenを復旧した。類似度候補726,035組を照合、本文fingerprint一致/高類似等80,441組を記録し、8,451本を隔離（split内近重複3,598、split間1,641、共通類似度帯の人手確認対象3,212）。train/validation/testのpaper group漏洩は0、採用本文の完全重複は0。source auditでcanonical IDの異なる本文hashを持つIDは0だが、原資料に版の時系列がないため最新版選定は未保証。出力はbody-screen-v2に従い、論文以外の原資料/PDFは入力に含めない。

権利台帳の候補区分は明示ライセンス657,912本、日本法30条の4候補2,081,672本。後者は適用確定ではなく、取得場所・目的・市場影響等の個別法的判断を代替しない。ライセンス表示の細目と注意点は上表を参照。重み・原文・生成例は私有Driveに留める。

当時の全件候補に対し270本の試験で測った速度を当てはめると、L4/BF16で約365時間、T4/FP16で約800時間だった。これらは全件候補に対する旧試算である。現在の採用範囲とA100での実測は冒頭を参照。

## 非商用研究における採用根拠

研究中の重み・生成例・原文は非公開とし、公開PRに載せるものはコード・集計・手順とする。利用根拠は出典と適用範囲に結び付け、原資料やPDFは学習入力に使わない。

全件の本文SHA-256で照合すると、CC表示だけでは採用を決められない8,642行が、利用根拠のある別レコード22本文と完全一致した。根拠を持つ出典を記録し、同じ本文は1回だけ候補索引に載せた。内容の採否には各本文の構造検査も適用する。

| 配布元の表示 | 全行数 | 現時点の処理 |
| --- | ---: | --- |
| CC BY 4.0 / 3.0 | 510,667 / 5,944 | 原出典と表示・帰属情報を引き継ぐ |
| CC0 1.0 | 18,685 | 公共領域への提供表示と出所を記録 |
| CC BY-SA 4.0 | 26,857 | 帰属・継承条件を記録 |
| CC BY-NC-SA 4.0 / 3.0 | 56,156 / 4,401 | 非商用研究・帰属・継承条件を記録 |
| CC BY-NC-ND 4.0 | 72,368 | 非商用で私的に扱い、翻案物を共有しない条件を記録 |
| 旧公共領域表示 | 1,923 | 対象の権利・法域を確認する候補 |
| arXiv非独占配布許諾 | 1,734,444 | arXivへの配布許諾を記録し、第三者による研究利用の根拠を別に確認 |
| 記載なし | 424,782 | 権利者の個別許諾、他の公開版・適用法上の根拠を論文別に確認 |

現行の日本法候補台帳は、重複整理後2,844,004本（train 2,559,808、validation 141,959、test 142,237）。内訳は明示ライセンス等695,078行、30条の4候補2,161,149行である。旧公共領域表示1,923行もこの候補区分に含む。30条の4候補として台帳に入れたことは、各論文の適用を法的に確定したという意味ではない。以前の限定条件で得たCC等の候補692,178本（train 623,266、validation 34,504、test 34,408）は比較値として保持する。ライセンス条件と出典情報はレコード単位で残し、学習後の重み・生成例は私有Driveに限る。[CCのAIに関するFAQ](https://creativecommons.org/faq/#artificial-intelligence-and-cc-licenses)・[CC BY-NC-ND 4.0 原文](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en)・[arXivの許諾原文](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)・[文化庁の整理](https://www.bunka.go.jp/seisaku/chosakuken/aiandcopyright.html)

### 日本法の例外候補と未確定事項

文化庁の現行説明は、AI開発のための情報解析に著作物を収集・複製して学習する行為を、著作権法30条の4の対象例としている。一方、特定作品の創作的表現を出力させる意図がある場合、享受目的が併存する場合、また情報解析用データベースの市場を不当に害する場合などは同条の対象外となり得る。最終判断は法域・利用目的・対象著作物・具体的な利用態様に依存する。[文化庁「AIと著作権」](https://www.bunka.go.jp/seisaku/chosakuken/aiandcopyright.html)・[文化庁 FAQ](https://www.bunka.go.jp/seisaku/bunka_gyosei/kibankyoka/faq/index.html)・[著作権法30条の4に関する文化庁資料](https://www.bunka.go.jp/seisaku/chosakuken/pdf/94097701_02.pdf)

ユーザーは今回の非商用・非公開研究について日本法を前提にする意向を示した。このため、全2,856,227行を引き続き監査候補に含め、CC表示や明示許諾の有無だけで母集団から機械的に落とさない。著作権法30条の4は一般的なAI学習の根拠候補だが、全件一律の許諾を意味しない。本計画の目的は特定論文・著者の表現を再現することではなく、広範な論文本文から論文ジャンルの続きを生成する能力を調べることである。一方、実際の取得・処理場所、情報解析目的と享受目的の併存、出力の記憶・類似性、権利者の市場への不当な影響、オプトアウトは個別に確認する。これらを確認するまでは、非CCの行は「日本法30条の4候補」として明示ライセンス・個別許諾とは別に管理し、確定済みの権利根拠と誤記しない。学習開始時に採用根拠と条件を固定し、出力の類似性を監査する。

## 再現コマンド

Python 3.11、PyTorch 2.10.0+cpu、DuckDB 2.0.1で監査した。GPUは既存モデルの再採点・母集団の調査には不要。実ファイルへのパスは各環境で指定する。

```bash
python -m pip install -e '.[hub,inventory,test]'
REV=cee894837962fede5612cccf2a4c7cacf49b4c3a
python -m scripts.inventory_paper_text --revision "$REV" --output artifacts/paper-text
python -m scripts.plan_paper_corpus --inventory "artifacts/paper-text/$REV/inventory.json" --previous-corpus "$CORPUS" --output artifacts/full-split
python -m scripts.research_paper_rights --inventory "artifacts/paper-text/$REV/inventory.json" --plan artifacts/full-split/paper_split.json --output artifacts/research-scope-japan --exception-profile configs/research_scope/japan_30_4_candidate.json
python -m scripts.census_paper_bodies --inventory "artifacts/paper-text/$REV/inventory.json" --scratch "$SCRATCH" --output artifacts/body-census
python -m scripts.audit_candidate_body_structure --inventory "artifacts/paper-text/$REV/inventory.json" --scope artifacts/research-scope-japan/research_scope.json --body-census artifacts/body-census/body_census.json --output artifacts/body-census/candidate_structure_audit.json
python -m scripts.measure_paper_budget --inventory "artifacts/paper-text/$REV/inventory.json" --plan artifacts/full-split/paper_split.json --tokenizer "$CORPUS/tokenizer.json" --output artifacts/token-survey
python -m scripts.prepare_research_pilot --inventory "artifacts/paper-text/$REV/inventory.json" --scope artifacts/research-scope-japan/research_scope.json --previous-corpus "$CORPUS" --work artifacts/pilot-extraction --output artifacts/research-pilot
python -m scripts.audit_research_pilot --corpus artifacts/research-pilot --previous-corpus "$CORPUS" --output artifacts/pilot-audit.json
python -m scripts.estimate_research_pass --pilot artifacts/research-pilot --scope artifacts/research-scope-japan/research_scope.json --output artifacts/research-pass-estimate.json
python -m scripts.tokenize_research_shards --inventory "artifacts/paper-text/$REV/inventory.json" --scope artifacts/research-scope-japan/research_scope.json --tokenizer "$CORPUS/tokenizer.json" --scratch "$SCRATCH" --work artifacts/token-partitions --wait-for-sources
python -m scripts.finalize_research_corpus --work artifacts/token-partitions --previous-corpus "$CORPUS" --output artifacts/research-paper-blocks
python -m scripts.audit_paper_run --corpus "$CORPUS" --source-parquet "$SAMPLE_PARQUET" --run "$FINAL" --output artifacts/data_and_loss.json
python -m scripts.evaluate_paper_continuations --earlier "$EARLIER" --later "$FINAL" --corpus "$CORPUS" --device cpu --threads 8 --include-test --output artifacts/checkpoint_comparison.json
python -m scripts.compare_validation_passages --earlier "$PARENT_RUN" --earlier-training-corpus "$CORPUS" --later "$QUALIFICATION_RUN" --corpus "$QUALIFICATION_CORPUS" --device cpu --output "$PRIVATE_DRIVE/paired-validation-passages.json"
```

途中まで作成した`body-screen-v1`のpartitionをそのまま再利用する場合は、finalize前に保留行だけ現行ゲートで再審査する。新規に現行ゲートでtokenizeしたpartitionには実行しない。

Colab Notebookは50 shard分のDrive token-partitionを保持して再開できるようにし、最終corpusをcommitして`release_audit`が成功した後だけ中間partitionを削除する。corpus確定や監査に失敗した場合はpartitionを残して再実行可能とする。削除に失敗しても監査済みcorpusは有効なまま利用でき、Drive容量を余分に使った旨を表示する。

```bash
python -m scripts.review_research_partitions --inventory "artifacts/paper-text/$REV/inventory.json" --scope artifacts/research-scope-japan/research_scope.json --tokenizer "$CORPUS/tokenizer.json" --scratch "$SCRATCH" --work artifacts/token-partitions
```

旧runのSHA-256は10万時点が `66cfda5ef0feb10ef3e533136d57b57fb8c2c718609a9285767249c2a69f95b0`、1,000万時点が `38ab3a2af87179daf1d6572a4c125319c34ea1bb408cb6aa5842ab8e5adda879`。凍結した全体の候補索引は `f7d100af819d2b47aba41ededb214302a5e85c28eff60b47d15638d81dda2d5c`。本文・重み・生の生成結果は個人のDriveに保管する。

### 更新: T4上のcompile + fused optimizer速度計測

Notebookのsource pin `7c87b0c73fae0f047b6924105ea7b5134d6c2dc6`でT4、FP16、4,096 targets/updateのeager/compileを同一ABBA条件で測定した。GPU fused AdamWを両条件に適用し、compileは42,794 tokens/s、eagerは29,273 tokens/sだった。約46.2%の短期速度差により、重複隔離前の91.69B train target上限を単純換算した理想step時間は24.8日まで下がる。これは全コーパスの持続速度ではなく、checkpoint/validation/Drive転送を含まず、全件pack監査とCU残高も未確定なので全量runの完了保証ではない。設定詳細とABBA各runは[OPTIMIZATION.md](OPTIMIZATION.md)に記録した。実測の差分をNotebook既定に反映したが、全コーパスでのloss/継続生成品質はまだ未検証である。

2026-12-05に本番予定のsequence length 1,024→2,048、32,768 tokens/updateでL4/BF16とT4/FP16を再測定した。microbatch 8/16の速度はほぼ同じで、16はVRAMを大きく増やし、T4では長文脈でOOMになったため当時のNotebookは8を採用した。有効batchはgradient accumulationで保ち、短いpilot向けの512/4,096条件を本学習に使わない。v1の重複隔離前上限へこの速度を単純適用した理想step時間はL4約15.2日、T4約33.6日。各測定と制限は[本番shape測定](OPTIMIZATION.md)に記録した。これらは270-paper train-only pilotの速度測定であり、全コーパスの学習品質・Drive込みの速度・完了時間を示すものではない。

## 2026-12-05: 全コーパス転送・Colab監査の実行記録

固定した配布元revision `cee894837962fede5612cccf2a4c7cacf49b4c3a` から作成した本文専用コーパスをT4 runtimeへ転送した。監査対象は2,739,584論文、101,432,442,819予測token、12,152 token block（合計202,864,885,638 byte）。分割はtrain 2,465,865論文、validation 136,767、test 136,952。入力prefixは`paper_text/`のみで、PDF・原資料は含めていない。研究根拠台帳は明示ライセンス657,912本と日本法30条の4の適用候補2,081,672本を区別する。後者の件数は個別論文への法的適用を確定しない。

T4上のfull-corpus verifierは、本文prefix・split件数・論文グループ漏洩0・完全重複0・近重複候補比較726,035組と一致数80,441組を検査し、12,152 blockのサイズとSHA-256、総token byte数のassertionを実行した。処理後のJSON報告生成が存在しない`manifest['revision']`を参照して`KeyError`となり、Colab supervisorの正式な`full_transfer_acceptance.json`は作られなかった。保存済みexecution logでは例外が最終report式にあり、最後のblock loopと総byte数assertion後に起きたことを確認した。従って監査記録の状態は**PASS_WITH_REPORT_SERIALIZATION_ERROR**であり、Colabが正式なPASS markerを書いたとは扱わない。203GBの全hash loopは再実行していない。

Google Drive APIコネクタから、以前の別runで保存済みの1,000万token pilot checkpoint（SHA-256 `38ab3a2af87179daf1d6572a4c125319c34ea1bb408cb6aa5842ab8e5adda879`）とmetadataを読み出せることは確認済み。このpilotは全コーパスrunの初期重み・学習結果ではない。今回のColab T4では`drive.mount('/content/drive')`の認証承認後もcredential propagationがHTTP 400となり、読み取り専用probeで`/content/drive/MyDrive`が存在しないことを確認した。アカウント選択画面でCLIのGoogleアカウントを明示選択した1回のsetup retryも同じ結果だった。Colab CLI 0.8.0のmount経路ではDrive FUSE保存・復元を検証できていないため、今回の全コーパスについてDrive checkpointは未作成である。これ以上の同一mount再試行はしていない。

この時点での本学習は未開始。全件候補の一巡に対するT4での旧試算は約800時間であり、Drive転送・検証・再接続を含まない。

### 2026-12-05: GPU Control runの照合

別のGPU Control実験台帳で、同じリポジトリの固定commit `d32ae5ba1df27f2c93915b68e78ce67a60254c64` を使ったModal `map_training` runが4件見つかった。このcommitは本PRの現在のhead `4771b844d486d70089aa3e3b29a6cf2876ae5627` と異なる。台帳上は2件がGPU使用ありで92/94 step終了し、2件は失敗（124 step時のruntime limit、provider failure）。成功runの各checkpoint metadataは535,142,151 byteだが、cleanup stateは`unknown`。この照合でloss、コーパスmanifest、checkpoint読戻し、評価artifactは確認できず、当該source commitのmanifestも現在取得できなかった。登録sourceのpreviewは有効な料金見積りなし・`executable=false`を返した。したがってこれらは全コーパス学習や品質評価の証拠として扱わず、再開checkpointにも採用しない。

### 2026-12-05: CPU suiteとDrive API probe

作業branch head `8b89c5d1cc46704d818f3ef78893113bb447ad08` でCPU suiteを実行し、131 passed・1 skipped（`huggingface_hub`未導入による`tests/test_research_partitions.py`の任意依存skip）、43.92秒だった。Python 3.11 / PyTorch 2.10.0+cpuを使用し、不足していたDuckDB 2.0.1とPyArrow 25.0.1は一時依存ディレクトリに入れた。tracked sourceと`uv.lock`は変更していない。

Drive FUSEを使わないColab native auth + Drive APIの実行可否を調べるため、CPU専用の[診断Notebook](../notebooks/drive_api_probe.ipynb)を追加した。Notebook JSONとPython cellのsyntaxはローカルで検査したが、Colab runtimeでの認証、1 MiB upload/downloadのSHA-256往復、Drive容量は未実行。直近のsession一覧にruntimeはなく、診断結果も受け取っていない。成功しても示すのは小ファイルのDrive API read/writeだけで、203 GBコーパスの格納・ランダム読み込み性能やcheckpointの中断復旧は別途検証が必要。本学習、全validation/test、section continuation評価は未実行であり、学習済みモデルとは扱わない。

### 2026-12-05 23:25 JST: ADC認証とColab/Driveの現状

過去にユーザーが完了したGoogle ADC認証を使い、WSLから`colab --auth=adc sessions`を実行した。Googleログインの再入力なしで応答し、active sessionは0件だった。同じ認証方式の`colab --auth=adc usage`は使用率0.00/hour、active assignments 0を返した。既定のColab CLI認証は暗号化keyringのパスワード入力を要求するため中断し、パスワードを取得・記録していない。GPU Control経由は別系統で、Sites側`GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`により未接続のまま。

Google Driveコネクタでは`MAP44M/full-corpus-run-20261205`が空と確認した。`paper-text-cee89483`にはmanifestと約16.8 MBの転送probeしかなく、203 GBの全token blockや本番checkpointはDriveに存在しない。Google Driveアカウント接続済みという事実だけでは、Colabランタイム内のDrive API資格情報を検証できない。

この診断ではGPUを起動していない。当時の課題は[Drive API診断Notebook](../notebooks/drive_api_probe.ipynb)での転送とSHA-256照合、大容量データの読込とチェックポイント復元だった。

Colab CLIのCPU-only `run`で同じ認証関数を試したが、`google.colab.auth.authenticate_user()`が対話UIを待ち、180秒間kernel出力がなくTimeoutErrorとなった。CLIは作成したCPU sessionを自動停止した。Drive API処理へ到達する前の停止であり、Google Driveへの書込みはない。このCLI実行経路で対話認証を代替できないことを確認したため、同じ経路は再試行しない。

2026-12-06 00:49 JSTに、固定したローカル全件コピーを独立再検証した。`python .codex/verify_full_corpus.py`は exit code 0 と `status=PASS` を返し、12,152/12,152 blockの期待サイズ・SHA-256、総101,432,442,819 tokenと202,864,885,638 byte、manifest/tokenizer/records hash、50件の `paper_text/` source shard、2,739,584件すべてkind=`paper`、split group漏洩0、完全重複0を確認した。近重複候補726,035組を照合し80,441組を一致として処理済み。固定revisionは`cee894837962fede5612cccf2a4c7cacf49b4c3a`、corpus SHA-256は`e4874dcff84ce1bd6830cf93561ac6970c9f61060c48a21db1a6ec1d4b0fd697`。これはCPU上のローカル全件検証であり、前述のColab remote supervisor markerが失敗した事実は別に残す。また、データ監査PASSはDrive転送、checkpoint再開、本学習、学習後評価を意味しない。

### 2026-12-06: Colab内Drive API診断

更新済みのCPU専用診断NotebookをColab UIで実行した。ランタイムはCPUで、GPUは割り当てていない。Colab内のDrive API認証を確認し、1,048,602 byteの一時ファイルを新規作成、全byteとSHA-256を読戻し照合してから削除した。診断結果JSONはDriveへ保存され、Driveコネクタで読戻しを確認した。報告された上限は5,497,558,138,880 byte、使用量7,814,745,633 byte、空き5,489,743,393,247 byteで、202,864,885,638 byteのtoken block全量は容量上収まる。これはDrive APIの小ファイル往復と申告容量のみを確認する。203 GB corpus転送、実データの復元速度、resumable uploadの大容量挙動、原子的checkpoint切替・排他lock・中断復旧はまだ検証していない。

本番Notebookの既存経路に合わせて同じColab CPU runtimeで`drive.mount()`を試そうとしたところ、Colab UIがNotebookにDrive内ファイルの変更権限を与える確認を表示した。その許可確認で停止し、まだ承認していない。したがってDrive FUSE mountは未検証であり、本学習Notebookを実行可能と判定しない。GPU Controlは使用せず、全件学習も開始していない。

\n


### 2026-12-06: Colabでの実行再開

ユーザーの指示に従い、GPU Controlではなく実際のGoogle Colabで `notebooks/train_colab.ipynb` を開いた。Colabのアカウントを画面で確認した。ランタイム設定で既定選択のTesla T4を保存して接続したが、Colabは「GPUを使用するバックエンドは利用できません」と返した。CPUへ切り替える選択はせず、学習セルは開始していない。したがってGPU実測値、loss、tokens/s、VRAM、本学習は未取得。

同じColab UIで `drive.mount('/content/drive')` のセルを実行したが、認証後に `ValueError: mount failed` となった。直前のDrive API 1 MiB read/write PASSとは別経路であり、このDrive FUSE失敗後も大容量のコーパス・checkpoint保存や復元は未検証。GPU Controlは使用していない。GPU allocationとFUSEのいずれも現在の実行を阻んでいるため、同条件の再試行は行っていない。

2026-12-06 JST、Google Colab CLIのADC経路でT4セッションを割り当て、`torch.cuda.is_available()`、CUDA、PyTorch、native BF16、GPU名、VRAMを実カーネルで確認した（Tesla T4、CUDA 13.0、PyTorch 2.14.1+cu130、native BF16 false、VRAM 15,637,086,208 byte）。CLIのDrive mountも試みたが、Colabの対話承認後にDrive mount完了は確認できなかった。最初のT4セッションでは別のColab L4 endpoint向けOAuthページもブラウザに現れたが、CLI履歴上のmount認証URL自体は当該T4 endpointを指定していた。セッションはmount処理中にBUSYとなり、その後停止した。

別のColab CLI T4セッションでは `notebooks/train_colab.ipynb` のセル01を転送し、実行履歴に実行コードと完了出力が記録された（Tesla T4、14.56 GiB、CUDA 13.0、PyTorch 2.14.1+cu130、native BF16 false）。CLI 0.8.0の実行呼び出しはその後 `RuntimeError: Connection was lost` を返したため、その場では出力を見落としていた。履歴を再確認した結果、GPU検査セルは完了している。以降、Colab CLIを公式0.8.1へ更新したが、GPUランタイムに対する更新後の接続性は未検証。セッション停止は履歴確認後の手動停止である。セル02以降のソース取得・依存導入、Drive認可とmount、forward/backward、optimizer更新、GPU smoke、データ準備、本学習は未実施。GPU Controlへの切替や、既存CPUセッションの停止はしていない。
