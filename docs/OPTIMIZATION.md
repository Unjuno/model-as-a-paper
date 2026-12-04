# GPU学習を最適化しやすいようにする運用契約（MAP-44M v0.1）

GPUとCPUの実測結果は第7節に記録する。全コーパスの完了時間はまだ測定できていない。
学習内容を変えず、実行性能だけを変える設定と結果を分けて記録する。

## 1. 変えてよいもの／変更すると新しい実験になるもの

| 種類 | 設定 | resume時の扱い | 品質比較での扱い |
|---|---|---|---|
| 実行用 | `--micro-batch-size` | 可 | 有効batch token数は同一。数値丸め差はあり得る |
| 実行用 | `--checkpoint-steps` / `--checkpoint-seconds` | 可 | GPU時間に保存時間を含めて比較する |
| 計算単位 | `training.batch_tokens` | 不可 | 変えるなら別run/実験 |
| モデル | 層数、幅、head数、語彙、RoPE | 不可 | 新モデル＋再学習。名前を変える |
| 学習 | LR、warmup、replay比、乱数、系列長 | 不可 | 新run/新目的。ただし専用cooldown遷移あり |
| コーパス | manifest、tokenizer、split | 不可 | 通常resumeは拒否。別runを作る |

## 2. 学習前に必ず

```bash
python -m pytest -q
python scripts/setup_training.py --output data/papers --max-papers 256
python -m model_as_a_paper.cli preflight --config configs/map44.json --data data/papers
```

長期学習に256論文のサンプルを使い続けない。実際の主学習は、十分な分量の論文本文を
`--source paper-text`または権利・版を確認した独自JSONLで準備する。
最初からHFの全16TBを取得しない。

## 3. Modalでの最小試験と計測

Modal公式の現在価格・Workspace上限・残クレジットをUIで確認する。
時給はGPU+CPU+メモリの**総単価**を入力する。`--budget-usd`は推定計算時間の制限であり、
クラウド提供者の硬い請求上限ではない。

```bash
modal volume create map-data
modal volume put map-data data/papers /corpora/papers
modal run modal_apps/train.py --dataset papers --run-name pretrain-001 \
  --config configs/map44.json --steps 20 --seconds 300 \
  --budget-usd 0.20 --hourly-rate 1.10 \
  --micro-batch-size 2 --checkpoint-steps 5 --confirm-cost
modal volume get map-data /runs/pretrain-001 runs/pretrain-001
python -m model_as_a_paper.cli stats --run runs/pretrain-001
```

再開時には、同じ`run-name`と`--resume`を指定する。
GPUメモリが厳しい場合は**runtime only**の`--micro-batch-size 1`に変更する。
通常はlossのlogを比較する前に、実際の更新トークン数・使用データ・学習設定を確認する。

## 4. 速度測定の条件

- 同じGPU型番・台数・CUDA/PyTorch/SDPA backend・BF16精度・電力制限／クロック（取得可能なら）。
- 同じ原文、モデル、系列長、有効batch tokens、微調整目的。Microbatchだけを変える試験ではその旨を明記。
- 準備・Image build・保存・評価・転送をGPU step時間と**別記**し、最終判断では全費用を合算。
- 先に数stepでメモリ・実行速度を測り、複数stepの中央値と範囲を比較。
- `torch.compile`や別kernelの導入は、正答・数値の回帰を確認後、別ブランチで実施。
- H-Netとの比較では同じ原文byte数、同じFLOPs、同じ課金額を別々に比較する。

## 5. 測定結果からの判断

`metrics.jsonl`は`step_seconds`（CUDA完了まで同期した実時間）、`input_tokens`、
`cuda_peak_memory_mib`、`runtime_micro_batch_size`、`loss`を記録する。
`stats`は最新checkpointより先の未確定ログを拒否する。強制停止などで先行ログが
残った場合、`resume`で監査ファイルへ退避してから次stepを記録する。

**H-Net・Mamba・ESは初期ブランチに混ぜない。**
設計上の変更は、まず独立branchでBPB/科学QA/更新後の保持と実課金まで比較する。

## 6. 残る制限

- Modal SDK・CUDA/BF16・実GPU・HF遠隔ParquetはこのCPU環境で未検証。
- 自動的なOOMリトライ/自動microbatch探索は未実装（optimizerの途中状態を汚染するリスク）。
- 標準ライブラリのBPEはCPU参照実装で、実コーパス前処理速度の最適化対象。
- `paper_text`のバージョンは追跡されない。訂正の厳密な時系列評価には使わない。
- 科学的正確性・References実在性・真の忘却は専用の独立評価器が必要。

## 7. Colab L4の実測最適化（2026-12-04）

L4、22 GiB、CUDA 13.0、PyTorch 2.14.1+cu130、44,577,280パラメータで確認した。最初の合成token計測はsource commit `1c4cc4a8c49ecc101ea6093223506519a3eb6ec5`、実論文比較は`239e384da3381293408f562ff5b35fda5f12bf60`を使用。合成token結果はCUDA性能の事前診断であり、最終判断には実論文pilotの比較を使う。

### 実論文pilotでの同条件比較

初期checkpointは10,000,000 tokens・2,442更新。利用したv2 pilotは論文のみでtrain 184本、validation 41本、test 45本。testは開かず、両runを同じ初期checkpointからBF16、sequence length 512、microbatch 8、4,096 tokens/update、learning rate 0.0006で20更新（各81,920 train targets）実行した。validationはFP32で41本すべて、1,490,875 targets・2,935 windowsを採点した。続き生成はvalidationの10箇所（abstract 3、introduction 3、methods 1、discussion 3）で、出力本文は私有Colab一時領域にのみ置き、公開集計には含めていない。

| 実行方式 | 更新中央値 tokens/s | 初回step | peak VRAM | 学習loss（初→終） | 全validation NLL / BPB |
|---|---:|---:|---:|---:|---:|
| eager | 47,135 | 1.50 s | 2,870 MiB | 3.04691 → 2.95971 | 2.89317877 / 1.94968170 |
| `torch.compile` | 62,522 | 36.14 s（compile込み） | 2,374 MiB | 3.04696 → 2.95955 | 2.89317842 / 1.94968146 |

速度中央値は最初の2 stepを除外した。実論文データではcompiledがeagerより32.6%速く、peak VRAMは17.3%少なかった。JIT compileを含む初回stepは36.14秒で、短いsmoke runではこの起動費用を含めて判断する。validationのcompiled−eager差はNLL `-3.5e-7`、BPB `-2.4e-7`。10箇所のsection continuationの4-gram反復率中央値はcompiledとeagerで同一だった。greedy生成の反復は依然高く（section別0.67–0.85）、20更新をモデル品質の達成とみなさない。

この比較では科学的設定・有効batch・Tokenizer・分割を変えず、実行時だけcompiled/eagerを切り替えた。checkpointは非compiledモデルの重みを保存し、実行方式はmetricsとruntime metadataに記録する。CPUの再開テストでcompiled→eagerの継続も確認した。NotebookはこのL4/PyTorch/CUDA組合せに限りcompileを既定にし、他GPUまたは異なるPyTorch版ではeagerを使う。長期runでも損失・有限性・生成反復を監視し、問題が出たら同じcheckpointからeagerで再開できる。

### Colab T4のmicrobatch 8/FP16実論文pilot計測（2026-12-05）

指定したColab ProアカウントでT4 Standardを割り当て、source commit `41cdf820bd6c0dfe00f946719fe22c9547204c42`、PyTorch 2.14.1+cu130、CUDA 13.0、compute capability 7.5で20更新を実行した。50 shardを調査した270本pilotのtrain splitのみを使い、sequence length 512、microbatch 8、accumulation 1、4,096 targets/update、FP16/eagerを測った。optimizer状態110項目、重み変化、全loss・gradientの有限性を確認し、44,577,280パラメータを維持した。中央値は27,700 tokens/s（0.147868秒/update）、ピーク割当VRAMは2,870.1 MiB。最初のstepは1.34秒だった。チェックポイント保存、Drive転送、validationは計測に含めず、全コーパスの品質や持続速度を示す値ではない。

同じT4で以前実行した10M-token pilotは保存設定がBF16・microbatch 1（accumulation 8）、中央値5,474 tokens/sだった。PyTorch 2.14の`is_bf16_supported()`は`including_emulation=True`が既定なので、native-only確認には`False`を渡す必要がある（[PyTorch 2.14 API](https://docs.pytorch.org/docs/2.14/generated/torch.cuda.is_bf16_supported.html)）。実測T4はnative BF16非対応のため、この旧runはnative BF16の結果ではない。新しいColab Notebookはnative BF16だけを選び、T4ではFP16を使用する。共通の`preflight`と`Trainer`もBF16エミュレーションをnative supportと誤認しないよう変更し、2件のRED→GREEN回帰テストを追加した。約5.1倍の差は精度とmicrobatchを同時に変えた過去runとの比較なので、どちらか一方の効果とは解釈しない。

### Colab T4でのtorch.compile比較（2026-12-05）

Notebookがpinする最新commit `7c87b0c73fae0f047b6924105ea7b5134d6c2dc6`をColab Tesla T4 Standard、PyTorch 2.14.1+cu130で実行した。270-paper train-only pilot、FP16、sequence length 512、microbatch 8、4,096 targets/updateを固定し、CUDA fused AdamWを両条件で使ってeager/compiled/compiled/eagerのABBA順に比較した。各runは初回step・compile起動を含み、その後2 warmup更新、20測定更新を行った。44,577,280パラメータを維持し、全測定lossとgradient normは有限だった。

| 実行方式 | 1回目のstep | 定常step中央値 | 定常tokens/s中央値 | peak VRAM |
|---|---:|---:|---:|---:|
| eager | 1.397 s / 0.158 s | 0.14025 s / 0.13961 s | 29,206 / 29,339 | 2,870.2 / 2,870.8 MiB |
| `torch.compile` | 46.35 s / 0.099 s | 0.09591 s / 0.09552 s | 42,709 / 42,879 | 2,375.4 / 2,375.4 MiB |

ABBA条件内の中央値はeager 29,273、compiled 42,794 tokens/sでcompiledが46.2%高かった。compile起動込みのrunでは約45秒の追加起動を、定常約1,017更新（約4.2M targets）で取り戻す。重複隔離前のtrain target上限91,689,263,985を固定した単純換算はeager約36.25日、compiled約24.80日（約11.45日短縮）。保存・途中評価・全validation/test・Drive I/O・GPU速度変動を含まないため、完走予測ではない。compileはこの速度pilotでvalidation品質を評価していない。NotebookはPyTorch 2.14.1+cu130のT4/FP16条件に限ってcompileを選び、他GPU/版は実測した組合せがないためeagerを使う。

### RTX 4060でのfused AdamW比較（2026-12-05）

ローカルRTX 4060 8 GiB、PyTorch 2.10.0+cu130、native BF16、同一の270-paper train-only pilotで、sequence length 512、microbatch 8、gradient accumulation 1、4,096 targets/updateを固定した。eager AdamWとfused AdamWをABBA順に2回ずつ、各30測定更新（各3 warm-up更新）で比較した。中央値は21,244対22,049 tokens/sでfusedが3.8%高く、ピーク割当は3,864.6対3,856.9 MiB。全損失・勾配は有限だった。fused実装はCUDAでのみ使い、CPUは従来の非fused経路を保つ。RED→GREENのCPU/CUDA分岐テストを追加し、全CPUテスト125件が成功した。

これはRTX 4060上の短いpilot比較であり、Colab T4/L4や長期runの速度改善率ではない。重み更新の丸め差と品質は未評価なので、全コーパスvalidationで損失と生成品質を追跡する。チェックポイント保存・Drive転送・validationを含まないため、全件完了時間には直接換算しない。

変更後の本番`Trainer`はColab T4でも単一更新を実行した（PyTorch 2.14.1+cu130、FP16、microbatch 8、4,096 targets/update）。fused AdamWが有効で、44,577,280パラメータ、有限なloss 9.9147とgradient norm 48.2879、重み更新、ピーク割当2,554 MiBを確認した。初回stepは1.509秒。これは初期化を含む単一更新で、fused/eager速度比較ではない。

### Colab長期runのI/O設定

`notebooks/train_colab.ipynb`は、実測したL4/T4でmicrobatch 8を使い、1更新4,096 targetsを維持する。ローカルcheckpointは2,000更新または300秒ごと、Driveへの確定は少なくとも900秒ごとの次checkpoint、validationは1,000更新ごとにした。学習データ・系列長・optimizer・有効batchは変わらない。L4実測速度では2,000更新は約131秒相当だが、長期runの保存・評価を含む速度改善率はまだ実測していない。Colab Proの実行時間・GPU割当は変動するため、1回10時間で区切り、Drive checkpointから再開する。Colabは一般に最大12時間で、利用枠により早く終了し得ると案内している。[Google Colab FAQ](https://research.google.com/colaboratory/faq.html#resource-limits)。

全体コーパスのblock cacheは、manifest上のtoken block合計とColab一時ディスクの空きに合わせて最大化し、checkpoint用に12 GiBを残す。前回runtimeに残る同じmanifestのcacheは再利用し、必要なら古いcacheだけを削って空き容量を確保する。全blockがローカルcacheに入る場合はDriveからの反復読み込みを避けられる。空きが少ないruntimeではcache量が下がり、Driveから再取得する回数が増える可能性がある。GPU runtimeでの実データ読み込み速度は未測定。

### 全コーパス一巡の本学習設定

Notebookでは216本pilotをGPU smoke専用とし、本学習は44,577,280パラメータの初期状態から開始する。pilot重みを引き継がないため、全件コーパスとのID・split対応が証明されない既存pilotによる混入を避け、初期checkpointも同じ全件run内で保存する。Drive run名は全件manifest・全学習設定・初期化方式を含むhashから作る。

Drive上の保存は、一時ディレクトリへの全ファイルコピー、SHA-256照合、ディレクトリ確定、commit pointerの原子的切替の順に行う。pointer切替が完了した後だけ、初期・最新・直前の確定snapshot以外を削除する。転送やpointer切替が失敗した場合は前の確定点が残る。Driveの削除操作に失敗しても学習checkpointのcommitは成功扱いとし、古いsnapshotが余分に残るだけとなる。これにより長期runのoptimizer込みsnapshotが容量を際限なく消費するのを防ぐ。

学習上限は採用trainの実ターゲット数一巡とする。確定train target数の1%をlinear warmup、最後の10%をlinear cooldownとする設定を追加した。旧10M-token pilot向けの10M warmup/50M cooldownを全コーパスへそのまま流用しないためである。これは学習率scheduleの科学的変更であり、全コーパスの品質は未検証。設定と累積tokenはcheckpointで固定され、同じ条件で再開する。

全trainを消化した後、初期・本学習checkpointを同じ固定条件で全validation loss/BPBおよびvalidation上の要旨・導入・方法・考察続き生成に比較する。finite loss改善、非空出力、各section/temperatureの4-gram反復率中央値が0.50未満を機械screenし、文章例をNotebook出力とprivate Drive reportへ保存する。その後testを一度だけ最終診断として採点するが、test結果でcheckpointや設定は選ばない。評価進捗をDriveに保存し、再接続後にpaper単位で完了結果を再利用する。長期生成の一貫性は損失だけで合格扱いしない。

### 合成tokenによる性能診断

各条件3更新warmup後の10更新中央値。実論文pilotの品質判断には使わない。

| 条件 | 有効tokens/update | median tokens/s | peak VRAM |
|---|---:|---:|---:|
| FP16 eager、microbatch 8 | 4,096 | 46,536 | 2,871.6 MiB |
| BF16 eager、microbatch 8 | 4,096 | 47,834 | 2,867.6 MiB |
| FP16 eager、microbatch 8 | 32,768 | 55,424 | 3,058.3 MiB |
| FP16 `torch.compile`、microbatch 8 | 4,096 | 63,051 | 2,376.2 MiB |

32,768 tokens/updateはL4 eager比で19.1%速いだけでoptimizer更新間隔を8倍にするため、品質検証なしに採用しない。2026-12-04に全50 shardのv1 partitionを確定した。候補2,844,004本のうちscreened本文2,621,457本。trainは86,618,253,468、validationは4,824,872,981、testは4,798,834,765 targets。uint16 tokenファイルは192,489,165,342 bytes、recordsを含むv1 partitionは193,330,357,767 bytes。screened本文の元UTF-8総量は219,521,168,137 bytes。trainだけを更新する理想step時間は以前のT4実測25,402 tokens/sで約39.5日、短時間L4 compiled速度62,522 tokens/sで約16.0日。これはv1実量を使った単純除算で、本文v2再審査・近重複除外・評価・Drive保存・再接続・割当変動を含まない。v2後に採用token数と計画を更新する。

集計と条件は[再現用JSON](l4_compile_pilot.json)に保存した。重み・生成本文は含めない。

### CPU本文tokenizerの重複piece cache

旧実装と同じgreedy merge・同じ文書内cacheを維持し、Tokenizerインスタンス内に上限32,768件のLRU cacheを追加した。代表試験は保存済み216-paper corpusのtrainから12本を選び、既存Tokenizerで復号した合計2.98 MiBを3周処理した。旧encoder 2.341秒、新encoder 1.827秒（1.28倍）。両方の全token ID列が完全一致し、Unicode、数式、80 byte超piece、反復文書の回帰テストも通過した。これは小規模・同一文書反復のCPU試験であり、全50 shardの前処理速度改善を保証しない。v1 tokenizationを実行中のworkerにはプロセス起動時の旧コードが残るため、この変更は次に起動するtokenizer workerから適用される。

### 正規表現piece走査のPython反復削減

`pieces()`は同じコンパイル済みpatternで`finditer()`から`findall()`へ切り替える。match objectとPython generatorの反復を減らし、UTF-8化・64-byte境界分割・BPE mergeは変えない。旧`finditer()`実装との回帰比較ではpilot corpusの24万tokenをdecodeした584,699 UTF-8 bytesを3周し、719,961 token IDが完全一致（SHA-256 `a49038d7bd7dbdee982305c59dd5347e703b4e30b8e8a7aa4f6b52fe126cee22`）。壁時間は0.925秒から0.546秒（1.69倍）。Unicode、LaTeX、長いpiece、空白、改行の既存64-byte分割との一致は回帰テスト3件で確認した。短いpilot抜粋の測定であり、全文書・全50 shardの持続速度改善は未測定。既に起動したv1 workersには反映されない。

### 実シャード先頭バッチのTokenizer比較

固定リビジョンの`train-00033-of-00050.parquet`から実際の先頭64行を読み、スコープ照合・本文品質判定・近重複指紋計算を行った60論文（2,572,556 token ID）を、実行開始時の旧Tokenizer（commit `5a1ff33`、`finditer()`、文書間piece cacheなし）と現在版（`findall()`、piece cacheあり）で比較した。旧版4.946秒、現在版2.810秒で1.76倍速く、全token IDのSHA-256は両方`0bd40b9c11c046c3e435dd94ac5c72979c812fdec8a0ee6b957a3d69356592b8`で一致した。これは実シャードの1バッチだけのCPU前処理測定で、全50 shardの持続速度や学習GPU速度を示さない。現在の長時間tokenization workerは旧Tokenizerを起動時に読み込んでおり、この改善はその実行には反映されない。

さらに文書内cacheを64 UTF-8 bytes以下の正規表現一致文字列で引くようにし、繰り返し単語や空白の再UTF-8化を省いた。64 bytesを超える一致は元の64-byte分割とbytes片cacheを維持する。旧Tokenizer（commit `5a1ff33`）と最終版を同じ60論文・同じ保存済みシャード列でABBA順に各2回測ると、旧版3.6989/3.4521秒、最終版1.2127/1.2742秒で中央値比2.875倍。各論文ごとのBOS/EOS付き全2,572,674 IDsは保存済み範囲と完全一致し、SHA-256は`6e35caefdab580bf5fc44b7bf778cb18dfefecc89dd910058d319b3384e8570d`。回帰テストはUnicode、64-byte境界、長い反復、無効サロゲート、cache上限を含む。これはCPU前処理1バッチの測定で、同時に他のtokenization workerが稼働していた。全50 shardや学習GPUへの速度外挿はしない。起動済みworkerには反映されない。

2026-12-04 15:07 JSTの読み取り専用`py-spy`スタック採取では、稼働中8 workerすべてが`ByteBPE.encode`内でGILを保持していた。同時点で完了レシートは33/50、作業中8 shardの一時出力は0 bytesだった。これは観測時点でのCPUトークナイズ律速を示すが、現在処理中の論文や完了時刻までは示さない。起動済みworkerへ後からTokenizer変更を適用できないため、測定した改善はこの実行の残り処理には反映されない。

### 全件類似度監査のuint16 decode

2026-12-05、最終化処理の`np.memmap(dtype="<u2")`から`ByteBPE.decode(ids.tolist())`を呼ぶ経路を、dtype検査・NumPy上の最大ID検査の後、Tokenizerのbyte vocabularyを直接連結してUTF-8 decodeする専用関数へ置き換えた。公開Tokenizer API、候補ペアのSQL順序、近重複閾値、除外ルールは変更しない。シャード33の先頭64レコードからscreened 61論文・2,610,014 content tokensを測定し、decode単体の中央値は0.3204秒から0.1262秒（2.54倍）、decodeとword-gram fingerprint込みは0.5073秒から0.3115秒（1.63倍）だった。各復元本文のSHA-256と固定長prefix付きgram列SHA-256は全件一致した。既存近重複fixtureを旧・新実装で比較し、similarity review、監査report、manifest、packed corpus等8ファイルがbyte-for-byte一致した。測定は1 shardの先頭バッチであり、全件監査の壁時間改善率は未測定。既に起動済みの最終化PID 31968には反映されない。

### L4/T4本番contextとmicrobatchの比較

2026-12-05、Notebookが使う科学的条件のsequence length 1,024と2,048、有効batch 32,768 tokens/updateを固定し、L4/BF16とT4/FP16でmicrobatch 8/16をそれぞれ10更新測定した。実論文270本の固定train-only pilotを使い、validation/testは開いていない。全条件で44,577,280パラメータ、有限な損失・勾配を確認した。初回stepには各shapeのcompile時間を含む。

| GPU / precision | seq | microbatch | tokens/s | peak VRAM | 初回step（compile込み） |
| --- | ---: | ---: | ---: | ---: | ---: |
| L4 / BF16 | 1,024 | 8 | 77,602 | 4,320.9 MiB | 38.50 s |
| L4 / BF16 | 1,024 | 16 | 76,842 | 7,815.8 MiB | 34.26 s |
| L4 / BF16 | 2,048 | 8 | 69,672 | 7,817.1 MiB | 49.55 s |
| L4 / BF16 | 2,048 | 16 | 69,337 | 14,594.3 MiB | 0.44 s* |
| T4 / FP16 | 1,024 | 8 | 39,513 | 4,321.0 MiB | 46.61 s |
| T4 / FP16 | 1,024 | 16 | 39,652 | 7,814.5 MiB | 36.37 s |
| T4 / FP16 | 2,048 | 8 | 31,595 | 7,814.7 MiB | 54.20 s |
| T4 / FP16 | 2,048 | 16 | OOM | — | — |

*L4の2,048/microbatch 16は先行する同一shapeのcompile済みkernel cacheを再利用したため、38.50秒等の初回compile時間とは直接比較できない。L4ではmicrobatch 16でもtokens/sが約0.4–1.0%低く、VRAMは約2倍。T4でも1,024の速度差は約0.4%でVRAMは約1.8倍、2,048/microbatch 16はOOM。そこでNotebookはmicrobatch 8を採り、gradient accumulationで有効batch 32,768を維持する。

実測のstep rateを、50-shard v1から得た重複除外前train上限91,689,263,985 tokens、sequence switch 4億tokensに単純適用すると、ideal step timeはL4約15.22日、T4約33.56日。これは全コーパスの持続rateではなく、Drive転送・checkpoint・validation・test・session再接続・実際の近重複除外を含まない。Colab CLIは短い測定中、L4 sessionで一時的に2.73 compute units/hour・残高193.61 units、T4 sessionで1.32 units/hour・残高193.58 unitsを表示した。session停止後の最新残高は193.47 units。短時間のrate表示は変動するため長期請求額を保証しないが、表示rateが続けば現在残高で一巡計画を賄えない。追加購入はしていない。実際の残量・GPU割当・時間上限は変動する。

測定条件と各値は[L4 JSON](l4_production_shape_bench.json)および[T4 JSON](t4_production_shape_bench.json)に保存した。これらの短いperformance-only runは全コーパス学習の品質評価ではない。Notebookの初期sequence scheduleと有効batchは`configs/map44.json`に戻し、短い旧pilot向け512/4,096条件を本学習に流用しない。

### 論文メタデータ監査のArrow集計

数百万件の全論文メタデータに対し、split・kind・権利根拠の確認、holdout収集、漏洩検査で全17列をPython辞書化していた経路を、必要列だけのArrow集計へ変更した。一般JSON corpusの既存経路と、holdoutのpaper ID・group ID・本文SHA-256照合は維持する。行イテレータを禁止した回帰テストでrelease audit、preflight、Trainer初期化、holdout収集と漏洩検出を確認した。

固定シャード33の先頭4,096行を使う比較では、split存在確認・全paper確認・train件数の3判定が、従来実装で40.935 ms / 13.066 ms、Arrow実装で4.529 ms / 0.126 msだった。各判定の出力は一致し、空表・欠落split・null・混在kindを含む6 edge casesも一致した。この抜粋は17列を持つ実ParquetからのCPU microbenchmarkであり、起動全体や全コーパス処理の短縮率を示さない。全CPUテスト131件が通過した。GPU学習設定・学習トークン・44,577,280個のモデルパラメータは変えていない。

### 全件最終化のpack時メモリ上限

近重複候補の照合では複数シャードを行き来するため12件のmemmap LRUを維持する。照合終了後はgram/token-map cache、照合用辞書、DuckDB一時接続を解放し、シャード順のpackには1件だけ保持する別LRUを使う。権利根拠件数はpack後に新しいDuckDB接続で集計する。これにより候補判定や文書順は変えず、今後の全件最終化におけるpack中の入力memmap保持数を制限する。

16個の2 MiBマップを順に読む対照試験では、保持数を12から1へ減らすとマップの増加量が24 MiBから2 MiBになった。既存の最終化fixtureではpackと監査の内容を確認する回帰テストが通過した。これは保持メモリの上限とfixtureの正しさを示すもので、全コーパスの処理時間短縮や、稼働中の旧finalizer PID 31968への効果は測定していない。稼働中の処理は起動時に読み込んだ旧コードのまま継続する。

\n
