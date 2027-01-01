# Google Colab ProでMAP-44Mを学習する

## 最初の実行

1. [作業ブランチのNotebookを開く](https://colab.research.google.com/github/Unjuno/model-as-a-paper/blob/feat/trainable-map44m/notebooks/train_colab.ipynb)。右上で研究用アカウントを確認し、ランタイムのタイプを変更する。A100を優先し、G4かL4も利用できる。CPUとT4では最初のセルで停止する。GPU接続中は学習前でも計算ユニットを消費し得る。
2. 先頭から実行する。GPU名、VRAM、CUDA、PyTorchとネイティブBF16の有無を表示し、ソースを指定のGitコミットに固定する。Notebookの固定先が古い場合は再読み込みする。古いPythonモジュールがロードされた場合はセッションを再起動する。
3. Drive接続を承認する。一時領域は `/content`、保存先は非公開の `MyDrive/MAP44M/paper-text-cee89483`。重み、生成本文、評価本文、根拠ファイルを共有リンクやPRに載せない。
4. 50シャードにわたる小規模データを監査する。モデルは44,577,280パラメータ。10回更新してDriveへ保存し、新しい一時ディレクトリに復元して通算20回まで更新する。初期重みとの差、AdamWの更新数、処理済みトークン数、損失・勾配の有限性とVRAMを検査する。同じGPU・PyTorch・設定で完了済みなら `session_updates` は0となり、今回の速度は空欄になる。
5. 本学習セルは独立した初期重みを使う。旧216本の試験・動作確認の重みは保持する。既定の上限は採用train内で各論文の先頭記号を除く全予測位置を1巡した数。Driveへの確定後に停止し、同条件で続けられる。Colabの割当状況や利用枠により複数セッションを要する。

## 既存セッションと計算ユニットの確認

ブラウザーだけで実行できる。別のNotebookも使っている場合は、接続前に「ランタイム」から「セッションの管理」を開く。既に公式Colab CLIで同じGoogleアカウントのADC認証を済ませていれば、WSLのUbuntu側でも次の2行で確認できる。いずれも新しいVMを起動しない。

```bash
colab --auth=adc sessions
colab --auth=adc usage
```

`sessions` はアカウントの割り当て、`usage` は残量と消費速度を表示する。`status` はそのCLIが追跡するセッションの表示に限られる。実際に `status` が空でも `sessions` でGPUが1件見つかった。詳細は[公式CLIのセッション管理](https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md)を参照。

「Too many sessions」が出た場合はほかの処理の完了を待つ。用途不明のセッションを一括終了したり、ロックを解除したりしない。残り時間は残量を時間あたりの消費量で割って見積もり、保存・評価・切断にかかる分を差し引く。今回の実行時間だけを短くする場合は、設定セルの `MAX_RUNTIME_SECONDS` を秒単位で指定し、`MAX_TRAIN_TOKENS` は維持する。実行時間の上限は学習ループに適用される。Drive同期や最終評価を含む料金上限にはならない。保存確認後は自分のランタイムを切断して削除する。[利用制限とGPUの割り当ては変動する](https://research.google.com/colaboratory/faq.html)。

## 対象データと事前準備

`secemp9/arxiv-complete` の `cee894837962fede5612cccf2a4c7cacf49b4c3a` に固定し、対象は `paper_text` のみ。元のTeXソースやPDFを取得せず、本文中のLaTeX構造を保持する。全件の監査と採用判定を分け、確認済みの明示ライセンスと論文別の根拠を使用する。arXivへの配布許諾や法定例外の候補だけでは採用しない。版情報の欠落、完全一致と類似判定の限界は[監査記録](PAPER_TRAINING_PLAN.md)を参照。

初回に索引から準備する場合、原版の圧縮50シャード、生成するトークン区画と最終ブロック、保存世代に相応の時間と空き容量が必要になる。中断時は受領記録とSHA-256が一致する区画を再利用する。先に全件を監査済みなら、次の方法で既存の本文審査済みデータから再トークン化せずに作成できる。

```bash
# SOURCE は body-screen-v2 の確定ディレクトリ。SHA は検証済みの manifest.json の SHA-256。
python -m scripts.authorized_release --source "$SOURCE" --expected-manifest "$SHA" --target prepared-smoke-v1 --pilot
python -m scripts.authorized_release --source "$SOURCE" --expected-manifest "$SHA" --target prepared-pretraining-v1
```

上記2ディレクトリを保存先の直下に置く。各 `blocks/`、`records.parquet`、`tokenizer.json`、`research_audit.json` を検証してから最後に `manifest.json` を確定する。アップロード途中のディレクトリを検出すると停止する。追加の論文別の許諾や適用根拠を審査済みなら、`EVIDENCE` に非公開のJSONLパスを指定する。保存先は根拠ファイルのハッシュごとに分かれる。Tokenizerは旧trainのみから得たものを固定し、旧評価論文を新trainに含めない。

## 設定の区別

| 設定 | 学習への影響 |
| --- | --- |
| データ、Tokenizer、文脈長、学習率とスケジュール、精度、有効バッチ | 変更すると実験条件が変わる。既定は1,024から4億トークン後に2,048、32,768予測位置/更新、最大学習率0.0006 |
| `MAX_TRAIN_TOKENS` | 既定は1巡。短い実験を別に作る場合に設定する。上限に連動してウォームアップとクールダウンが変わるため別runになる |
| microbatch・勾配累積 | 有効バッチを維持すれば主にメモリと速度に影響する。端数窓を保持して正確に目標数で更新するため、実際の分割回数は変動する。数値丸めの差はあり得る |
| `torch.compile` | 実行方法。BF16・PyTorch 2.14.1+cu130で実測したL4とA100-SXM4-40GBの本学習で有効。A100の短い動作確認は初回コンパイルを省く |
| 保存・評価間隔、実行時間 | 観測と運転に関わる。保存ステップ、秒数、評価ステップは設定に記録する。Drive転送間隔とセッション時間は実行時に変更可能。既定のセッション上限は10時間。処理中の更新や保存の終了を待つ |

## 保存、切断、再開

本学習用の `MAIN_MICROBATCH` と `MAIN_COMPILE_MODEL` はスモークの設定と独立に変更できる。上記A100では本学習のmicrobatchを16、名目上の累積回数を文脈長1,024で2、2,048で1とする。最初のセルに表示されたGPU名と、利用可能な計算ユニットを確認する。運転時間だけを短くする場合は `MAX_RUNTIME_SECONDS` を調整し、学習の目標量は維持する。データ準備や最終の全評価はこの制限に含まれない。VMを手放す前にDrive側で確定した世代を確認する。

スナップショットには重み、AdamW、学習率の設定と処理量、Python・Torch・CUDAの乱数、samplerと読取位置、FP16 scaler、データ識別情報、設定とログを含める。学習率は保存済みのスケジュールと処理量から決定的に復元する。SHA-256とメタデータの照合後に一時ディレクトリを確定し、最後に `committed.json` を置き換える。初期・最新・直前の確定世代を保持する。Driveの同期には遅延があり得るので、終了時は最後の保存結果を確認する。

再接続は同じアカウントで上から実行する。強制切断でロックが残るときは、古いVMが終了し、同じrunの学習がほかにないことを確認してから、Driveセルの `RECOVER_STALE_SMOKE_LOCK` または `RECOVER_STALE_TRAIN_LOCK` を該当する方だけ一度有効にする。旧セッションの書込権限は再確認される。別VMで同じrunを同時に起動しない。Driveマウントは分散ロックサービスの整合性を保証しない。

最新世代だけが欠損・破損した場合は、まずDriveの同期を待ち、ほかのセッションが書き込んでいないことを確認する。すでに保存記録があるのに `committed.json` がない場合、学習器は初期化を拒否する。同期後も直らず、直前の世代からやり直す場合だけ、Driveセルの `ROLL_BACK_DAMAGED_TRAINING`（試験は `ROLL_BACK_DAMAGED_SMOKE`）を一度有効にする。正常な最新世代は巻き戻せない。直前に確定した `previous-committed.json` と重み、ログ、設定、Tokenizer、分割の検査が通った場合のみ復旧する。ポインタが破損していれば退避し、復元したトークン数を表示する。直前の世代以降の更新は再計算が必要になる。旧形式などで復元候補がなければ停止する。

## 評価

観測は各節目に達する最初の完全な更新で行い、1巡の末尾だけ端数の更新を許す。観測した重みは `milestone-<処理済みトークン数>.json` で保持する。定期保存用の世代は別に管理する。個別の観測点を調べる場合は `restore(DRIVE_RUN, WORK/'inspection', pointer_name='milestone-10027008.json')` のように実在する名前を指定する。初期重みの比較と同じ検証窓を使い、損失低下と空白・反復の有無を併記する。

1,000万、5,000万、1億、以降5億トークンごととセッション終了時に、要旨・導入・方法・考察の続きを生成する。途中の検証は固定した標本で行う。設定した終点で初期状態と学習後の全validation・全testを比較する。testは学習条件や重みの選択に使わない。全検証損失とBPBの低下、空出力の有無、節と温度別の4-gram反復率中央値が0.50未満かを記録する。自動判定を通過しても文章の一貫性や科学的正確性は別途確認が必要。非公開Driveの `continuations-*.json` と `paired-validation-*.json` を読む。

## A100での速度と再開の追加計測

[実測条件と結果](PAPER_TRAINING_PLAN.md)を参照。Notebookの20更新の検証直後、本学習用に設定を変更する前に、必要なら次のコードを別セルで実行できる。複数の実更新とコンパイルが発生するため、通常の学習開始や再開には不要。出力は集計値のみで、訓練済みの保存先は変更しない。

```python
from scripts.benchmark_colab import calibrate, compare_smoke
print(compare_smoke(cfg, PILOT, smoke_run, microbatch=MICROBATCH, compile_model=COMPILE_MODEL))
measurements = calibrate(cfg, PILOT, output=STORE/'qualification-timing.json', steps=8)
steady = calibrate(cfg, PILOT, output=STORE/'qualification-steady.json', steps=80, microbatches=(16,))
```

`wall_tps` は準備更新を除いた測定区間の速度、`including_warmup_tps` は準備更新を含む速度。どちらもDriveへのチェックポイント保存を含まない。本学習の実効速度は `tokens_per_second_with_drive` で別に確認する。

## 認証済みWSLのColab CLI

ブラウザで同じrunを開始済みなら新しいVMを確保しない。CLIでは認証先と利用枠を確認してから、セッション名を固定する。認証コードをノートブックやチャットに記録しない。

```bash
colab --auth=adc sessions
colab --auth=adc usage
export COLAB_CLI_REQUEST_TIMEOUT=60 REQUEST_TIMEOUT=60
colab --auth=adc new -s map44m-paper --gpu A100
colab --auth=adc url -s map44m-paper
```

Drive連携が対話を要求する場合は、表示されたURLで同じVMへ接続して `from google.colab import drive` と `drive.mount('/content/drive')` を実行する。ノートブックをCLIで実行する場合は出力が付いてもGitに入らない作業コピーを使う。Driveの復元と保存を確認してから、この実験のセッションだけを停止する。

```bash
cp notebooks/train_colab.ipynb /tmp/map44m_train.ipynb
colab --auth=adc exec -s map44m-paper --timeout 0 -f /tmp/map44m_train.ipynb
colab --auth=adc stop -s map44m-paper
colab --auth=adc usage
```
