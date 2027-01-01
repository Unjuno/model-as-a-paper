# Full paper-text corpus audit (research run)

Status: **local corpus verification passed; full GPU training and final scientific evaluation are not complete.**

## Scope and identity

- Dataset: `secemp9/arxiv-complete`, configuration `paper_text`, upstream revision `cee894837962fede5612cccf2a4c7cacf49b4c3a`.
- Scope: the `paper_text/` source prefix only. The accepted corpus contains paper records; PDFs and supplementary/source archives were not used as training inputs.
- Source inventory: 2,856,227 rows / paper IDs. The screened corpus has 2,739,584 papers. There are 12,152 token blocks, 101,432,442,819 stored tokens, and 202,864,885,638 token bytes.
- Token-block manifest SHA-256: `e4874dcff84ce1bd6830cf93561ac6970c9f61060c48a21db1a6ec1d4b0fd697`.
- Unique paper split counts: train 2,465,865; validation 136,767; test 136,952. Token targets after the loader's one separator per paper: train 91,289,511,599; validation 5,085,728,374; test 5,054,463,262.
- The local full verifier previously rehashed all 12,152 declared blocks and checked records, tokenizer, audit, split-group isolation, and exact duplicate bodies: zero missing/size-mismatched blocks, zero split-group leaks, and zero exact duplicate bodies. This report records that completed verification; it does not represent a new hash pass.
- Similarity review: 726,035 pairs checked; 80,441 near-duplicate matches flagged. Quarantine/review counts are recorded in the private run ledger; flagged matches are not equivalent to confirmed duplicates.

## License and revision metadata

- Audit basis counts: 657,912 papers with an explicit license marker; 2,081,672 classified as statutory-exception candidates for separate review. This is a dataset annotation, not a legal determination that every item is available for any use.
- Use of the latter group requires a case-specific assessment under the intended Japanese research use and applicable restrictions. No legal conclusion is made here.
- All 2,739,584 assembled records have a null version field. One row per paper ID does not establish that the selected content is the latest revision or that revisions were never mixed upstream. Revision purity is therefore **unverified**.
- LaTeX body text/markup is retained by the paper-text extraction path; this audit does not assert semantic correctness of every extracted body.

## Training and evaluation evidence

- Model-specific parameter count: 44,577,280.
- A historical T4 pilot trained on 216 papers for 10,000,000 tokens (2,442 steps), with finite logged losses, median 5,473.6 tokens/s and 1,213 MiB peak CUDA memory. Its test evaluation covered only 32 of 913 windows; generated continuation was incoherent. This is pilot evidence only.
- A separate historical L4 short benchmark ran 20 updates at sequence length 512 / 4,096 update tokens, evaluated all 2,935 validation windows, and did not use test. Its configuration is not comparable to the T4 production-shape profile and is not a full training run.
- No full-corpus GPU training, full-corpus initial-vs-trained comparison, complete test evaluation, or successful full-corpus generation assessment has been performed. No A100 allocation or measurements are claimed.
- Full-corpus GPU training must consume the train split only; validation and test remain held out. Training is not complete until fixed-condition initial/final validation and test losses plus section-conditioned continuation quality/repetition are recorded.

## Persistence and execution status

- The canonical verified corpus currently resides on local temporary storage. The connected Drive currently contains only 14 of 50 per-shard partition folders; it does not yet contain a complete persisted training corpus.
- Existing checkpoint snapshots are from earlier pilot work and are not a checkpoint for full-corpus training.
- Per user instruction, model weights and generated samples are private research artifacts and are not included in this public repository report.

## Reproducibility checks

- CPU test suite on the current tree: **133 passed, 1 skipped** (optional `huggingface_hub` dependency unavailable), completed 2026-12-07.
- The prior Colab full-block audit reached block-hash and aggregate assertions but failed while serializing its report due to an incorrect `manifest['revision']` lookup. The accepted full-verification status above is based on the separate local verifier, not that incomplete Colab report.
