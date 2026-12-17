# Recall-latency trade-offs of HNSW, IVF and Flat search on MS MARCO

Course project, Topic 12 (approximate nearest-neighbour indexes), Information Retrieval.

**Research question.** On MS MARCO passage retrieval, how do HNSW, IVF and exact (flat) search trade off
ANN recall, effectiveness (MRR@10, nDCG@10, Recall@100), latency, index size and build time, when every
approximate index is matched to the same ANN-recall operating point on a held-out tune split?

**Status.** Complete. The code runs end to end, the nine files the run produced are committed in
`results/`, and the paper, the slides and the proposal are final. Every result number in the paper comes
from those files; none is hand-written.

## Deliverables

| File | What it is | Status |
|---|---|---|
| `docs/IR-Topic12-Paper.pdf` | The paper, Topic 12, 4 pages: HNSW, IVF and Flat on a 1M-passage MS MARCO subset, compared at matched ANN-recall operating points with paired tests on MS MARCO test and TREC DL 2019/2020, plus an error analysis | Final |
| `docs/IR-Topic12-Paper.tex` | LaTeX source of the paper, so later fixes are made here and the PDF rebuilt from it | Final, same version as the PDF above |
| `docs/refs.bib` | The nine references the paper cites | Final |
| `docs/IR-Topic12-ANN-Indexes-Presentation.pptx` | Editable slide deck, 15 slides: research question, prior work, method, setup, and the results slides filled from `results/` | Final |
| `docs/IR-Topic12-ANN-Indexes-Presentation.pdf` | The same deck exported to PDF, for quick viewing | Final, same version as the `.pptx` |
| `docs/IR-Proposal-Topic12-Final.pdf` | Course project proposal, Topic 12, 2 pages, 16 December 2026: research question, hypotheses, data and splits, and the work split across the six members | Final, with the work split that matches the paper |
| `docs/IR-Proposal-Topic12-Final.tex` | LaTeX source of that proposal, so later fixes are made here and the PDF rebuilt from it | Final, same version as the PDF above |
| `results/` | The nine files the run produced: main table, effectiveness grid, efficiency, ANN recall, matched operating points, significance, error breakdown, error examples, tuned BM25 parameters | The evidence behind every number in the paper |
| `paper_main.tex`, `refs.bib` | The paper source and its bibliography at the repository root, so the paper builds from a plain checkout | Final |

## Repository layout

| Path | What it is |
|---|---|
| `configs/default.yaml` | every dataset size, grid, metric and seed used by the pipeline |
| `run_all.sh` | runs the seven pipeline steps in order |
| `src/prepare_data.py` | MS MARCO splits, qrels, collection subset |
| `src/encode.py` | TAS-B query and passage embeddings |
| `src/bm25.py` | BM25 baseline with a k1/b grid tuned on tune |
| `src/run_ann.py` | FAISS Flat / HNSW / IVF builds, searches, latency and ANN recall |
| `src/evaluate.py` | ir_measures effectiveness, matched operating points, main table |
| `src/significance.py` | paired t-test and randomisation test against flat |
| `src/error_analysis.py` | error breakdown by query type and length, worst-query examples |
| `src/smoke_test.py` | runs the whole ANN→evaluate→significance→error chain on synthetic vectors |
| `paper_main.tex`, `refs.bib` | the paper and its bibliography, built from `results/` |
| `acl.sty`, `acl_natbib.bst` | the ACL style files, vendored from [acl-org/acl-style-files](https://github.com/acl-org/acl-style-files) so the paper builds without a TeX Live `acl` package |
| `work/` | written by a run, git-ignored: `work/data`, `work/emb`, `work/runs`, `work/tmp`, `work/bm25_corpus`, `work/bm25_index`, `work/results` |
| `results/` | the nine result files of the run behind the paper, committed exactly as the run wrote them |

## Requirements

- Python 3.10+ and `pip install -r requirements.txt` (pins numpy 2.5.3, scipy 1.18.1, faiss-cpu 1.16.1,
  ir_measures 0.4.3, ir_datasets 0.6.3, PyYAML 6.0.3; `pandas`, `sentence-transformers`, `torch` and
  `pyserini` are unpinned).
- **Java 21 is required by Pyserini for BM25.** It is not installed by default on Colab; install it before
  running anything:
  ```bash
  apt-get update && apt-get install -y openjdk-21-jdk      # add sudo on a normal machine
  export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
  ```
  Without it `src/bm25.py` fails at the indexing step.
- **A GPU is needed for encoding.** `src/encode.py` runs a TAS-B bi-encoder over the whole passage subset;
  on CPU this is the slowest part of the pipeline by a wide margin. Colab's free GPU is enough for the
  default 1M-passage subset.
- Disk and RAM: `ir_datasets` downloads MS MARCO passage (~3 GB of text). The default run encodes 1M
  passages (768-d TAS-B vectors) and builds several FAISS indexes. Set `dataset.max_docs: null` for the
  full 8.8M collection only if you have hours of build time and ~30 GB of RAM for HNSW.

## Run

```bash
pip install -r requirements.txt
bash run_all.sh                       # or: bash run_all.sh configs/default.yaml
```

Everything is written under `work/` (`work/data`, `work/emb`, `work/runs`, `work/tmp`, `work/bm25_corpus`,
`work/bm25_index`, `work/results`). Seeds are fixed in `configs/default.yaml` (`seed: 13`).

`work/results/` after a full run:

| File | Contents |
|---|---|
| `bm25_params.txt` | chosen k1/b and its tune score |
| `efficiency.csv` | build time, index size, mean/p95 latency, QPS per index configuration |
| `ann_recall.csv` | ANN recall@10 and @100 of every configuration against flat, per split |
| `effectiveness.csv` | every measure for every run on every split |
| `operating_points.csv` | the matched HNSW/IVF configurations at ANN recall 0.90 / 0.95 / 0.99 |
| `main_table.csv` | flat, BM25 and the matched operating points on test, DL19 and DL20 |
| `significance.csv` | paired t-test and randomisation p-values against flat, with the number of comparisons |
| `error_by_type.csv` | per query-type and query-length breakdown for one ANN system |
| `error_examples.md` | the queries where that system loses the most against flat, with passages |

The nine files from the run behind the paper are committed unchanged in `results/` at the repository root.

## Check the code without downloading anything

```bash
python src/smoke_test.py              # synthetic 20k x 64 vectors; prints SMOKE TEST OK
```

The smoke test writes to `work_smoke/`, not `work/`, and its numbers mean nothing: it only shows the
index → evaluate → significance → error-analysis chain runs.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `src/prepare_data.py` | loads MS MARCO `dev/small`, keeps judged queries only, shuffles with the config seed and splits them into **tune** (`dataset.n_tune_queries`, default 1000) and **test** (the rest); adds TREC DL 2019 and DL 2020 as extra test sets; writes queries and qrels to `work/data`. With `dataset.max_docs` set it writes a collection subset that keeps every judged passage of every split plus random others up to the limit |
| 2 | `src/encode.py` | encodes all queries and the passage subset with `sentence-transformers/msmarco-distilbert-base-tas-b` (max sequence length 256, batch 128, `normalize: false`, so the inner-product indexes below score raw dot products) |
| 3 | `src/bm25.py` | BM25 over the same passages: builds a Lucene index with `pyserini.index.lucene` when `dataset.max_docs` is set, otherwise uses the prebuilt `msmarco-v1-passage` index; grid-searches k1 × b **on tune only**, picks the best by `RR(rel=1)@10`, then runs all splits |
| 4 | `src/run_ann.py` | FAISS Flat, HNSW (M, efConstruction, efSearch) and IVF (nlist, nprobe) from the config grids; per configuration: build time, index size on disk, single-thread mean and p95 latency over `index.latency_queries` tune queries, batched QPS, and ANN recall@10/@100 as top-k overlap with flat |
| 5 | `src/evaluate.py` | `ir_measures` computes every metric in the config's `measures` block; then picks, per family and per target in `operating_targets`, the lowest-latency configuration whose **tune** ANN recall@10 reaches the target; builds `main_table.csv` from those points plus flat and BM25 |
| 6 | `src/significance.py` | for every measure on test/DL19/DL20, compares each system with flat using a paired t-test and a sign-randomisation test (`n_permutations`, default 10,000); writes raw p-values and the number of comparisons |
| 7 | `src/error_analysis.py` | for the lowest-recall operating point by default (`--system` and `--split` override it), groups per-query RR@10 by question type and query length and writes the largest losses with the relevant, flat top-1 and system top-1 passages |

## Rules the code enforces

1. Nothing is tuned on `test`, `dl19` or `dl20`: BM25 k1/b and the ANN operating points are chosen on tune
   only.
2. Latency is measured single-threaded, one query at a time, after warm-up; QPS is measured batched with
   `index.batch_threads` threads. Report the hardware (CPU, threads, RAM) with the numbers.
3. ANN recall is always measured against the flat index built from the same embeddings.
4. Before trusting the numbers, compare flat and BM25 on MS MARCO dev and DL19/DL20 with the published
   numbers for the same model and data (model card, Pyserini reproduction pages) and explain any gap.

## Metrics

All metrics come from `ir_measures` (no hand-written metric code). MS MARCO dev uses binary labels;
DL19/DL20 use `rel=2` as relevant for MRR and Recall. See `measures` in `configs/default.yaml`.

## What is not committed

`work/`, `data/`, `emb/`, `runs/`, `*.npy`, `*.faiss` and model caches are git-ignored: the repository
holds no downloaded data, no embeddings and no indexes. The one exception is `results/`, the nine small
text files the run produced and every number in the paper is taken from. `bash run_all.sh` regenerates all
of them.
