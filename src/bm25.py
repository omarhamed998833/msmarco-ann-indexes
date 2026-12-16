import argparse
import itertools
import os
import subprocess
import sys

from common import load_config, set_seed, wd, read_qrels, read_tsv, per_query, write_run, log


def get_searcher(cfg):
    from pyserini.search.lucene import LuceneSearcher
    if cfg["dataset"].get("max_docs"):
        idx = wd(cfg, "bm25_index", "x")[:-1]
        if not os.path.exists(os.path.join(idx, "segments_1")) and not os.listdir(idx):
            jsonl = wd(cfg, "bm25_corpus", "docs.jsonl")
            import json
            with open(jsonl, "w", encoding="utf-8") as f:
                for line in open(wd(cfg, "data", "collection.tsv"), encoding="utf-8"):
                    a, _, b = line.rstrip("\n").partition("\t")
                    f.write(json.dumps({"id": a, "contents": b}) + "\n")
            subprocess.check_call([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection",
                                   "--input", os.path.dirname(jsonl), "--index", idx, "--generator", "DefaultLuceneDocumentGenerator",
                                   "--threads", "2", "--storePositions", "--storeDocvectors", "--storeRaw"])
        return LuceneSearcher(idx)
    return LuceneSearcher.from_prebuilt_index("msmarco-v1-passage")


def search(searcher, queries, k1, b, k):
    searcher.set_bm25(k1, b)
    qids = list(queries)
    hits = searcher.batch_search([queries[q] for q in qids], qids, k=k, threads=2)
    import numpy as np
    ids = np.array([[h.docid for h in hits[q]] for q in qids], dtype=object)
    sc = np.array([[h.score for h in hits[q]] for q in qids])
    return qids, ids, sc


def main(cfg):
    set_seed(cfg["seed"])
    bm = cfg["bm25"]
    searcher = get_searcher(cfg)
    k = cfg["index"]["k"]
    tune_q = read_tsv(wd(cfg, "data", "queries_tune.tsv"))
    tune_qrels = read_qrels(wd(cfg, "data", "qrels_tune.txt"))
    metric = bm["tune_measure"]
    best, best_val = None, -1
    for k1, b in itertools.product(bm["k1_grid"], bm["b_grid"]):
        qids, ids, sc = search(searcher, tune_q, k1, b, k)
        p = wd(cfg, "tmp", "bm25_tune.run")
        write_run(p, qids, ids, sc, "bm25")
        pq = per_query(p, tune_qrels, [metric])[metric]
        val = sum(pq.values()) / len(pq)
        log(f"k1={k1} b={b} {metric}={val:.4f}")
        if val > best_val:
            best, best_val = (k1, b), val
    log("best (tune only):", best, best_val)
    with open(wd(cfg, "results", "bm25_params.txt"), "w") as f:
        f.write(f"k1={best[0]} b={best[1]} tuned_on=tune {metric}={best_val:.4f}\n")
    for split in cfg["splits"]:
        qs = read_tsv(wd(cfg, "data", f"queries_{split}.tsv"))
        qids, ids, sc = search(searcher, qs, best[0], best[1], k)
        write_run(wd(cfg, "runs", split, "bm25.run"), qids, ids, sc, "bm25")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(load_config(ap.parse_args().config))
