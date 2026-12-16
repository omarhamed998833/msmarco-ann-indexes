import argparse
import random

import ir_datasets

from common import load_config, set_seed, wd, log


def dump_qrels(path, qrels):
    with open(path, "w") as f:
        for q in qrels:
            f.write(f"{q.query_id} 0 {q.doc_id} {q.relevance}\n")


def dump_queries(path, queries):
    with open(path, "w", encoding="utf-8") as f:
        for qid, text in queries:
            f.write(f"{qid}\t{text.replace(chr(9), ' ').replace(chr(10), ' ')}\n")


def main(cfg):
    set_seed(cfg["seed"])
    ds_cfg = cfg["dataset"]

    dev = ir_datasets.load("msmarco-passage/dev/small")
    dev_q = [(q.query_id, q.text) for q in dev.queries_iter()]
    dev_qrels = list(dev.qrels_iter())
    judged = {q.query_id for q in dev_qrels}
    dev_q = [x for x in dev_q if x[0] in judged]
    rng = random.Random(cfg["seed"])
    rng.shuffle(dev_q)
    n_tune = ds_cfg["n_tune_queries"]
    splits = {"tune": dev_q[:n_tune], "test": dev_q[n_tune:]}
    for name, ds_id in [("dl19", "msmarco-passage/trec-dl-2019/judged"),
                        ("dl20", "msmarco-passage/trec-dl-2020/judged")]:
        d = ir_datasets.load(ds_id)
        splits[name] = [(q.query_id, q.text) for q in d.queries_iter()]
        dump_qrels(wd(cfg, "data", f"qrels_{name}.txt"), d.qrels_iter())
    for name in ("tune", "test"):
        ids = {x[0] for x in splits[name]}
        dump_qrels(wd(cfg, "data", f"qrels_{name}.txt"), [q for q in dev_qrels if q.query_id in ids])
    for name, qs in splits.items():
        dump_queries(wd(cfg, "data", f"queries_{name}.tsv"), qs)
        log(name, len(qs), "queries")


    max_docs = ds_cfg.get("max_docs")
    keep = None
    if max_docs:
        must = set()
        for name in splits:
            for line in open(wd(cfg, "data", f"qrels_{name}.txt")):
                must.add(line.split()[2])
        coll = ir_datasets.load("msmarco-passage")
        ids = [d.doc_id for d in coll.docs_iter()]
        others = [i for i in ids if i not in must]
        rng.shuffle(others)
        keep = must | set(others[: max(0, max_docs - len(must))])
        log("subset:", len(keep), "of", len(ids), "passages")
    coll = ir_datasets.load("msmarco-passage")
    with open(wd(cfg, "data", "collection.tsv"), "w", encoding="utf-8") as f:
        for d in coll.docs_iter():
            if keep is None or d.doc_id in keep:
                f.write(f"{d.doc_id}\t{d.text.replace(chr(9), ' ').replace(chr(10), ' ')}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(load_config(ap.parse_args().config))
