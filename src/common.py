import os
import random
import sys

import numpy as np
import yaml


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = path
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def wd(cfg, *parts):

    p = os.path.join(cfg["workdir"], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def write_run(path, qids, doc_ids, scores, name):

    with open(path, "w") as f:
        for qi, qid in enumerate(qids):
            for r in range(doc_ids.shape[1]):
                f.write(f"{qid} Q0 {doc_ids[qi, r]} {r + 1} {scores[qi, r]:.6f} {name}\n")


def read_tsv(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            a, _, b = line.rstrip("\n").partition("\t")
            out[a] = b
    return out


def read_qrels(path):
    import ir_measures
    return list(ir_measures.read_trec_qrels(path))


def read_run(path):
    import ir_measures
    return list(ir_measures.read_trec_run(path))


def per_query(run_path, qrels, measures):

    import ir_measures
    ms = [ir_measures.parse_measure(m) for m in measures]
    run = read_run(run_path)
    orig = {str(pm): m for pm, m in zip(ms, measures)}
    out = {m: {} for m in measures}
    for metric in ir_measures.iter_calc(ms, qrels, run):
        out[orig[str(metric.measure)]][metric.query_id] = metric.value

    qids = {q.query_id for q in qrels}
    for m in out:
        for q in qids:
            out[m].setdefault(q, 0.0)
    return out


def log(*a):
    print(*a, file=sys.stderr, flush=True)
