import argparse
import csv
import itertools
import os
import time

import faiss
import numpy as np

from common import load_config, set_seed, wd, write_run, log


def build(kind, d, xb, params, seed):
    t0 = time.perf_counter()
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
        index.add(xb)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, params["M"], faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = params["efConstruction"]
        index.add(xb)
    elif kind == "ivf":
        quant = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quant, d, params["nlist"], faiss.METRIC_INNER_PRODUCT)
        rng = np.random.RandomState(seed)
        n_train = min(len(xb), max(params["nlist"] * 50, 100_000))
        index.train(xb[rng.choice(len(xb), n_train, replace=False)])
        index.add(xb)
    else:
        raise ValueError(kind)
    return index, time.perf_counter() - t0


def index_size_mb(index, tmp):
    faiss.write_index(index, tmp)
    s = os.path.getsize(tmp) / 1e6
    os.remove(tmp)
    return s


def set_search_param(kind, index, p):
    if kind == "hnsw":
        index.hnsw.efSearch = p["efSearch"]
    elif kind == "ivf":
        index.nprobe = p["nprobe"]


def latency(index, xq, n, k, batch_threads):
    xq = xq[:n]
    faiss.omp_set_num_threads(1)
    for i in range(min(20, len(xq))):
        index.search(xq[i:i + 1], k)
    times = []
    for i in range(len(xq)):
        t = time.perf_counter()
        index.search(xq[i:i + 1], k)
        times.append((time.perf_counter() - t) * 1000)
    faiss.omp_set_num_threads(batch_threads)
    t = time.perf_counter()
    index.search(xq, k)
    qps = len(xq) / (time.perf_counter() - t)
    return float(np.mean(times)), float(np.percentile(times, 95)), qps


def overlap(I, I_ref, cut):
    return float(np.mean([len(set(a[:cut]) & set(b[:cut])) / cut for a, b in zip(I, I_ref)]))


def configs(cfg):

    ic = cfg["index"]
    yield "flat", {}, [{}]
    h = ic["hnsw"]
    for M, efc in itertools.product(h["M"], h["efConstruction"]):
        yield "hnsw", {"M": M, "efConstruction": efc}, [{"efSearch": e} for e in h["efSearch"]]
    v = ic["ivf"]
    for nlist in v["nlist"]:
        yield "ivf", {"nlist": nlist}, [{"nprobe": n} for n in v["nprobe"] if n <= nlist]


def name_of(kind, ip, sp):
    if kind == "flat":
        return "flat"
    if kind == "hnsw":
        return f"hnsw_M{ip['M']}_efc{ip['efConstruction']}_ef{sp['efSearch']}"
    return f"ivf_nl{ip['nlist']}_np{sp['nprobe']}"


def main(cfg):
    set_seed(cfg["seed"])
    ic = cfg["index"]
    k = ic["k"]
    xb = np.load(wd(cfg, "emb", "docs.npy")).astype("float32")
    doc_ids = np.load(wd(cfg, "emb", "doc_ids.npy"), allow_pickle=True)
    d = xb.shape[1]
    Q = {s: (np.load(wd(cfg, "emb", f"q_{s}.npy")).astype("float32"),
             np.load(wd(cfg, "emb", f"q_{s}_ids.npy"), allow_pickle=True)) for s in cfg["splits"]}
    faiss.omp_set_num_threads(ic["batch_threads"])
    ref = {}
    eff_rows, rec_rows = [], []
    for kind, ip, sps in configs(cfg):
        log("building", kind, ip)
        index, build_s = build(kind, d, xb, ip, cfg["seed"])
        size = index_size_mb(index, wd(cfg, "tmp", "idx.faiss"))
        for sp in sps:
            set_search_param(kind, index, sp)
            name = name_of(kind, ip, sp)
            faiss.omp_set_num_threads(ic["batch_threads"])
            for split, (xq, qids) in Q.items():
                D, I = index.search(xq, k)
                if kind == "flat":
                    ref[split] = I
                write_run(wd(cfg, "runs", split, f"{name}.run"), qids, doc_ids[I], D, name)
                rec_rows.append({"run": name, "split": split,
                                 "ann_recall@10": overlap(I, ref[split], 10),
                                 f"ann_recall@{k}": overlap(I, ref[split], k)})
            lm, lp95, qps = latency(index, Q["tune"][0], ic["latency_queries"], k, ic["batch_threads"])
            eff_rows.append({"run": name, "family": kind, **{f"idx_{a}": b for a, b in ip.items()},
                             **{f"search_{a}": b for a, b in sp.items()},
                             "build_s": round(build_s, 2), "index_mb": round(size, 1),
                             "lat_mean_ms": round(lm, 3), "lat_p95_ms": round(lp95, 3), "qps": round(qps, 1)})
            log(f"  {name}: {lm:.2f} ms/query, {qps:.0f} QPS")
        del index
    for fn, rows in (("efficiency.csv", eff_rows), ("ann_recall.csv", rec_rows)):
        keys = sorted({k_ for r in rows for k_ in r}, key=lambda x: (x != "run", x))
        with open(wd(cfg, "results", fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(load_config(ap.parse_args().config))
