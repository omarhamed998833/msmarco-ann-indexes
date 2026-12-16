import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import common, run_ann, evaluate, significance, error_analysis

W = "work_smoke"
shutil.rmtree(W, ignore_errors=True)
cfg = common.load_config("configs/default.yaml")
cfg.update(workdir=W, seed=1)
cfg["index"] = {"k": 100, "latency_queries": 100, "batch_threads": 2,
                "hnsw": {"M": [16], "efConstruction": [100], "efSearch": [8, 32, 128]},
                "ivf": {"nlist": [64], "nprobe": [1, 4, 16, 64]}}
cfg["n_permutations"] = 2000
ms = ["RR(rel=1)@10", "nDCG@10", "R(rel=1)@100"]
cfg["measures"] = {s: ms for s in ["tune", "test", "dl19", "dl20"]}

rng = np.random.RandomState(1)
n, d, nq = 20000, 64, 400
centers = rng.randn(100, d).astype("float32")
docs = centers[rng.randint(0, 100, n)] + 0.7 * rng.randn(n, d).astype("float32")
ids = np.array([str(i) for i in range(n)])
np.save(common.wd(cfg, "emb", "docs.npy"), docs)
np.save(common.wd(cfg, "emb", "doc_ids.npy"), ids)
with open(common.wd(cfg, "data", "collection.tsv"), "w") as f:
    for i in range(n):
        f.write(f"{i}\tsynthetic passage {i}\n")
for s in cfg["splits"]:
    tgt = rng.choice(n, nq, replace=False)
    q = docs[tgt] + 1.2 * rng.randn(nq, d).astype("float32")
    qids = np.array([f"{s}{i}" for i in range(nq)])
    np.save(common.wd(cfg, "emb", f"q_{s}.npy"), q.astype("float32"))
    np.save(common.wd(cfg, "emb", f"q_{s}_ids.npy"), qids)
    with open(common.wd(cfg, "data", f"queries_{s}.tsv"), "w") as f:
        for i, qi in enumerate(qids):
            f.write(f"{qi}\t{['who','what','how','best'][i % 4]} synthetic query {i}\n")
    with open(common.wd(cfg, "data", f"qrels_{s}.txt"), "w") as f:
        for qi, t in zip(qids, tgt):
            f.write(f"{qi} 0 {t} 2\n")

cfg["operating_targets"] = [0.8, 0.9, 0.99]
run_ann.main(cfg)
evaluate.main(cfg)
significance.main(cfg)
error_analysis.main(cfg, "hnsw_M16_efc100_ef8", "test", 3)
print("SMOKE TEST OK")
