import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import load_config, wd, read_qrels, per_query


def randomisation_pvalue(diff, n_perm, rng):
    obs = abs(diff.mean())
    if np.allclose(diff, 0):
        return 1.0
    signs = rng.choice([-1, 1], size=(n_perm, len(diff)))
    perm = np.abs((signs * diff).mean(axis=1))
    return float((np.sum(perm >= obs) + 1) / (n_perm + 1))


def main(cfg):
    rng = np.random.RandomState(cfg["seed"])
    pts = pd.read_csv(wd(cfg, "results", "operating_points.csv"))
    others = [o for o in ["bm25"] + sorted(set(pts.run))
              if os.path.exists(wd(cfg, "runs", cfg["eval_splits"][0], f"{o}.run"))]
    n_comp = len(others) * len(cfg["eval_splits"]) * len(cfg["measures"][cfg["eval_splits"][0]])
    rows = []
    for split in cfg["eval_splits"]:
        qrels = read_qrels(wd(cfg, "data", f"qrels_{split}.txt"))
        ms = cfg["measures"][split]
        base = per_query(wd(cfg, "runs", split, "flat.run"), qrels, ms)
        for o in others:
            cur = per_query(wd(cfg, "runs", split, f"{o}.run"), qrels, ms)
            for m in ms:
                qs = sorted(base[m])
                a = np.array([base[m][q] for q in qs])
                b = np.array([cur[m][q] for q in qs])
                t = stats.ttest_rel(b, a)
                rows.append({"split": split, "system": o, "reference": "flat", "measure": m,
                             "mean_system": b.mean(), "mean_flat": a.mean(), "delta": (b - a).mean(),
                             "p_ttest": t.pvalue,
                             "p_randomisation": randomisation_pvalue(b - a, cfg["n_permutations"], rng),
                             "n_queries": len(qs), "n_comparisons": n_comp})
    out = pd.DataFrame(rows)
    out.to_csv(wd(cfg, "results", "significance.csv"), index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(load_config(ap.parse_args().config))
