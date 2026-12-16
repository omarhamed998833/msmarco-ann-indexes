import argparse
import csv
import glob
import os

import pandas as pd

from common import load_config, wd, read_qrels, per_query, log


def main(cfg):
    measures = cfg["measures"]
    rows = []
    for split in cfg["splits"]:
        qrels = read_qrels(wd(cfg, "data", f"qrels_{split}.txt"))
        for path in sorted(glob.glob(wd(cfg, "runs", split, "*.run"))):
            name = os.path.basename(path)[:-4]
            pq = per_query(path, qrels, measures[split])
            for m, vals in pq.items():
                rows.append({"run": name, "split": split, "measure": m, "value": sum(vals.values()) / len(vals)})
            log("evaluated", split, name)
    eff = pd.DataFrame(rows)
    eff.to_csv(wd(cfg, "results", "effectiveness.csv"), index=False)


    e = pd.read_csv(wd(cfg, "results", "efficiency.csv"))
    r = pd.read_csv(wd(cfg, "results", "ann_recall.csv"))
    r = r[r.split == "tune"][["run", "ann_recall@10"]]
    e = e.merge(r, on="run")
    pts = []
    for target in cfg["operating_targets"]:
        for fam in ("hnsw", "ivf"):
            ok = e[(e.family == fam) & (e["ann_recall@10"] >= target)].sort_values("lat_mean_ms")
            if len(ok):
                row = ok.iloc[0]
                pts.append({"target_recall@10": target, "family": fam, "run": row["run"],
                            "lat_mean_ms": row.lat_mean_ms, "index_mb": row.index_mb,
                            "build_s": row.build_s, "ann_recall@10_tune": row["ann_recall@10"]})
    pd.DataFrame(pts).to_csv(wd(cfg, "results", "operating_points.csv"), index=False)


    keep = list(dict.fromkeys(["flat", "bm25"] + [p["run"] for p in pts]))
    main_t = eff[eff.run.isin(keep) & eff.split.isin(cfg["eval_splits"])]
    main_t = main_t.pivot_table(index="run", columns=["split", "measure"], values="value").reindex(
        [k for k in keep if k in set(main_t.run)])
    main_t.to_csv(wd(cfg, "results", "main_table.csv"))
    print(main_t.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(load_config(ap.parse_args().config))
