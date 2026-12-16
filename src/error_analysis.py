import argparse

import pandas as pd

from common import load_config, wd, read_qrels, read_tsv, per_query, read_run


def qtype(text):
    w = text.lower().split()[0] if text.split() else ""
    return w if w in {"who", "what", "when", "where", "why", "how", "which", "is", "can", "does"} else "other"


def lbucket(text):
    n = len(text.split())
    return "1-4 words" if n <= 4 else "5-7 words" if n <= 7 else "8+ words"


def top1(run_path):
    best = {}
    for r in read_run(run_path):
        if r.query_id not in best or r.score > best[r.query_id][1]:
            best[r.query_id] = (r.doc_id, r.score)
    return {q: d for q, (d, _) in best.items()}


def main(cfg, system, split, n_examples):
    qrels = read_qrels(wd(cfg, "data", f"qrels_{split}.txt"))
    rr = [m for m in cfg["measures"][split] if m.startswith("RR")][0]
    fl = per_query(wd(cfg, "runs", split, "flat.run"), qrels, [rr])[rr]
    an = per_query(wd(cfg, "runs", split, f"{system}.run"), qrels, [rr])[rr]
    queries = read_tsv(wd(cfg, "data", f"queries_{split}.tsv"))
    df = pd.DataFrame({"qid": list(fl), "flat": [fl[q] for q in fl], "system": [an[q] for q in fl]})
    df["text"] = df.qid.map(queries)
    df["type"] = df.text.map(qtype)
    df["length"] = df.text.map(lbucket)
    df["delta"] = df.system - df.flat
    rows = []
    for col in ("type", "length"):
        g = df.groupby(col).agg(n=("qid", "count"), flat=("flat", "mean"), system=("system", "mean"),
                                n_worse=("delta", lambda x: int((x < 0).sum())),
                                n_better=("delta", lambda x: int((x > 0).sum()))).reset_index()
        g.insert(0, "group_by", col)
        g = g.rename(columns={col: "group"})
        rows.append(g)
    pd.concat(rows).to_csv(wd(cfg, "results", "error_by_type.csv"), index=False)

    worst = df.sort_values("delta").head(n_examples)
    need = set()
    t1f, t1a = top1(wd(cfg, "runs", split, "flat.run")), top1(wd(cfg, "runs", split, f"{system}.run"))
    for q in worst.qid:
        need |= {t1f[q], t1a[q]}
    rel = {}
    for q in qrels:
        if q.relevance > 0:
            rel.setdefault(q.query_id, []).append(q.doc_id)
            need.add(q.doc_id)
    text = {}
    for line in open(wd(cfg, "data", "collection.tsv"), encoding="utf-8"):
        pid, _, t = line.rstrip("\n").partition("\t")
        if pid in need:
            text[pid] = t
    with open(wd(cfg, "results", "error_examples.md"), "w", encoding="utf-8") as f:
        f.write(f"# Largest losses of `{system}` vs flat on {split} ({rr})\n\n")
        for _, r in worst.iterrows():
            f.write(f"## [{r.qid}] {r.text}\nflat={r.flat:.3f} system={r.system:.3f}\n\n")
            f.write(f"- relevant: {text.get(rel.get(r.qid, ['?'])[0], '?')[:300]}\n")
            f.write(f"- flat top-1: {text.get(t1f[r.qid], '?')[:300]}\n")
            f.write(f"- {system} top-1: {text.get(t1a[r.qid], '?')[:300]}\n\n")
    print(pd.concat(rows).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--system", help="run name; default: the lowest-recall point in operating_points.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_examples", type=int, default=10)
    a = ap.parse_args()
    cfg = load_config(a.config)
    system = a.system or pd.read_csv(wd(cfg, "results", "operating_points.csv")).sort_values(
        "target_recall@10").iloc[0]["run"]
    main(cfg, system, a.split, a.n_examples)
