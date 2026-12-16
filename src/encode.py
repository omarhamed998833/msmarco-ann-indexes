import argparse

import numpy as np

from common import load_config, set_seed, wd, log


def main(cfg):
    from sentence_transformers import SentenceTransformer
    set_seed(cfg["seed"])
    enc = cfg["encoder"]
    model = SentenceTransformer(enc["name"], device=enc.get("device"))
    model.max_seq_length = enc.get("max_seq_length", 256)

    def encode(texts):
        return model.encode(texts, batch_size=enc.get("batch_size", 128), show_progress_bar=True,
                            convert_to_numpy=True, normalize_embeddings=enc.get("normalize", False)
                            ).astype("float32")

    for split in cfg["splits"]:
        ids, texts = [], []
        for line in open(wd(cfg, "data", f"queries_{split}.tsv"), encoding="utf-8"):
            a, _, b = line.rstrip("\n").partition("\t")
            ids.append(a); texts.append(b)
        np.save(wd(cfg, "emb", f"q_{split}.npy"), encode(texts))
        np.save(wd(cfg, "emb", f"q_{split}_ids.npy"), np.array(ids))
        log("queries", split, len(ids))

    ids, texts = [], []
    for line in open(wd(cfg, "data", "collection.tsv"), encoding="utf-8"):
        a, _, b = line.rstrip("\n").partition("\t")
        ids.append(a); texts.append(b)

    order = np.argsort([len(t) for t in texts])
    emb = encode([texts[i] for i in order])
    out = np.empty_like(emb)
    out[order] = emb
    np.save(wd(cfg, "emb", "docs.npy"), out)
    np.save(wd(cfg, "emb", "doc_ids.npy"), np.array(ids))
    log("docs", out.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(load_config(ap.parse_args().config))
