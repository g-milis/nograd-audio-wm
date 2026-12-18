"""Revised clusterings of the erratum, from the token pairs of Step 1 (reconstruction.py).
Greedy merges by confusion / (w_A w_B), under a bound m on sum w_C^2 (x singleton) and a size cap.
Moshi h>=1 context channel (stream 1): CPM Leiden, clusters over 64 tokens split by k-means on
codebook vectors, ids spread over [0, 2048) so the h>=2 XOR hash does not collide.
Fit on round trips of unwatermarked generations of each model.

    python scripts/build_clustering.py {mimi,encodec,cosyvoice,sparktts} outputs/rcc/<model>
"""

import argparse
import heapq
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VOCAB = 2048
STREAMS = [1, 2, 3, 4]
CHANNELS = {1: "rvq_first_0", 2: "rvq_rest_0", 3: "rvq_rest_1", 4: "rvq_rest_2"}
H1 = {2: (2.0, 16), 3: (2.0, 16), 4: (2.0, 16)}
LEIDEN_RES, LEIDEN_CAP = 2.0, 64
H0 = {s: (1.3, 6) for s in STREAMS}
# model -> (vocab, m, cap, output)
OTHER = {"encodec": (2048, 1.05, 2, "models/embeddings/encodec_clusterings_valid.pkl"),
         "cosyvoice": (6561, 1.1, 4, "models/embeddings/clusterings_cosyvoice/valid.pkl"),
         "sparktts": (8192, 1.05, 2, "models/embeddings/clusterings_sparktts/valid.pkl")}


def read_pairs(fit_dir):
    """Per sample, (channels, T) original and round-trip tokens from Step 1's sample directories."""
    origs, roundtrips = [], []
    for name in sorted(os.listdir(fit_dir)):
        orig_path = os.path.join(fit_dir, name, "orig_tokens.txt")
        if not os.path.exists(orig_path):
            continue
        orig = np.array([line.split() for line in open(orig_path) if line.strip()], dtype=np.int64)
        roundtrip = np.array([line.split() for line in open(orig_path.replace("orig_tokens", "roundtrip_tokens"))
                              if line.strip()], dtype=np.int64)
        length = min(orig.shape[1], roundtrip.shape[1])
        origs.append(orig[:, :length])
        roundtrips.append(roundtrip[:, :length])
    return origs, roundtrips


def counts(o_list, r_list, vocab=VOCAB):
    conf, w = np.zeros((vocab, vocab)), np.zeros(vocab)
    for a, b in zip(o_list, r_list):
        a, b = a[(a < vocab) & (b < vocab)], b[(a < vocab) & (b < vocab)]
        _, first = np.unique(a, return_index=True)
        aa, bb = a[first], b[first]
        m = aa != bb
        np.add.at(conf, (aa[m], bb[m]), 1.0)
        np.add.at(w, np.unique(b), 1.0)
    return conf + conf.T, w / w.sum()


def ratio_clustering(conf, w, m, cap):
    n = conf.shape[0]
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)
    mass = w.astype(np.float64).copy()
    floor = max(w[w > 0].min(), 1e-12) * 1e-3
    var, budget = float(np.sum(mass ** 2)), m * float(np.sum(mass ** 2))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cross = {(i, j): conf[i, j] for i, j in zip(*np.nonzero(np.triu(conf, 1)))}
    nbrs = {}
    for (i, j) in cross:
        nbrs.setdefault(i, set()).add(j)
        nbrs.setdefault(j, set()).add(i)
    prio = lambda a, b, k: cross[k] / (max(mass[a], floor) * max(mass[b], floor))  # noqa: E731
    heap = [(-prio(i, j, (i, j)), i, j) for (i, j) in cross]
    heapq.heapify(heap)
    while heap:
        negp, a, b = heapq.heappop(heap)
        key = (min(a, b), max(a, b))
        if parent[a] != a or parent[b] != b or a == b or key not in cross:
            continue
        pnow = prio(a, b, key)
        if -negp > pnow * 1.000001:  # stale: the clusters grew since this was pushed
            heapq.heappush(heap, (-pnow, a, b))
            continue
        if cap is not None and size[a] + size[b] > cap:
            continue
        delta = 2.0 * mass[a] * mass[b]
        if var + delta > budget:
            continue
        parent[b] = a
        size[a] += size[b]
        mass[a] += mass[b]
        var += delta
        del cross[key]
        for c in nbrs.pop(b, set()):  # cross-cluster confusion adds up
            if c == a:
                continue
            kb, ka = (min(b, c), max(b, c)), (min(a, c), max(a, c))
            cross[ka] = cross.get(ka, 0.0) + cross.pop(kb, 0.0)
            nbrs.setdefault(c, set()).discard(b)
            nbrs[c].add(a)
            nbrs.setdefault(a, set()).add(c)
            heapq.heappush(heap, (-prio(a, c, ka), a, c))
        nbrs.get(a, set()).discard(b)
    return np.unique([find(x) for x in range(n)], return_inverse=True)[1]


def codebook_vectors():
    """Mimi RVQ codebook vectors of the first channel."""
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, str(ROOT))
    from models.moshi.models import loaders
    mimi = loaders.get_mimi(hf_hub_download("kyutai/moshiko-pytorch-bf16", loaders.MIMI_NAME), "cpu")
    cb = mimi.quantizer.rvq_first.vq.layers[0]._codebook
    return (cb.embedding_sum / cb.cluster_usage.clamp(min=1e-5)[:, None]).detach().numpy()


def balanced_kmeans(x, k, cap):
    from sklearn.cluster import KMeans
    km = KMeans(k, n_init=4, random_state=0).fit(x)
    d = ((x[:, None, :] - km.cluster_centers_[None]) ** 2).sum(-1)
    lab, size = np.full(len(x), -1), np.zeros(k, int)
    for i in np.argsort(d.min(1)):          # most confident points first
        for c in np.argsort(d[i]):
            if size[c] < cap:
                lab[i] = c
                size[c] += 1
                break
    return lab


def leiden_context(conf, vectors):
    import igraph as ig
    import leidenalg as la
    iu = np.nonzero(np.triu(conf, 1))
    graph = ig.Graph(n=VOCAB, edges=list(zip(*iu)))
    lab = np.array(la.find_partition(graph, la.CPMVertexPartition, weights=conf[iu].tolist(),
                                     resolution_parameter=LEIDEN_RES, seed=0).membership)
    out, nxt = lab.copy(), lab.max() + 1
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        if idx.size > LEIDEN_CAP:
            k = int(np.ceil(idx.size / LEIDEN_CAP))
            out[idx] = nxt + balanced_kmeans(vectors[idx], k, int(np.ceil(idx.size / k)))
            nxt += k
    lab = np.unique(out, return_inverse=True)[1]
    return np.random.default_rng(0).choice(VOCAB, int(lab.max()) + 1, replace=False)[lab]


def build_mimi(fit_dir):
    origs, roundtrips = read_pairs(fit_dir)
    out = {}
    for s in STREAMS:
        # stream s of Moshi is Mimi codebook s-1
        conf, w = counts([o[s - 1] for o in origs], [r[s - 1] for r in roundtrips])
        h1 = leiden_context(conf, codebook_vectors()) if s == 1 else ratio_clustering(conf, w, *H1[s])
        out[CHANNELS[s]] = {"h1": h1, "h0": ratio_clustering(conf, w, *H0[s])}
    return out


def build_other(model, fit_dir):
    vocab, m, cap, _ = OTHER[model]
    origs, roundtrips = read_pairs(fit_dir)
    if model == "encodec":
        maps = {c: ratio_clustering(*counts([o[c] for o in origs], [r[c] for r in roundtrips], vocab), m, cap)
                for c in range(4)}
        return {c: {"revised": lab} for c, lab in maps.items()}
    lab = ratio_clustering(*counts([o[0] for o in origs], [r[0] for r in roundtrips], vocab), m, cap)
    return {0: {"revised": lab}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["mimi", *OTHER])
    ap.add_argument("fit_dir", help="Step 1 output: one directory per sample with orig/roundtrip_tokens.txt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.model == "mimi":
        out, path = build_mimi(args.fit_dir), "models/embeddings/mimi_clusterings_valid.pkl"
    else:
        out, path = build_other(args.model, args.fit_dir), OTHER[args.model][3]
    path = args.out or path
    pickle.dump(out, open(ROOT / path, "wb"))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
