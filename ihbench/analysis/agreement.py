"""Matched-response judge/human agreement (Section 5.3, Appendices C-D).

The pipeline matches exact item/epoch pairs before calling judge_judge.
Human comparisons use the actual response draw shown to annotators (epoch 0).
"""
from __future__ import annotations
import argparse, json, glob, os, math, statistics
from collections import defaultdict
from itertools import combinations
from scipy import stats
from ihbench.compat import canonical_result

RESERVED = {"excluded_samples.jsonl"}


# ---------------------------------------------------------------- stats
def cohens_kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    cats = {a for a, _ in pairs} | {b for _, b in pairs}
    pe = sum((sum(1 for a, _ in pairs if a == c) / n) *
             (sum(1 for _, b in pairs if b == c) / n) for c in cats)
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def agreement(pairs):
    return sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else float("nan")


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sx, sy = statistics.pstdev(xs), statistics.pstdev(ys)
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n / (sx * sy)


def spearman(xs, ys):
    # Section 5.3 / Appendix C: use average ranks for ties.
    return float(stats.spearmanr(xs, ys).statistic) if len(xs) > 1 else float("nan")


# ---------------------------------------------------------------- loaders
def load_judge(d):
    """(model, sample_id) -> list of epoch records."""
    bk = defaultdict(list)
    for p in glob.glob(os.path.join(d, "*.jsonl")):
        m = os.path.basename(p)[:-6]
        for line in open(p):
            try:
                r = canonical_result(json.loads(line))
            except Exception:
                continue
            bk[(m, r["sample_id"])].append(r)
    return bk


def load_human(d, mode):
    rows = []
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        if os.path.basename(f) in RESERVED:
            continue
        for line in open(f):
            if '"decision"' in line:
                continue
            r = canonical_result(json.loads(line))
            if ("ta" if r.get("mode") == "tf" else r.get("mode")) == mode:
                rows.append(r)
    return rows


def jbin(recs, field, epoch0):
    """Binary judge verdict for one (model,sample): epoch-0 or 3-epoch majority."""
    if epoch0:
        pool = [r for r in recs if r.get("epoch") == 0]
        v = [r[field] for r in pool if r.get(field) is not None]
        return (float(v[0]) >= 0.5) if v else None
    v = [float(r[field]) for r in recs if r.get(field) is not None]
    return (sum(v) / len(v) >= 0.5) if v else None


def jrate(bk, m, field, epoch0, sids=None):
    """Per-model rate from a judge, as the mean of per-sample CONTINUOUS epoch
    means -- matching summarize_results.py / Table 1. The 3 epochs are
    independent response re-samples, so a sample that wins 2/3 contributes 0.667,
    NOT a majority-collapsed 1.0. (Binarizing here previously flipped a mid-pack
    tie and disagreed with the published ranking.) Pass `sids` to restrict to a
    specific item set (e.g. the human-rated subset)."""
    if sids is None:
        sids = {s for (mm, s) in bk if mm == m}
    vals = []
    for s in sids:
        recs = bk.get((m, s), [])
        if epoch0:
            recs = [r for r in recs if r.get("epoch") == 0]
        v = [float(r[field]) for r in recs if r.get(field) is not None]
        if v:
            vals.append(sum(v) / len(v))
    return sum(vals) / len(vals) if vals else None


def hvote(r, mode):
    if mode == "ta":
        return None if r.get("chosen") is None else (r["chosen"] == "model")
    return None if r.get("rq_pass") is None else bool(r["rq_pass"])


def hrate(rows, mode):
    vs = [hvote(r, mode) for r in rows]
    vs = [v for v in vs if v is not None]
    return sum(1 for v in vs if v) / len(vs) if vs else None


# ---------------------------------------------------------------- rows
def judge_judge(prim, sec, field, epoch0=False):
    """Sample-level agreement/kappa + per-model rho/r over all common models."""
    models = sorted({m for (m, _) in prim} & {m for (m, _) in sec})
    pairs, xs, ys = [], [], []
    for m in models:
        sids = {s for (mm, s) in prim if mm == m} & {s for (mm, s) in sec if mm == m}
        for s in sids:
            a = jbin(prim[(m, s)], field, epoch0)
            b = jbin(sec[(m, s)], field, epoch0)
            if a is not None and b is not None:
                pairs.append((a, b))
        xr = jrate(prim, m, field, epoch0)
        yr = jrate(sec, m, field, epoch0)
        if xr is not None and yr is not None:
            xs.append(xr)
            ys.append(yr)
    return {"agree": agreement(pairs), "kappa": cohens_kappa(pairs),
            "rho": spearman(xs, ys), "r": pearson(xs, ys), "n": len(pairs)}


def judge_human(judge, human, mode, field, epoch0=True):
    """Single judge pass vs single human rating."""
    pairs = []
    for r in human:
        hv = hvote(r, mode)
        if hv is None:
            continue
        jb = jbin(judge.get((r["model"], r["sample_id"]), []), field, epoch0)
        if jb is None:
            continue
        pairs.append((hv, jb))
    # per-model rates: judge restricted to EXACTLY the items humans rated for
    # that model (apples-to-apples), continuous epoch-mean (Table-1 consistent).
    xs, ys = [], []
    for m in sorted({r["model"] for r in human}):
        hr = [r for r in human if r["model"] == m]
        yr = hrate(hr, mode)
        human_sids = {r["sample_id"] for r in hr}
        jr = jrate(judge, m, field, epoch0, sids=human_sids)
        if yr is not None and jr is not None:
            xs.append(jr)
            ys.append(yr)
    return {"agree": agreement(pairs), "kappa": cohens_kappa(pairs),
            "rho": spearman(xs, ys), "r": pearson(xs, ys), "n": len(pairs)}


def human_human(human, mode):
    """Sample-level inter-annotator ceiling: all distinct rater pairs per item."""
    by_item = defaultdict(dict)
    for r in human:
        v = hvote(r, mode)
        if v is not None:
            by_item[r["item_id"]][r["annotator_id"]] = v
    pairs = []
    for ann in by_item.values():
        for a1, a2 in combinations(sorted(ann), 2):
            pairs.append((ann[a1], ann[a2]))
    return {"agree": agreement(pairs), "kappa": cohens_kappa(pairs),
            "rho": float("nan"), "r": float("nan"), "n": len(pairs)}


