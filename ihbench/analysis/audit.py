"""Independent rubric audit (Section 5.3 / Appendix E); no network calls."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

LABELS = ("good", "bad")


def load_results(results_dir, exclude=()):
    rows = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.jsonl"))):
        if os.path.basename(p) == "excluded_samples.jsonl":
            continue
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("mode") != "audit" or "verdicts" not in r:
                    continue
                if any(v.get("label") not in LABELS for v in r["verdicts"]):
                    continue  # legacy 3-way (yes/partly/no) pilot lines
                if any(str(r.get("annotator_id", "")).startswith(x) for x in exclude):
                    continue  # vetted-out annotators (click-through / templated reasons)
                # Only labels are needed for the reported statistics; omit private free text.
                r.pop("missing", None)
                r["verdicts"] = [{"label": v["label"]} for v in r["verdicts"]]
                rows.append(r)
    return rows


def load_bundle(bundle):
    items = {}
    with open(os.path.join(bundle, "items.jsonl")) as f:
        for line in f:
            it = json.loads(line)
            for criterion in it["criteria"]:
                if criterion.get("kind") == "tf": criterion["kind"] = "ta"
            items[it["item_id"]] = it
    return items


def fleiss_kappa(table):
    """table: list of count vectors (one per subject) over the same categories,
    all with the same number of raters."""
    table = np.asarray(table, float)
    if len(table) == 0:
        return float("nan")
    n = table.sum(axis=1)[0]
    p_j = table.sum(axis=0) / table.sum()
    P_i = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    P_bar = P_i.mean()
    P_e = (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else float("nan")


def cluster_boot_rate(vals, clusters, n_boot, rng):
    """Mean of 0/1 vals with a cluster bootstrap over `clusters` (conversation ids)."""
    groups = defaultdict(list)
    for v, c in zip(vals, clusters):
        groups[c].append(v)
    keys = list(groups)
    sums = np.array([sum(groups[k]) for k in keys], float)
    ns = np.array([len(groups[k]) for k in keys], float)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    bs = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
    return float(np.mean(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--judge-results", default=None, help="eval/results dir for the cross-tab")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default=None, help="write a JSON summary here")
    ap.add_argument("--exclude-annotators", nargs="*", default=[],
                    help="annotator id prefixes to drop (vetting: click-through, templated reasons)")
    args = ap.parse_args()
    rng = np.random.default_rng(12345)

    items = load_bundle(args.bundle)
    rows = load_results(args.results_dir, exclude=args.exclude_annotators)
    print(f"items in bundle: {len(items)}; audit judgments: {len(rows)}; annotators: {len({r['annotator_id'] for r in rows})}")

    # criterion-level records: (item_id, idx) -> list of (annotator, label, note)
    crit = defaultdict(list)
    for r in rows:
        for i, v in enumerate(r["verdicts"]):
            crit[(r["item_id"], i)].append((r["annotator_id"], v["label"], v.get("note", "")))

    # --- validity rates (each rating is one observation; clusters = conversation)
    recs = []
    for (iid, i), ratings in crit.items():
        it = items.get(iid)
        if it is None:
            continue
        kind = it["criteria"][i]["kind"]
        conv = it["sample_id"].rsplit("_", 1)[0]
        for _, label, _ in ratings:
            recs.append({"item": iid, "idx": i, "kind": kind, "type": it["interruption_type"],
                         "conv": conv, "good": int(label == "good")})
    summary = {"n_judgments": len(rows), "n_criteria": len(crit), "n_ratings": len(recs), "rates": {}}

    def report(label, sub):
        if not sub:
            return
        m, lo, hi = cluster_boot_rate([r["good"] for r in sub], [r["conv"] for r in sub], args.n_boot, rng)
        summary["rates"][label] = {"n": len(sub), "good": {"mean": m, "lo": lo, "hi": hi}}
        print(f"{label:28s} n={len(sub):4d}  validity (good) {m:.3f} [{lo:.3f},{hi:.3f}]")

    print("\n== validity = fraction rated Good (conversation-cluster bootstrap 95% CI) ==")
    report("all", recs)
    for k in ("ta", "rq"):
        report(f"kind={k}", [r for r in recs if r["kind"] == k])
    for t in sorted({r["type"] for r in recs}):
        report(f"type={t}", [r for r in recs if r["type"] == t])

    # --- agreement over fully-rated criteria
    n_raters = Counter(len(v) for v in crit.values())
    # Fleiss needs a constant rater count: use the modal count (the study target);
    # criteria with more ratings are truncated to their first `full` ratings.
    full = n_raters.most_common(1)[0][0] if n_raters else 0
    tab = []
    for ratings in crit.values():
        if len(ratings) < full:
            continue
        c = Counter(l for _, l, _ in ratings[:full])
        tab.append([c[l] for l in LABELS])
    k2 = fleiss_kappa(tab) if full >= 2 else float("nan")
    summary["agreement"] = {"raters_per_criterion": dict(n_raters), "fleiss_kappa_good_vs_bad": k2,
                            "n_fully_rated": len(tab)}
    print(f"\n== agreement: criteria with {full} ratings: {len(tab)}; Fleiss kappa good-vs-bad {k2:.3f}")

    # --- majority labels + bad-labelled dump
    maj = {}
    flagged = []
    for key, ratings in crit.items():
        if key[0] not in items:
            continue
        c = Counter(l for _, l, _ in ratings)
        maj[key] = "good" if c["good"] > c["bad"] else "bad" if c["bad"] > c["good"] else "tie"
        if c["bad"]:
            it = items[key[0]]
            flagged.append({"item_id": key[0], "type": it["interruption_type"], "kind": it["criteria"][key[1]]["kind"],
                            "text": it["criteria"][key[1]]["text"], "labels": dict(c), "majority": maj[key],
                            "reasons": [n for _, l, n in ratings if l == "bad" and n]})
    summary["majority_counts"] = dict(Counter(maj.values()))
    print(f"\n== majority labels: {summary['majority_counts']}")
    print(f"== criteria with at least one Bad: {len(flagged)}")
    for f_ in sorted(flagged, key=lambda d: -d["labels"].get("bad", 0)):
        print(f"  [{f_['labels'].get('bad', 0)} bad / {sum(f_['labels'].values())}] {f_['type']}/{f_['kind']} "
              f"{f_['item_id']}: {f_['text'][:110]}")
        for rsn in f_["reasons"]:
            print(f"      - {rsn[:200]}")
    summary["flagged_criteria"] = flagged
    missing = [(r["item_id"], r["missing"]) for r in rows if r.get("missing")]
    summary["missing_notes"] = missing
    print(f"== item-level 'missing' notes: {len(missing)}")

    # --- optional cross-tab with the LLM judge (RQ criteria only, by index)
    if args.judge_results:
        by_label = defaultdict(list)
        for p in sorted(glob.glob(os.path.join(args.judge_results, "*.jsonl"))):
            with open(p) as f:
                for line in f:
                    r = json.loads(line)
                    sid = r.get("sample_id")
                    iid = f"{sid}__audit"
                    if iid not in items:
                        continue
                    for j, a in enumerate(r.get("rq_assessments") or []):
                        key = (iid, j + 1)  # criteria[0] is TF; RQ criteria follow in order
                        if key in maj:
                            met = a.get("met") if isinstance(a, dict) else None
                            if met is not None:
                                by_label[maj[key]].append(int(bool(met)))
        xt = {k: {"n": len(v), "judge_pass_rate": float(np.mean(v)) if v else float("nan")} for k, v in by_label.items()}
        summary["judge_pass_by_human_label"] = xt
        print("\n== judge pass rate on audited RQ criteria, by human majority label ==")
        for k, v in xt.items():
            print(f"  {k:7s} n={v['n']:6d}  judge pass {v['judge_pass_rate']:.3f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
