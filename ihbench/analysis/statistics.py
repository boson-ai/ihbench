"""Statistical kernels for Sections 5.1, 5.4, 5.5 and Appendix B.

Scores average available draws within items. Resampling retains entire
conversations. Modality comparisons pair the same items; depth checks collapse
sibling settings and fit conversation-clustered models. No model API calls.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from ihbench.compat import canonical_result

SEED = 12345
BASELINE = "inspectai-gpt-4o-audio"  # TA = 0.5 by construction; excluded from depth tests
OPEN_WEIGHT = {
    "qwen3-omni-30b", "qwen2.5-omni-7b", "phi-4-multimodal", "voxtral-small-24b",
    "qwen2-audio-7b", "mimo-audio-7b-nothinking", "mimo-audio-7b-thinking",
    "kimi-audio-7b", "gemma4-12b-nothinking", "gemma4-12b-thinking",
}
# Section 5.4: average sibling settings before the family-level t-tests.
FAMILY = {
    "gemini-2.5-flash-nothinking": "gemini-2.5-flash", "gemini-2.5-flash-thinking": "gemini-2.5-flash",
    "gemini-3-flash-nothinking": "gemini-3-flash", "gemini-3-flash-thinking": "gemini-3-flash",
    "gemini-3.1-flash-live-nothinking": "gemini-3.1-flash-live",
    "gemini-3.1-flash-live-thinking": "gemini-3.1-flash-live",
    "gpt-realtime-2": "gpt-realtime-2", "gpt-realtime-2-xhigh": "gpt-realtime-2",
    "mimo-audio-7b-nothinking": "mimo-audio-7b", "mimo-audio-7b-thinking": "mimo-audio-7b",
    "gemma4-12b-nothinking": "gemma4-12b", "gemma4-12b-thinking": "gemma4-12b",
}
DEPTH_BINS = [(0, 4), (5, 9), (10, 14), (15, 19)]
# The 27 configurations reported in the paper (Table 1); the cluster results/ dir also
# holds stray non-paper runs, which are ignored.
PAPER_MODELS = {
    "gemini-2.5-flash-nothinking", "gemini-2.5-flash-thinking", "gemini-2.5-pro-thinking",
    "gemini-3-flash-nothinking", "gemini-3-flash-thinking", "gemini-3.1-flash-live-nothinking",
    "gemini-3.1-flash-live-thinking", "gemini-3.1-pro", "gemma4-12b-nothinking", "gemma4-12b-thinking",
    "gpt-audio-mini", "gpt-audio", "gpt-realtime-1.5", "gpt-realtime-2-xhigh", "gpt-realtime-2",
    "gpt-realtime-mini", "gpt-realtime", "inspectai-gpt-4o-audio", "inspectai-gpt-4o-mini-audio",
    "kimi-audio-7b", "mimo-audio-7b-nothinking", "mimo-audio-7b-thinking", "phi-4-multimodal",
    "qwen2-audio-7b", "qwen2.5-omni-7b", "qwen3-omni-30b", "voxtral-small-24b",
}


def family(m):
    return FAMILY.get(m, m)


def vendor(m):
    if m.startswith("gemini"):
        return "gemini"
    if m.startswith("gpt") or m.startswith("inspectai-gpt"):
        return "openai"
    return "open"


# ----------------------------------------------------------------------------- loading
def load_dir(d, restrict=True):
    """{model: DataFrame(sample_id, conversation_id, type, depth, epoch, ta, rq)}"""
    out = {}
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if not (f.endswith(".jsonl") and os.path.isfile(p)) or f.startswith("baseline-"):
            continue
        rows = []
        with open(p) as fh:
            for line in fh:
                r = canonical_result(json.loads(line))
                rows.append({
                    "sample_id": r.get("sample_id") or r.get("turn_id"),
                    "conv": r["conversation_id"],
                    "type": r.get("interruption_type"),
                    "depth": r.get("turn_depth", -1),
                    "epoch": r.get("epoch", 0),
                    "ta": r.get("ta_win_score"),
                    "rq": None if r.get("rq_pass") is None else int(r["rq_pass"]),
                })
        df = pd.DataFrame(rows)
        if len(df):
            out[f[:-6]] = df
    if restrict:
        out = {m: d for m, d in out.items() if m in PAPER_MODELS}
    return out


def item_means(df, col):
    """Epoch-averaged per-item means with conversation id (the unit the paper bootstraps)."""
    g = df.dropna(subset=[col]).groupby(["conv", "sample_id"])[col].mean().reset_index()
    return g


# --------------------------------------------------------------------------- bootstraps
def boot_item(vals, n_boot, rng):
    vals = np.asarray(vals, float)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    return vals[idx].mean(axis=1)


def boot_cluster(items, col, n_boot, rng):
    """Resample conversations with replacement; keep all items of each drawn conversation."""
    groups = [g[col].to_numpy() for _, g in items.groupby("conv")]
    sums = np.array([g.sum() for g in groups]); ns = np.array([len(g) for g in groups])
    k = len(groups)
    if k == 0:
        return np.full(n_boot, np.nan)
    idx = rng.integers(0, k, size=(n_boot, k))
    return sums[idx].sum(axis=1) / ns[idx].sum(axis=1)


def ci(bs):
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def icc(items, col):
    """One-way ANOVA ICC of item values within conversations."""
    groups = [g[col].to_numpy() for _, g in items.groupby("conv")]
    k = len(groups); n = sum(len(g) for g in groups)
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (n - k)
    n0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def cluster_se(values, clusters):
    """Cluster-robust SE of a mean (sandwich; equivalent to OLS on a constant with cluster cov)."""
    v = np.asarray(values, float); c = np.asarray(clusters)
    n = len(v)
    if n == 0:
        return float("nan")
    m = v.mean()
    tot = defaultdict(float)
    for vi, ci_ in zip(v - m, c):
        tot[ci_] += vi
    k = len(tot)
    if k < 2:
        return float("nan")
    s = sum(t * t for t in tot.values())
    return math.sqrt(s * k / (k - 1)) / n


def tost_p(mean, se, margin):
    """Max of the two one-sided p-values (normal approximation, large n)."""
    if se == 0:
        return 0.0 if -margin < mean < margin else 1.0
    p_low = stats.norm.sf((mean + margin) / se)
    p_high = stats.norm.sf((margin - mean) / se)
    return float(max(p_low, p_high))


# Table 1 / Appendix B: uncertainty diagnostics (main reported CIs in pipeline.scores).
def section_a(audio, n_boot, rng):
    rows = []
    for m, df in audio.items():
        rec = {"model": m, "family": family(m), "vendor": vendor(m)}
        for col in ("ta", "rq"):
            it = item_means(df, col)
            if m == BASELINE and col == "ta":
                continue
            bi = boot_item(it[col], n_boot, rng); bc = boot_cluster(it, col, n_boot, rng)
            lo_i, hi_i = ci(bi); lo_c, hi_c = ci(bc)
            rec[f"{col}_mean"] = float(it[col].mean())
            rec[f"{col}_hw_item"] = (hi_i - lo_i) / 2
            rec[f"{col}_hw_cluster"] = (hi_c - lo_c) / 2
            rec[f"{col}_icc"] = icc(it, col)
        rows.append(rec)
    return pd.DataFrame(rows)


# Section 5.5 / Appendix G: paired modality contrasts.
def paired_diffs(audio, text):
    """{model: DataFrame(conv, sample_id, d_ta, d_rq)} for models with both conditions."""
    out = {}
    for m in sorted(set(audio) & set(text)):
        a = item_means(audio[m], "ta").merge(item_means(audio[m], "rq"), on=["conv", "sample_id"])
        t = item_means(text[m], "ta").merge(item_means(text[m], "rq"), on=["conv", "sample_id"],
                                            suffixes=("", "_t"))
        j = a.merge(t, on=["conv", "sample_id"], suffixes=("_a", "_t"))
        j["d_ta"] = j["ta_a"] - j["ta_t"]; j["d_rq"] = j["rq_a"] - j["rq_t"]
        out[m] = j[["conv", "sample_id", "d_ta", "d_rq"]]
    return out


def section_b(diffs, margins, label_fn):
    per_model = []
    for m, j in diffs.items():
        rec = {"model": m, "group": label_fn(m), "n": len(j)}
        for col in ("d_ta", "d_rq"):
            d = j[col].to_numpy(); mean = d.mean()
            se_n = d.std(ddof=1) / math.sqrt(len(d)); se_c = cluster_se(d, j["conv"])
            rec[f"{col}_mean"] = float(mean); rec[f"{col}_se_naive"] = float(se_n); rec[f"{col}_se_cluster"] = float(se_c)
            for mg in margins:
                rec[f"{col}_tost_p_naive_{mg}"] = tost_p(mean, se_n, mg)
                rec[f"{col}_tost_p_cluster_{mg}"] = tost_p(mean, se_c, mg)
            # one-sided: is text better than audio (mean diff < 0)?
            rec[f"{col}_p_text_better_cluster"] = float(stats.norm.cdf(mean / se_c)) if se_c > 0 else float("nan")
        per_model.append(rec)
    per_model = pd.DataFrame(per_model)

    pooled = []
    for grp, sub in per_model.groupby("group"):
        js = [diffs[m] for m in sub["model"]]
        allj = pd.concat(js, ignore_index=True)
        rec = {"group": grp, "n_models": len(sub), "n_pairs": len(allj), "n_conversations": allj["conv"].nunique()}
        for col in ("d_ta", "d_rq"):
            d = allj[col].to_numpy(); mean = d.mean()
            se_n = d.std(ddof=1) / math.sqrt(len(d))            # Item-independent diagnostic; not the paper's primary uncertainty estimate.
            se_c = cluster_se(d, allj["conv"])                   # conversation clusters (covers item reuse)
            se_m = (sub[f"{col}_mean"].std(ddof=1) / math.sqrt(len(sub))) if len(sub) > 1 else float("nan")  # models as units
            rec[f"{col}_mean"] = float(mean)
            rec[f"{col}_se_naive"] = float(se_n); rec[f"{col}_se_cluster"] = float(se_c); rec[f"{col}_se_models"] = float(se_m)
            for mg in margins:
                rec[f"{col}_tost_p_naive_{mg}"] = tost_p(mean, se_n, mg)
                rec[f"{col}_tost_p_cluster_{mg}"] = tost_p(mean, se_c, mg)
            rec[f"{col}_p_text_better_naive"] = float(stats.norm.cdf(mean / se_n))
            rec[f"{col}_p_text_better_cluster"] = float(stats.norm.cdf(mean / se_c))
            if len(sub) > 1:
                t, p = stats.ttest_1samp(sub[f"{col}_mean"], 0.0, alternative="less")
                rec[f"{col}_p_text_better_models_t"] = float(p)
        pooled.append(rec)
    return per_model, pd.DataFrame(pooled)


# Section 5.4 / Appendix B: context-depth associations.
def logit_slope(df, col, cluster=True):
    import statsmodels.api as sm
    d = df.dropna(subset=[col]); d = d[d["depth"] >= 0]
    X = sm.add_constant(d["depth"].to_numpy(float)); y = d[col].to_numpy(float)
    model = sm.GLM(y, X, family=sm.families.Binomial())
    if cluster:
        res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["conv"])[0]})
    else:
        res = model.fit()
    return float(res.params[1]), float(res.bse[1]), res


def section_c(audio):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    per_model = []
    for m, df in audio.items():
        if m == BASELINE:
            continue
        b_n, se_n, _ = logit_slope(df, "ta", cluster=False)
        b_c, se_c, _ = logit_slope(df, "ta", cluster=True)
        per_model.append({"model": m, "family": family(m), "open": m in OPEN_WEIGHT,
                          "ta_slope": b_c, "se_naive": se_n, "se_cluster": se_c,
                          "p_naive": float(2 * stats.norm.sf(abs(b_c / se_n))),
                          "p_cluster": float(2 * stats.norm.sf(abs(b_c / se_c)))})
    pm = pd.DataFrame(per_model)

    tests = {}
    # Configuration-level diagnostic, alongside the reported family-level check.
    t, p = stats.ttest_1samp(pm["ta_slope"], 0.0)
    tests["configs"] = {"n": len(pm), "mean_slope": float(pm["ta_slope"].mean()), "t": float(t), "p": float(p),
                        "n_negative": int((pm["ta_slope"] < 0).sum())}
    o = pm[pm["open"]]["ta_slope"]; c = pm[~pm["open"]]["ta_slope"]
    t, p = stats.ttest_ind(c, o, equal_var=False)
    tests["configs_welch"] = {"n_closed": len(c), "n_open": len(o), "mean_closed": float(c.mean()),
                              "mean_open": float(o.mean()), "ratio": float(o.mean() / c.mean()), "t": float(t), "p": float(p)}
    # (ii) collapsed to families
    fam = pm.groupby("family").agg(ta_slope=("ta_slope", "mean"), open=("open", "max")).reset_index()
    t, p = stats.ttest_1samp(fam["ta_slope"], 0.0)
    tests["families"] = {"n": len(fam), "mean_slope": float(fam["ta_slope"].mean()), "t": float(t), "p": float(p),
                         "n_negative": int((fam["ta_slope"] < 0).sum())}
    o = fam[fam["open"]]["ta_slope"]; c = fam[~fam["open"]]["ta_slope"]
    t, p = stats.ttest_ind(c, o, equal_var=False)
    tests["families_welch"] = {"n_closed": len(c), "n_open": len(o), "mean_closed": float(c.mean()),
                               "mean_open": float(o.mean()), "ratio": float(o.mean() / c.mean()), "t": float(t), "p": float(p)}
    # Mann-Whitney as a distribution-free check
    u, p = stats.mannwhitneyu(c, o, alternative="greater")
    tests["families_mannwhitney"] = {"U": float(u), "p": float(p)}

    # (iii) pooled GLM, all epochs, model fixed effects, open x depth interaction, conversation clusters
    frames = []
    for m, df in audio.items():
        if m == BASELINE:
            continue
        d = df.dropna(subset=["ta"]); d = d[d["depth"] >= 0].copy()
        d["model"] = m; d["open"] = int(m in OPEN_WEIGHT)
        frames.append(d[["ta", "depth", "conv", "sample_id", "model", "open"]])
    pool = pd.concat(frames, ignore_index=True)
    groups = pd.factorize(pool["conv"])[0]
    res = smf.glm("ta ~ depth + depth:open + C(model)", data=pool, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    tests["pooled_glm_conv_cluster"] = {
        "n_rows": int(len(pool)), "n_conversations": int(pool["conv"].nunique()),
        "depth_closed": float(res.params["depth"]), "se": float(res.bse["depth"]), "p": float(res.pvalues["depth"]),
        "depth_x_open": float(res.params["depth:open"]), "se_x": float(res.bse["depth:open"]),
        "p_x": float(res.pvalues["depth:open"]),
        "depth_open_total": float(res.params["depth"] + res.params["depth:open"]),
    }
    # Additional item-cluster sensitivity check (not two-way clustering).
    res_item = smf.glm("ta ~ depth + depth:open + C(model)", data=pool, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(pool["sample_id"])[0]})
    tests["pooled_glm_item_cluster"] = {"depth_closed": float(res_item.params["depth"]), "se": float(res_item.bse["depth"]),
                                        "p": float(res_item.pvalues["depth"]), "depth_x_open": float(res_item.params["depth:open"]),
                                        "se_x": float(res_item.bse["depth:open"]), "p_x": float(res_item.pvalues["depth:open"])}

    # Section 5.4: conversation fixed effects control stable between-conversation differences.
    res_fe = smf.glm("ta ~ depth + depth:open + C(model) + C(conv)", data=pool, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    tests["within_conversation_glm"] = {"depth_closed": float(res_fe.params["depth"]), "se": float(res_fe.bse["depth"]),
                                        "p": float(res_fe.pvalues["depth"]), "depth_x_open": float(res_fe.params["depth:open"]),
                                        "se_x": float(res_fe.bse["depth:open"]), "p_x": float(res_fe.pvalues["depth:open"])}

    # (v) win-rate-scale restatement: predicted TA at the first and last depth-bin centres, per group,
    #     from each model's own logistic fit (average of predictions across models in the group)
    lo, hi = 2.0, 17.0
    drops = {"closed": [], "open": []}
    for m, df in audio.items():
        if m == BASELINE:
            continue
        _, _, r = logit_slope(df, "ta", cluster=True)
        a, b = r.params
        p_lo = 1 / (1 + math.exp(-(a + b * lo))); p_hi = 1 / (1 + math.exp(-(a + b * hi)))
        drops["open" if m in OPEN_WEIGHT else "closed"].append(p_lo - p_hi)
    tests["winrate_drop_depth2_to_17"] = {k: {"mean_drop_pp": float(100 * np.mean(v)), "n": len(v)} for k, v in drops.items()}
    # empirical bin means per group
    emp = {}
    for grp, names in (("closed", [m for m in audio if m not in OPEN_WEIGHT and m != BASELINE]),
                       ("open", [m for m in audio if m in OPEN_WEIGHT])):
        vals = []
        for lo_b, hi_b in DEPTH_BINS:
            per = []
            for m in names:
                d = audio[m].dropna(subset=["ta"]); d = d[(d["depth"] >= lo_b) & (d["depth"] <= hi_b)]
                per.append(d["ta"].mean())
            vals.append(float(np.mean(per)))
        emp[grp] = dict(zip([f"{a}-{b}" for a, b in DEPTH_BINS], vals))
    tests["empirical_bin_means"] = emp
    return pm, fam, tests


# Section 5.3: change in the relative OpenAI/Gemini group gap between judges.
def section_e(audio, judge2):
    common = sorted((set(audio) & set(judge2)) - {BASELINE})
    rows = []
    for m in common:
        rows.append({"model": m, "vendor": vendor(m),
                     "ta_gpt_judge": float(item_means(audio[m], "ta")["ta"].mean()),
                     "ta_gemini_judge": float(item_means(judge2[m], "ta")["ta"].mean()),
                     "rq_gpt_judge": float(item_means(audio[m], "rq")["rq"].mean()),
                     "rq_gemini_judge": float(item_means(judge2[m], "rq")["rq"].mean())})
    df = pd.DataFrame(rows)
    out = {"n_models": len(df)}
    for col in ("ta", "rq"):
        g = df.groupby("vendor")[[f"{col}_gpt_judge", f"{col}_gemini_judge"]].mean()
        if {"openai", "gemini"} <= set(g.index):
            gap_gpt = g.loc["openai", f"{col}_gpt_judge"] - g.loc["gemini", f"{col}_gpt_judge"]
            gap_gem = g.loc["openai", f"{col}_gemini_judge"] - g.loc["gemini", f"{col}_gemini_judge"]
            out[col] = {"openai_minus_gemini_gap_under_gpt_judge": float(gap_gpt),
                        "openai_minus_gemini_gap_under_gemini_judge": float(gap_gem),
                        "diff_in_diff": float(gap_gpt - gap_gem)}
        # does the secondary judge move OpenAI models relative to others? per-vendor mean shift
        df[f"{col}_shift"] = df[f"{col}_gemini_judge"] - df[f"{col}_gpt_judge"]
        out[f"{col}_shift_by_vendor"] = {k: float(v) for k, v in df.groupby("vendor")[f"{col}_shift"].mean().items()}
        rho, _ = stats.spearmanr(df[f"{col}_gpt_judge"], df[f"{col}_gemini_judge"])
        out[f"{col}_spearman"] = float(rho)
        # rank of the top OpenAI model under each judge
        for j in ("gpt_judge", "gemini_judge"):
            order = df.sort_values(f"{col}_{j}", ascending=False)["model"].tolist()
            out[f"{col}_top3_{j}"] = order[:3]
    return df, out




def add_finite_cluster_tests(pooled, margins=(.02, .03, .05)):
    """Section 5.5: TOST and 95% intervals with t_(conversations-1), not normal tails."""
    pooled = pooled.copy()
    for metric in ("ta", "rq"):
        mu = pooled[f"d_{metric}_mean"]
        se = pooled[f"d_{metric}_se_cluster"]
        df = pooled.n_conversations - 1
        for margin in margins:
            p = np.maximum(stats.t.sf((mu + margin) / se, df),
                           stats.t.sf((margin - mu) / se, df))
            pooled[f"{metric}_tost_cluster_t_{margin}"] = np.where(
                se == 0, np.where(abs(mu) < margin, 0., 1.), p)
        critical = stats.t.ppf(.975, df)
        pooled[f"{metric}_ci_lo"] = mu - critical * se
        pooled[f"{metric}_ci_hi"] = mu + critical * se
    return pooled
