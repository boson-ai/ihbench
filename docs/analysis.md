# Reproducing the IHBench analyses

The analysis package computes the statistics reported in the AAAI-27 paper from saved model judgments and, optionally, authorized human-study/audit ratings. It makes no model API calls. It is separate from inference and judging, so existing responses do not need to be regenerated.

## Install and run

```bash
pip install -e '.[analysis,test]'
python scripts/analyze_results.py \
  --results /path/to/saved/results \
  --out /path/to/new/analysis-output \
  --n-boot 10000 --strict-paper \
  --human-ta /path/to/human/ta \
  --human-rq /path/to/human/rq \
  --audit-bundle /path/to/audit/bundle \
  --audit-ratings /path/to/audit/ratings
```

All paths are supplied by the caller. Use a fresh output directory: the command snapshots and hashes its model-result inputs and refuses to mix them with a previous run. `--strict-paper` checks for the 27 configurations, 428 common interruption points, and 45 conversations. Without it, smaller subsets of the named paper models are accepted. `--skip-depth` is for lightweight smoke tests, not a complete paper reproduction. Human and audit arguments are optional; `run_complete.json` records which analyses were actually run. Providing only one of the two audit arguments is an error.

The paper uses 10,000 resamples and seed 12345. Changing `--n-boot` changes uncertainty estimates. The full logistic-model fits can take several minutes on a CPU. Unit tests use small synthetic fixtures; `python -m pytest tests` makes no network requests.

## Inputs

The primary directory contains one `<model>.jsonl` file for each model, using the names in `ihbench.analysis.statistics.PAPER_MODELS`. The original GPT-4o baseline filename is `inspectai-gpt-4o-audio.jsonl`. Optional condition/judge directories are:

```text
results/
  <model>.jsonl
  textonly/<model>.jsonl
  audioout/<model>.jsonl
  audioout/textonly/<model>.jsonl
  judge2/<model>.jsonl
  summarized/<model>.jsonl
```

Each judgment row contains `sample_id` (the interruption ID, identical across response epochs), `conversation_id`, `interruption_type`, `turn_depth`, `epoch`, `ta_win_score`, and `rq_pass`. RQ audit sensitivity additionally needs ordered `rq_assessments`, each containing a boolean `met`. Historical `tf_*` fields remain accepted; explicit `ta_*` fields take precedence, including null values. Duplicate `(sample_id, epoch)` records are rejected. Missing judgments are omitted for the affected metric, not counted as failures. The baseline TA self-comparison is excluded from TA ranking and depth fits.

Human-study directories contain JSONL rows with `mode` (`ta` or historical `tf`, or `rq`), `model`, `sample_id`, `item_id`, and an arbitrary stable `annotator_id`. TA rows contain `chosen` (`model` or `baseline`); RQ rows contain `rq_pass`. The compared judge draw is epoch 0, matching the response shown to raters. A missing epoch-0 judgment is not replaced with another response draw.

The audit bundle contains `items.jsonl`: `item_id`, `sample_id`, `interruption_type`, and ordered `criteria` objects with `kind` (`tf`/`ta` or `rq`) and `text`. The TA criterion is first; RQ criteria follow in the same order as model `rq_assessments`. Audit-rating rows contain `mode: "audit"`, `item_id`, `annotator_id`, and a corresponding `verdicts` list of `{"label": "good"}` / `{"label": "bad"}`. Each criterion needs at least one rating; paper data use at least three. For the paper's Fleiss calculation the first three ratings are used when a criterion has four, so preserve the original input ordering.

No human participant records, participant identifiers, free-text responses, API credentials, or internal storage paths are bundled in this repository. You can supply authorized local ratings, using pseudonymous identifiers. The code is sufficient to compute the analyses, but exact reproduction of human-study results also requires the corresponding ratings; the public benchmark dataset is not itself that rating dataset. Audit outputs omit participant free text, and the peer-QC report uses local pseudonyms. The input snapshots can contain the source judgment rationales, so review analysis outputs before distributing them.

## Paper-to-code map

| Paper location | Implementation | Outputs / interpretation |
|---|---|---|
| Section 3.5 and Section 4: data preparation and scoring | `ihbench/data.py`, `ihbench/clients/`, `ihbench/judge.py` | Load the released conversations/audio/rubrics; deterministic A/B ordering; comparative TA and all-criteria RQ. |
| Table 1; Section 5.1; Appendix B | `pipeline.main`, `statistics.item_means`, `statistics.boot_cluster` | `overall_and_types.csv`: average draws within each interruption, then items; resample all items in a conversation together. |
| Section 5.2 and Appendix F: filler contrast | `pipeline.main` filler block | `filler_contrast.json`: Gemini 2.5 minus GPT group means on the shared filler items, with conversation-bootstrap uncertainty. |
| Section 5.3; Appendices C-D | `agreement.py`, `pipeline.main` exact-epoch matching | `agreement.json`, `judge_plot.csv`: verdict agreement, Cohen's kappa, tie-aware Spearman and Pearson correlations; same model responses across judges. |
| Section 5.3: relative judge-family shift | `statistics.section_e` | `judge_bias.json`: change in the OpenAI-minus-Gemini TA gap. |
| Appendix D: annotator quality | `supplementary.peer_quality` | `peer_quality_ta.json`, `peer_quality_rq.json`: leave-one-out peer-majority comparisons; omit peer ties; one-sided binomial tests against pooled cohort agreement; Holm adjustment. |
| Section 5.3; Appendix E: rubric audit | `audit.py`, `supplementary.audit_majority` | `audit.json` and `audit_majority.json`: individual ratings, majority endorsement (ties not endorsed), conversation-bootstrap intervals, Fleiss' kappa. |
| Appendix E: score sensitivity | `pipeline.main` audit-sensitivity block | `audit_sensitivity.csv` / summary: remove rejected TA items; remove rejected RQ criteria and recompute each response's all-remaining-criteria conjunction before averaging. |
| Section 5.4; Appendix B | `statistics.logit_slope`, `statistics.section_c` | `depth_per_model.csv`, `depth_families.csv`, `depth_tests.json`: logistic depth fits, sibling-family averaging, one-sample/Welch checks, model/conversation fixed effects, cluster-robust errors, and predicted score declines from depths 2 to 17. |
| Section 5.5; Appendix G | `statistics.paired_diffs`, `statistics.section_b`, `statistics.add_finite_cluster_tests` | `modality_per_model.csv`, `modality_cluster_t.csv`: paired audio-minus-text contrasts, group means, cluster SEs, TOST at 2/3/5 percentage points, and directional sensitivity checks. |
| Figures 3-5 and S1-S2 | `supplementary.export_figures`, `pipeline.main` | `judge_plot.csv`, `depth_bins.csv`, `figure_depth_fits.csv`, `figure_modality.csv`: numerical values underlying the plots. |

## Interpretation and protocol details

- TA means next-turn task advancement, not terminal workflow completion. Its baseline is fixed to 0.5 for self-comparison. RQ requires every applicable criterion to pass; mean criterion accuracy is a different quantity.
- The grouped modality tests use a finite-cluster t reference (`n_conversations - 1` degrees of freedom). The paper's primary equivalence columns are `ta_tost_cluster_t_*` and `rq_tost_cluster_t_*`. Columns explicitly named `naive` or without `cluster_t` are diagnostic normal-reference calculations, not substitutes for those reported tests.
- The four modality groups are non-Live Gemini, GPT Realtime, GPT Audio with audio output held fixed, and open-weight models. Group equivalence is not per-model equivalence. Output mode is held fixed within each input-modality comparison.
- Thinking/no-thinking and medium/xhigh variants collapse to the named model family for family-level depth tests. Configuration-level and item-cluster fits are separate sensitivity checks. Conversation fixed effects address stable differences between conversations; they do not identify a causal effect of longer live interaction.
- For cross-provider agreement, exact shared item/epoch pairs are selected before majority aggregation. The summarized-context check excludes both Gemini 3.1 Flash Live configurations because matching summary judgments are unavailable for their current response set. The primary/secondary comparison includes those configurations.
- The code defaults to the published model set, excluding unrelated experimental runs that may coexist in a results directory. Model lists and sibling mappings are explicit in `statistics.py`.

## Reproduction scope

This release contains the analysis implementation and synthetic test fixtures, not a new inference run or a new human study. Saved aggregate paper outputs are not treated as substitutes for raw input judgments. The older standalone `scripts/summarize_results.py` retains its original quick-summary CI methods for compatibility; use `scripts/analyze_results.py` for the paper's conversation-clustered analyses.
