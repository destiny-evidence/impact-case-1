---
title: Combining ML + LLMs
kernelspec:
  name: python3
  display_name: Python 3
execute:
  cache: false
---

```{code-cell} python
:tags: [remove-cell]
import json, pathlib, types
v = types.SimpleNamespace(**json.loads(pathlib.Path('../values.json').read_text()))
```

## Summary

We pick the {eval}`v.selected` pipeline, which achieves an F2 score of {eval}`v.selected_f2_ci` and an F1 score of {eval}`v.selected_f1_ci` on the held-out test set.
Every document this pipeline includes has been classified by the LLM,
so each inclusion comes with the LLM's reasoning and with a decision under each of the three operating-point prompts
(high recall, best balance and high precision; [see prompts](#llm-prompts)).
In pipelines where the ML model can include a document by itself, such as {eval}`v.ml` and {eval}`v.ensemble`, those documents have neither.
The pipeline sends {eval}`v.selected_to_llm` of documents to the LLM, so classifying the corpus costs {eval}`v.selected_cost` against {eval}`v.llm_cost` for {eval}`v.llm`, a saving of {eval}`v.cost_saving`.

For comparison, {eval}`v.llm` scores {eval}`v.llm_f2` on F2 and {eval}`v.llm_f1` on F1, and {eval}`v.ml` scores {eval}`v.ml_f2` and {eval}`v.ml_f1`.
{eval}`v.best_f2` has the highest F2 of all systems ({eval}`v.best_f2_value`), and {eval}`v.best_f1` the highest F1 ({eval}`v.best_f1_value`).
Intervals for every system are given in [the comparison table](#tbl-inout-comparison).


```{figure} ../figures/inout/comparison.svg
:name: inout-comparison
:width: 100%
:alt: Forest plot of precision, recall, F1 and F2 with 95% intervals for each system on the held-out test set.
**Head-to-head on the held-out test set ({eval}`v.n_test` documents, {eval}`v.n_test_relevant` relevant).** 
Point estimates and 95% highest-density intervals for precision, recall, F1 and F2,
computed from a Dirichlet–multinomial confusion-matrix posterior. 
**Colour** = LLM operating point (high recall / best balance / high precision); 
**marker shape** = system family: 
*LLM only* (the LLM decision on every document), 
*ML only* (the F-β–selected classifier, thresholded), 
*ML → LLM* (high-recall filtering model gates the corpus, forwarded documents take the LLM decision — a cascade), and
*ML or LLM* (include if the ML-only model *or* the LLM includes — an ensemble).
**Hollow markers** = the same systems with the ML model retrained on the {eval}`v.n_crowd_labels` crowd labels added to training (see [crowd screening](./crowd.md)).
ML-only carries no operating point and is shown in grey. 
Intervals overlap widely on precision (small positive count) but are tighter on recall; 
Cost is
not shown here — see [the comparison table](#tbl-inout-comparison).
```

## Detailed results

### Prior

LLM-only would perform the best, an ML-filter optimised for recall could filter out obviously ineligible studies
LLM-only would not be likely to include, and so reduce costs.

Missed documents from ML-filter would likely be those that would be missed by LLM-only,
so that using ML-only with a filter would likely not degrade recall.

In other words, correlation between errors means combining methods is purely a cost-measure,
with minor impacts on performance.

### Findings

In fact, errors were not correlated, meaning that combining ML and LLMs has interesting implications for performance.

An option we had not considered, including all records where *either* the ML-only classifier
*or* the LLM classifier included a document, reaches a recall of {eval}`v.ensemble_recall_ci` and an F2 of {eval}`v.ensemble_f2_ci`.
It misses only the documents that both methods miss, so its recall is at least as high as that of either method alone.

Of the {eval}`v.fn_either_ml_llm` false negatives (FNs) missed by either the ML-only or LLM-only methods, the two methods share {eval}`v.fn_both_ml_llm`.

Of the {eval}`v.fn_either_filter_llm` FNs missed by either the ML filter or LLM-only, the two methods share {eval}`v.fn_both_filter_llm`.


(tbl-inout-comparison)=
**System comparison on the held-out test set ({eval}`v.n_test` documents).** Precision, recall, F1 and F2 as point estimate with 95% highest-density interval. *Sent to LLM* is the fraction of documents routed to the LLM (the cost driver); *Corpus cost* projects the LLM run's per-document spend to the ~6M-document corpus. Rows group by family, each combination family shown at all three operating points.

:::{include} ../tables/inout_comparison.md
:::

## Comparing classifier results to human coders

```{figure} ../figures/inout/annotation_coder_model_pr.svg
:name: inout-human-classifier
:width: 100%

```