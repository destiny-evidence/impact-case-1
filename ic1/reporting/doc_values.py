"""Numbers quoted in the docs prose, written to ``docs/values.json``.

Pages load the file in a hidden cell and quote a value with ``{eval}`v.<key>```. Each value is a string formatted
as it appears in the text.

Usage:
    python -m ic1.reporting.doc_values
"""

from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

import pandas as pd

from ic1.reporting.loaders.inout import _ML_CROWD_MODEL_DIR, _ML_MODEL_DIR, load_inout_comparison, load_inout_predictions
from ic1.reporting.loaders.label_noise import LabelNoise
from ic1.reporting.tables import HIGH_RECALL_SYSTEM, arm_agreement, ci_cell, format_money

_REPO_ROOT = Path(__file__).resolve().parents[2]
VALUES_JSON = _REPO_ROOT / 'docs' / 'values.json'

# The pipeline the docs report as chosen, and the systems the prose compares it with.
ROLES = {
    'selected': 'ML → LLM (high recall, crowd)',
    'llm': 'LLM only (high recall)',
    'ml': 'ML only (crowd)',
    'ensemble': 'ML or LLM (high recall, crowd)',
}
# The filtering model inside the selected pipeline, a column of ``load_inout_predictions``.
FILTER = 'ML filter (crowd)'

METRICS = ('precision', 'recall', 'f1', 'f2')


def _signed_points(d: float) -> str:
    """A difference of two scores in percentage points, e.g. ``+3.1`` or ``−0.4``."""
    return f'{d * 100:+.1f}'.replace('-', '−')


def _n_crowd_labels() -> int:
    """Crowd labels added to training: the crowd model's fit size minus the baseline's."""
    n_fit = [json.loads((d / 'ml_only' / 'train_info.json').read_text())['n_fit'] for d in (_ML_CROWD_MODEL_DIR, _ML_MODEL_DIR)]
    return n_fit[0] - n_fit[1]


def inout_doc_values(comp: pd.DataFrame, preds: pd.DataFrame) -> dict[str, str]:
    """Values for the in/out pages from ``load_inout_comparison`` and ``load_inout_predictions``.

    Per role ``r`` in ``ROLES``: ``{r}`` (system label), ``{r}_{metric}`` and ``{r}_{metric}_ci``, ``{r}_to_llm`` and
    ``{r}_cost``. Relative to the selected system: ``selected_vs_{r}_{metric}`` and ``cost_saving`` (against ``llm``).
    Per metric: ``best_{metric}`` and ``best_{metric}_value``. Per ordered pair of roles and ``filter`` (the
    ``FILTER`` model alone): ``fn_either_{a}_{b}`` and ``fn_both_{a}_{b}``, the false negatives of either and of
    both. Test-set facts: ``n_test``, ``n_test_relevant`` and ``n_crowd_labels``.
    """
    by_system = comp.set_index('system')
    missing = [label for label in ROLES.values() if label not in by_system.index]
    if missing:
        raise ValueError(f'ROLES names systems not in the comparison: {missing}. Available: {list(by_system.index)}')
    if FILTER not in preds.columns:
        raise ValueError(f'FILTER {FILTER!r} is not a column of the predictions: {list(preds.columns)}')

    v: dict[str, str] = {}
    sel = by_system.loc[ROLES['selected']]
    for role, label in ROLES.items():
        r = by_system.loc[label]
        v[role] = label
        for m in METRICS:
            v[f'{role}_{m}'] = f'{r[m]:.2f}'
            v[f'{role}_{m}_ci'] = ci_cell(r, m)
            if role != 'selected':
                v[f'selected_vs_{role}_{m}'] = _signed_points(sel[m] - r[m])
        v[f'{role}_to_llm'] = f'{r.prop_to_llm * 100:.0f}%'
        v[f'{role}_cost'] = format_money(r.corpus_cost)
    v['cost_saving'] = f'{(1 - sel.corpus_cost / by_system.loc[ROLES["llm"], "corpus_cost"]) * 100:.0f}%'

    for m in METRICS:
        best = by_system[m].idxmax()
        v[f'best_{m}'] = str(best)
        v[f'best_{m}_value'] = f'{by_system.loc[best, m]:.2f}'

    relevant = preds.gold == 1
    fn = {role: set(preds.external_id[relevant & (preds[label] == 0)]) for role, label in ROLES.items()}
    fn['filter'] = set(preds.external_id[relevant & (preds[FILTER] == 0)])
    for a, b in permutations(fn, 2):
        v[f'fn_either_{a}_{b}'] = str(len(fn[a] | fn[b]))
        v[f'fn_both_{a}_{b}'] = str(len(fn[a] & fn[b]))

    v['n_test'] = f'{len(preds):,}'
    v['n_test_relevant'] = f'{int(relevant.sum()):,}'
    v['n_crowd_labels'] = f'{_n_crowd_labels():,}'
    return v


def label_noise_doc_values(noise: LabelNoise) -> dict[str, str]:
    """Values for the label-noise slides from ``load_label_noise``, keyed ``label_noise_*``."""
    o = noise.overturns.set_index('cell')
    total = o.loc['total']
    comp = noise.composition.set_index('system').loc[HIGH_RECALL_SYSTEM]
    wide = noise.metrics.set_index(['system', 'reference'])
    arms = noise.arms.set_index('arm')
    unestimated = noise.unestimated.set_index('cell')
    shares = sorted([comp.FP_noise_share, comp.FN_noise_share])
    resolved_disagree = o.loc['resolved-disagree']
    values = {
        'n_disagreements': str(int(comp.FP + comp.FN)),
        'hr_precision': f'{wide.loc[(HIGH_RECALL_SYSTEM, "original"), "precision"]:.2f}',
        'hr_recall': f'{wide.loc[(HIGH_RECALL_SYSTEM, "original"), "recall"]:.2f}',
        'n_decided': str(int(total.answered)),
        'n_no_decision': str(noise.n_exported - noise.n_answered),
        'unanimous_agree_overturned': str(int(o.loc['unanimous-agree', 'include→exclude'] + o.loc['unanimous-agree', 'exclude→include'])),
        'unanimous_agree_upper': f'{o.loc["unanimous-agree", "est_hi"]:.0f}',
        'unanimous_agree_size': str(int(o.loc['unanimous-agree', 'cell_size'])),
        'resolved_disagree_overturned': str(int(resolved_disagree['include→exclude'] + resolved_disagree['exclude→include'])),
        'resolved_disagree_answered': str(int(resolved_disagree.answered)),
        'retest_n': str(arm_agreement(arms.loc['self'].drop(['answered', 'weighted_agreement', 'weighted_kappa']))[1]),
        'wrong_share': f'{total.overturn_rate * 100:.0f}%',
        'noise_share_lo': f'{shares[0] * 100:.0f}%',
        'noise_share_hi': f'{shares[1] * 100:.0f}%',
        'unestimated_size': str(int(unestimated.loc['unanimous-agree', 'size'])),
    }
    return {f'label_noise_{k}': v for k, v in values.items()}


def update_doc_values(values: dict[str, str], path: Path = VALUES_JSON) -> None:
    """Merge ``values`` into the values file, keeping keys not given, sorted by key."""
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update(values)
    path.write_text(json.dumps(dict(sorted(merged.items())), indent=2, ensure_ascii=False) + '\n')
    print(f'  wrote {path.relative_to(_REPO_ROOT)} ({len(values)} values updated)')


def main() -> None:
    update_doc_values(inout_doc_values(load_inout_comparison(), load_inout_predictions()))


if __name__ == '__main__':
    main()
