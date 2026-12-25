"""Sensitivity analyses from saved checkpoint scores for Appendices A–C."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .null_rules import attention_pass, mlp_pass


def _flags(epochs, anchor, attention, mlp, late=.05, early=.10):
    return (
        attention_pass(attention, epochs, anchor, late),
        mlp_pass(mlp, epochs, anchor, early),
        mlp_pass(attention, epochs, anchor, early),
        attention_pass(mlp, epochs, anchor, late),
    )


def _counts(flags):
    a, m, a_early, m_late = np.asarray(flags, dtype=bool).T
    return dict(attention=int(a.sum()), mlp=int(m.sum()), joint=int((a & m).sum()),
                attention_early=int(a_early.sum()), mlp_late=int(m_late.sum()))


def _turn(epochs, values, anchor):
    """First of three successive increases through grokking, else the trough."""
    pre = values[epochs <= anchor]
    up = np.diff(pre) > 0
    starts = np.flatnonzero(up[:-2] & up[1:-1] & up[2:])
    return int(epochs[starts[0] if starts.size else np.argmin(pre)])


def primary_scores(ref: Path, runs: list) -> dict:
    """Keep the reference change separate from the precision comparison."""
    scores = pd.read_csv(ref / 'evidence/revision/primary_scores.csv.gz')
    raw = pd.read_csv(ref / 'source_data/round12/schedule_raw_trajectories.csv')
    keys = ['depth', 'activation', 'task', 'seed']
    anchors = {tuple(r[k] for k in keys): r['grok_epoch'] for r in runs}
    raw['run_id'] = (raw.depth.astype(str) + 'l_' + raw.activation.str.lower()
                     + '_' + raw.task + '_s' + raw.seed.astype(str))
    data = raw.merge(scores, on=['run_id', 'epoch'], how='outer', validate='1:1')
    if data[['attention', 'mlp', 'float64_attention', 'float64_mlp', 'source']].isna().any().any():
        raise ValueError('Incomplete precision comparison')
    by_protocol = {'archive': [], 'float64': [], 'endpoint_reference': []}
    shifts, changed, endpoint_runs = [], [], []
    attention_first = {}
    lags = {}
    for key, g in data.groupby(keys):
        g = g.sort_values('epoch')
        name, e, anchor = g.run_id.iloc[0], g.epoch.to_numpy(), anchors[key]
        archive = (g.attention.to_numpy(), g.mlp.to_numpy())
        double = (g.float64_attention.to_numpy(), g.float64_mlp.to_numpy())
        endpoint = g[['endpoint_attention', 'endpoint_mlp']]
        if endpoint.notna().any().any():
            if endpoint.isna().any().any():
                raise ValueError(f'Incomplete endpoint reference for {name}')
            endpoint_runs.append(name)
            final = tuple(endpoint.to_numpy().T)
        else:
            final = archive
        for label, paths in zip(by_protocol, (archive, double, final)):
            by_protocol[label].append(_flags(e, anchor, *paths))
        for late, early in product((.025, .05, .10), (.05, .10, .20)):
            if _flags(e, anchor, *archive, late, early) != _flags(e, anchor, *double, late, early):
                changed.append([name, late, early])
        before, after = [tuple(_turn(e, x, anchor) for x in paths) for paths in (archive, double)]
        depth = str(key[0])
        attention_first[depth] = attention_first.get(depth, 0) + int(after[0] < after[1])
        lags.setdefault(depth, []).append(after[1] - after[0])
        if before != after:
            shifts.append({'run': name, 'archive': before, 'float64': after,
                           'order_changed': (before[0] < before[1]) != (after[0] < after[1])})

    delta = (data.attention - data.float64_attention).abs()
    batch = (data.batched_attention - data.float64_attention).dropna()
    return {
        'checkpoints': len(data),
        'sources': scores.source.value_counts().to_dict(),
        'attention_abs_gt_1': int((delta > 1).sum()),
        'affected_runs': sorted(data.loc[delta > 1, 'run_id'].unique()),
        'attention_max_abs': float(delta.max()),
        'mlp_max_abs': float((data.mlp - data.float64_mlp).abs().max()),
        'batched_vs_pairwise': {'checkpoints': len(batch), 'larger_by_gt_1': int((batch > 1).sum()),
                                'max_increase': float(batch.max())},
        'counts': {k: _counts(v) for k, v in by_protocol.items()},
        'endpoint_runs': endpoint_runs,
        'changed_flags_on_nine_threshold_pairs': changed,
        'float64_attention_first': attention_first,
        'float64_median_signed_lag': {k: float(np.median(v)) for k, v in lags.items()},
        'float64_pooled_median_signed_lag': float(np.median(sum(lags.values(), []))),
        'upturn_changes': shifts,
    }


def s5_scores(ref: Path, grok: pd.DataFrame) -> dict:
    data = pd.read_csv(ref / 'evidence/revision/s5.csv')
    if set(data.run_dir) != set(grok.run_dir):
        raise ValueError('S5 records do not match the grokking cohort')
    result = {}
    for rule, threshold in product(('earlier', 'union'), (.05, .10)):
        hits = 0
        for _, g in data.groupby('run_dir'):
            g = g.sort_values('epoch')
            a, m, *_ = _flags(g.epoch.to_numpy(), g.grok_epoch.iloc[0],
                              g[rule + '_attention'].to_numpy(), g[rule + '_mlp'].to_numpy(),
                              late=threshold)
            hits += int(a and m)
        result[f'{rule}_{threshold:.2f}'] = hits
    return result


def control_scores(ref: Path, controls: pd.DataFrame) -> dict:
    """C.3 uses normalized training time without a grokking anchor."""
    data = pd.read_csv(ref / 'evidence/revision/controls.csv')
    if set(data.run_dir) != set(controls.loc[controls.gcs_source == 'saved_full', 'base']):
        raise ValueError('Expected scores for the five full controls')
    eligible = controls[controls.final_test_acc < .50]
    original, updated, rescored = [], [], []
    for row in eligible.itertuples():
        late, early = row.attn_peak_late_045, row.mlp_recover75_by_070
        original.append((late, early))
        g = data[data.run_dir == row.base].sort_values('epoch')
        if len(g):
            rescored.append(row.base)
            t = g.epoch.to_numpy() / g.epoch.max()
            m = np.convolve(np.pad(g.union_mlp, 1, mode='edge'), np.ones(3), mode='valid')
            a = np.convolve(np.pad(g.union_attention, 1, mode='edge'), np.ones(3), mode='valid')
            after_trough = np.arange(len(g)) > m.argmin()
            early = np.any(after_trough & (t <= .70) & (m >= m.min() + .75 * np.ptp(m)))
            candidates = np.flatnonzero((t >= .30) & (t <= .95))
            late = t[candidates[a[candidates].argmax()]] > .45
        updated.append((late, early))

    def count(rows):
        late, early = np.asarray(rows, dtype=bool).T
        return {'late_attention': int(late.sum()), 'early_mlp': int(early.sum()),
                'both': int((late & early).sum())}

    return {'n': len(eligible), 'rescored': rescored, 'archive': count(original),
            'with_rescored': count(updated)}
