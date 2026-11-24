#!/usr/bin/env python3
"""Recompute the analyses added in the arXiv version (its Table 3 and Appendix E) and the two results it corrects.

Everything is computed from files in this repository: the measurements in
``arxiv_additions/appendix_e_data`` and the saved results in ``results/reference``.

    python arxiv_additions/appendix_e.py --check
    python arxiv_additions/appendix_e.py --output outputs/appendix_e

``--check`` verifies the data files against their checksums and compares every
recomputed number with the value printed in the paper (``appendix_e_data/expected.json``).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gcs.reproduce import statistics
from gcs.reproduce.null_rules import mlp_pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'appendix_e_data'
KEYS = ['depth', 'activation', 'task', 'seed']


def median(values) -> float:
    return float(np.median(np.asarray(list(values), dtype=float)))


# ---------------------------------------------------------------------------
# E.1  Tangent-kernel and stiffness quantities (Table 17)
# ---------------------------------------------------------------------------

def load_kernel_runs(folder: Path = DATA / 'kernel_baselines') -> list[dict]:
    runs = [json.loads(gzip.open(path, 'rt').read()) for path in sorted(folder.glob('*.json.gz'))]
    if len(runs) != 104 or len({r['run_id'] for r in runs}) != 104:
        raise ValueError(f'Expected 104 distinct runs in {folder}, found {len(runs)}')
    return runs


def recovery_by_grok(values, epochs, anchor, threshold=.10):
    """Fall-and-recovery with the recovery read at the last checkpoint up to the grokking time.

    This is the reading written down before the measurements. ``mlp_pass`` (Table 1)
    reads the recovery at the maximum after the minimum instead.
    """
    pre = values[epochs <= anchor]
    if len(pre) < 3:
        return None
    span = np.ptp(values)
    if span <= 0:
        return False
    trough = int(np.argmin(pre))
    return bool(pre[0] - pre[trough] >= threshold * span and pre[-1] - pre[trough] >= threshold * span)


CURVES = {
    'mlp_gcs': lambda r: r['A']['mlp_path']['gcs_knn'],
    'kernel_cosine': lambda r: r['B']['mlp']['trace']['within_answer'],
    'stiffness_cosine': lambda r: r['B']['mlp']['loss']['within_answer'],
}


def _curve(run, name):
    return np.asarray(run['epochs']), np.asarray(CURVES[name](run), dtype=float)


def kernel_comparison(runs: list[dict]) -> dict:
    by_depth = {}
    for depth in (1, 2, 3):
        cohort = [r for r in runs if r['depth'] == depth]
        row = {'n': len(cohort)}
        for name in CURVES:
            at_grok = at_max = 0
            position, share = [], []
            for run in cohort:
                epochs, values = _curve(run, name)
                at_grok += bool(recovery_by_grok(values, epochs, run['t_grok']))
                at_max += bool(mlp_pass(values, epochs, run['t_grok']))
                pre = values[epochs <= run['t_grok']]
                trough = int(np.argmin(pre))
                position.append(epochs[trough] / run['t_grok'])
                share.append((pre[-1] - pre[trough]) / np.ptp(values))
            row[name] = {'recovery_at_grok': at_grok, 'recovery_at_maximum': at_max,
                         'minimum_position_median': median(position),
                         'recovered_share_median': median(share)}
        nearest = lambda run: int(np.argmin(np.abs(np.asarray(run['epochs']) - run['t_grok'])))
        alignment = [np.asarray(r['B']['mlp']['trace']['cka'], dtype=float) for r in cohort]
        row['kernel_label_alignment'] = {
            'initial_median': median(a[0] for a in alignment),
            'at_grok_median': median(a[nearest(r)] for r, a in zip(cohort, alignment)),
            'last_median': median(a[-1] for a in alignment),
            'maximum_before_grok_median': median(
                a[np.asarray(r['epochs']) <= r['t_grok']].max() for r, a in zip(cohort, alignment)),
        }
        for name in ('kernel_cosine', 'stiffness_cosine'):
            row[name]['initial_median'] = median(CURVES[name](r)[0] for r in cohort)
            row[name]['at_grok_median'] = median(CURVES[name](r)[nearest(r)] for r in cohort)
            earlier = 0
            for run in cohort:
                epochs, values = _curve(run, name)
                _, gcs = _curve(run, 'mlp_gcs')
                pre = epochs <= run['t_grok']
                earlier += int(np.argmin(values[pre])) < int(np.argmin(gcs[pre]))
            row[name]['minimum_earlier_than_gcs'] = earlier
        rho = []
        for run in cohort:
            epochs, gcs = _curve(run, 'mlp_gcs')
            _, kernel = _curve(run, 'kernel_cosine')
            pre = epochs <= run['t_grok']
            if pre.sum() >= 6:
                rho.append(spearmanr(np.diff(gcs[pre]), np.diff(kernel[pre])).correlation)
        row['first_difference_correlation_median'] = median(rho)
        row['gcs_fidelity_max'] = max(
            abs(new - saved) for r in cohort
            for new, saved in zip(r['A']['mlp_path']['gcs_knn'], r['saved_gcs']['mlp_path']) if saved is not None)
        by_depth[str(depth)] = row
    seconds = [r['seconds'] for r in runs]
    return {'by_depth': by_depth, 'process_hours': sum(seconds) / 3600, 'median_minutes_per_run': median(seconds) / 60}


def answer_sharing(runs: list[dict]) -> dict:
    def share(run):
        pairs = run['pair_counts']
        return (pairs['within_answer'] - pairs['within_answer_nonknn']) / pairs['within_knn']
    one = [r for r in runs if r['depth'] == 1]
    summary = lambda cohort: {'median': median(share(r) for r in cohort), 'min': min(share(r) for r in cohort),
                              'max': max(share(r) for r in cohort), 'n': len(cohort)}
    return {'one_layer': summary(one), 'all_runs': summary(runs),
            'one_layer_neighbor_pairs_median': median(r['pair_counts']['within_knn'] for r in one),
            'one_layer_same_answer_pairs_median': median(r['pair_counts']['within_answer'] for r in one),
            'one_layer_same_answer_pairs_outside_graph': sum(r['pair_counts']['within_answer_nonknn'] for r in one)}


# ---------------------------------------------------------------------------
# E.2  Reset costs by donor checkpoint (Table 3 in Section 4.2, donors defined in Appendix E.2)
# ---------------------------------------------------------------------------

def reset_costs_by_donor(ref: Path) -> dict:
    stats = pd.read_csv(ref / 'primary/surgery_stats.csv')
    stats['run'] = stats.activation.str.lower() + '_' + stats.task + '_s' + stats.seed.astype(str)
    stats = stats.set_index('run')
    metrics = pd.read_csv(ref / 'primary/training_metrics.csv.gz')
    metrics = metrics[metrics.depth == 1].set_index(['activation', 'task', 'seed', 'epoch']).test_accuracy

    def donor_accuracy(run, epoch):
        row = stats.loc[run]
        return float(metrics.loc[(row.activation, row.task, int(row.seed), int(epoch))])

    donors = {}
    for label, folder in [('memorization_plateau', 'donor_memplateau_cohort_20260421'),
                          ('nearest_0.8_t_grok', 'donor_fixed08_cohort_20260419')]:
        records = []
        for path in sorted((ref / 'evidence/interventions/raw' / folder).glob('*_surgery.csv')):
            rows = pd.read_csv(path).set_index('condition')
            base = float(rows.loc['base', 'test_acc'])
            records.append({'run': path.name.removesuffix('_surgery.csv'),
                            'donor_epoch': int(rows.loc['base', 'donor_epoch']),
                            'donor_accuracy': float(rows.loc['donor_pre', 'test_acc']),
                            'attention': base - float(rows.loc['reset_attn', 'test_acc']),
                            'mlp': base - float(rows.loc['reset_mlp', 'test_acc'])})
        donors[label] = pd.DataFrame(records).set_index('run')
    selected = pd.read_csv(ref / 'evidence/interventions/selected_donors.csv')
    selected['run'] = selected.act.str.lower() + '_' + selected.task + '_s' + selected.seed.astype(str)
    for label, key in [('coherence_window_start', 'gcs_window_start'), ('t_minus', 'equivariance_drop'),
                       ('random_window', 'random_window_start')]:
        rows = selected[selected.donor_label == key].set_index('run')
        donors[label] = pd.DataFrame({'donor_epoch': rows.donor_epoch, 'attention': rows.delta_attn, 'mlp': rows.delta_mlp})
    later = pd.read_csv(ref / 'source_data/round13_donors/per_run.csv')
    for label, key in [('attention_coherence_peak', 'attention_peak'), ('first_99_test_accuracy', 'first_test99'),
                       ('after_coherence_dip', 'after_dip')]:
        rows = later[later.donor == key]
        drops = rows.pivot(index='run_id', columns='condition', values='accuracy_drop')
        donors[label] = pd.DataFrame({'donor_epoch': rows.groupby('run_id').donor_epoch.first(),
                                      'attention': drops.reset_attn, 'mlp': drops.reset_mlp})
    for label, frame in donors.items():
        if len(frame) != 17 or set(frame.index) != set(stats.index):
            raise ValueError(f'{label}: expected the 17 addition and multiplication runs')
        frame['offset'] = frame.donor_epoch - stats.t_grok.reindex(frame.index)
        if 'donor_accuracy' not in frame:
            frame['donor_accuracy'] = [donor_accuracy(run, epoch) for run, epoch in frame.donor_epoch.items()]
        frame['from_t_minus'] = frame.donor_epoch - stats.t_minus.reindex(frame.index)
    if not np.allclose(donors['t_minus'].attention.sort_index(), stats.delta_attn.sort_index()):
        raise ValueError('t_minus donors disagree with primary/surgery_stats.csv')

    order = ['memorization_plateau', 'nearest_0.8_t_grok', 'coherence_window_start', 't_minus',
             'attention_coherence_peak', 'first_99_test_accuracy', 'after_coherence_dip']
    table = []
    for label in order:
        frame = donors[label]
        table.append({'donor': label, 'epochs_from_t_grok_median': median(frame.offset),
                      'donor_test_accuracy_median': median(frame.donor_accuracy),
                      'attention_mean': float(frame.attention.mean()), 'attention_median': median(frame.attention),
                      'mlp_mean': float(frame.mlp.mean()), 'mlp_median': median(frame.mlp),
                      'attention_costs_more': int((frame.attention > frame.mlp).sum()),
                      'costs_within_0.002': int(((frame.attention - frame.mlp).abs() < .002).sum()),
                      'later_than_t_minus': int((frame.from_t_minus > 0).sum()),
                      'same_as_t_minus': int((frame.from_t_minus == 0).sum())})
    peak = donors['attention_coherence_peak']
    first99 = donors['first_99_test_accuracy']
    random = donors['random_window']
    exceptions = random[~(random.attention > random.mlp)]
    late = random[random.offset >= 3500]
    return {
        'donor_table': table,
        'peak_donor_epochs_before_t_minus': sorted(int(-v) for v in peak.from_t_minus[peak.from_t_minus < 0]),
        'first_99_attention_cost_at_least_0.08': int((first99.attention >= .08).sum()),
        'random_window': {
            'attention_costs_more': int((random.attention > random.mlp).sum()),
            'epochs_from_t_grok_median': median(random.offset),
            'exceptions_before_t_grok': {
                'n': int((exceptions.offset < 0).sum()),
                'latest_offset': int(exceptions.offset[exceptions.offset < 0].max()),
                'mlp_costs_more': int((exceptions[exceptions.offset < 0].mlp > exceptions[exceptions.offset < 0].attention).sum())},
            'exceptions_after_t_grok': {
                'n': int((exceptions.offset > 0).sum()),
                'earliest_offset': int(exceptions.offset[exceptions.offset > 0].min()),
                'largest_cost': float(exceptions[exceptions.offset > 0][['attention', 'mlp']].max().max())},
            'donors_at_least_3500_after': {'n': len(late), 'largest_cost': float(late[['attention', 'mlp']].max().max())},
        },
    }


# ---------------------------------------------------------------------------
# E.3  Test accuracy at the MLP trough and unscaled scores
# ---------------------------------------------------------------------------

def trough_and_scores(ref: Path) -> dict:
    curves = pd.read_csv(ref / 'source_data/round12/schedule_raw_trajectories.csv')
    anchors = pd.read_csv(ref / 'source_data/round12/schedule_protocol_per_run.csv').set_index(KEYS)
    metrics = pd.read_csv(ref / 'primary/training_metrics.csv.gz').set_index(KEYS + ['epoch'])
    rows = []
    for key, group in curves.groupby(KEYS):
        group = group.sort_values('epoch')
        epochs, mlp, attention = group.epoch.to_numpy(), group.mlp.to_numpy(), group.attention.to_numpy()
        anchor = int(anchors.loc[key, 'grok_epoch'])
        pre = epochs <= anchor
        trough = int(np.argmin(mlp[pre]))
        logged = metrics.loc[(*key, int(epochs[trough]))]
        relative = epochs / max(anchor, 1)
        window = np.flatnonzero((relative >= .9) & (relative <= 1.1))
        rows.append(dict(zip(KEYS, key)) | {
            'trough_epoch': int(epochs[trough]),
            'test_accuracy_at_trough': float(logged.test_accuracy),
            'train_accuracy_at_trough': float(logged.train_accuracy),
            'mlp_initial': mlp[0], 'mlp_trough': mlp[pre][trough],
            'mlp_at_grok': mlp[int(np.argmin(np.abs(epochs - anchor)))], 'mlp_last': mlp[-1],
            'attention_initial': attention[0], 'attention_minimum_before_grok': attention[pre].min(),
            'attention_peak_near_grok': attention[window].max() if len(window) else np.nan,
            'attention_last': attention[-1]})
    data = pd.DataFrame(rows)
    if len(data) != 104:
        raise ValueError('Expected 104 runs')
    result = {'n': len(data),
              'test_accuracy_at_most_0.10': int((data.test_accuracy_at_trough <= .10).sum()),
              'test_accuracy_at_most_0.20': int((data.test_accuracy_at_trough <= .20).sum()),
              'train_accuracy_at_least_0.99': int((data.train_accuracy_at_trough >= .99).sum()),
              'test_accuracy_median': median(data.test_accuracy_at_trough), 'by_depth': {}}
    for depth, group in data.groupby('depth'):
        entry = {'n': len(group), 'test_accuracy_at_most_0.10': int((group.test_accuracy_at_trough <= .10).sum()),
                 'test_accuracy_median': median(group.test_accuracy_at_trough),
                 'mlp_gcs_medians': [median(group[c]) for c in ['mlp_initial', 'mlp_trough', 'mlp_at_grok', 'mlp_last']]}
        if depth == 1:
            entry['attention_gcs_medians'] = [median(group[c].dropna()) for c in [
                'attention_initial', 'attention_minimum_before_grok', 'attention_peak_near_grok', 'attention_last']]
        result['by_depth'][str(depth)] = entry
    return result


# ---------------------------------------------------------------------------
# The two runs stored as addition that are multiplication runs
# ---------------------------------------------------------------------------

def _cluster_bootstrap(data: pd.DataFrame) -> dict:
    """The released cluster bootstrap (gcs.reproduce.appendix.robustness), on a given table."""
    clusters = ['task', 'act', 'seed']
    rng = np.random.default_rng(20260426)
    draws = 5000
    for column, exclude_zero in [('lead_margin', False), ('mlp_u_margin', True), ('attn_rise_margin', True),
                                 ('slope_shift', False), ('pathway_gap', False)]:
        sub = data.dropna(subset=[column])
        sub = sub[sub[column] != 0] if exclude_zero else sub
        n = len(sub[clusters].drop_duplicates())
        for _ in range(2):
            rng.integers(0, n, size=(draws, n))
    result = {}
    for name, column in [('mlp', 'mlp_u_shape_hit'), ('attention', 'attn_peak_dip_hit')]:
        sub = data.dropna(subset=[column])
        groups = sub[clusters].drop_duplicates()
        values = [sub[(sub[clusters] == row).all(axis=1)][column].to_numpy(float) for _, row in groups.iterrows()]
        chosen = rng.integers(0, len(groups), size=(draws, len(groups)))
        sums = np.asarray([v.sum() for v in values])
        counts = np.asarray([len(v) for v in values])
        boot = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
        leave = [float(sub[sub[f] != v][column].mean()) for f in ['depth', 'task', 'act', 'seed'] for v in sub[f].unique()]
        result[name] = {'fraction': float(sub[column].mean()), 'ci025': float(np.quantile(boot, .025)),
                        'ci975': float(np.quantile(boot, .975)), 'min_leave_one_out': min(leave)}
    return result


def relabeled_runs(ref: Path, runs: list[dict]) -> dict:
    corrections = json.loads((DATA / 'task_corrections.json').read_text())['runs']
    directories = {c['historical_directory']: c['task'] for c in corrections}
    pairs = {'train': 3830, 'test': 8939}
    evidence = {}
    first_pass = {json.loads(gzip.open(p, 'rt').read())['run_id']: json.loads(gzip.open(p, 'rt').read())
                  for p in sorted((DATA / 'kernel_baselines_addition_labels').glob('*.json.gz'))}
    final = {r['run_id']: r for r in runs}
    pooled = lambda r: (r['train_acc'][-1] * pairs['train'] + r['test_acc'][-1] * pairs['test']) / sum(pairs.values())
    for item in corrections:
        run_id = item['run_id']
        evidence[run_id] = {'agreement_with_stored_task': pooled(first_pass[run_id]),
                            'agreement_with_corrected_task': pooled(final[run_id]),
                            'stored_task': first_pass[run_id]['task'], 'corrected_task': final[run_id]['task']}

    primary = statistics.primary(ref)
    anchors = pd.read_csv(ref / 'source_data/round12/schedule_protocol_per_run.csv').set_index(KEYS)
    per_run = pd.DataFrame(primary['per_run'])
    per_run['source'] = [anchors.loc[tuple(r[k] for k in KEYS), 'source'] for r in primary['per_run']]

    def by_task(frame):
        return {task: {'n': len(g), 'attention_rise_fall': int(g.attention_rise_dip.sum()),
                       'mlp_fall_recovery': int(g.mlp_fall_recovery.sum()),
                       'joint': int((g.attention_rise_dip & g.mlp_fall_recovery).sum())}
                for task, g in frame.groupby('task')}

    def by_depth(frame):
        return {str(d): [int(g.attention_rise_dip.sum()), int(g.mlp_fall_recovery.sum()),
                         int((g.attention_rise_dip & g.mlp_fall_recovery).sum()), len(g)]
                for d, g in frame.groupby('depth')}

    corrected = per_run.copy()
    mask_runs = corrected.source.isin(directories)
    if int(mask_runs.sum()) != len(corrections):
        raise ValueError('Could not locate the runs to relabel')
    corrected.loc[mask_runs, 'task'] = corrected.loc[mask_runs, 'source'].map(directories)

    robustness = pd.read_csv(ref / 'evidence/narrative/robustness_per_run.csv')
    relabeled = robustness.copy()
    mask = relabeled.base.isin(directories)
    if int(mask.sum()) != len(corrections):
        raise ValueError('Could not locate the runs to relabel in the bootstrap table')
    relabeled.loc[mask, 'task'] = relabeled.loc[mask, 'base'].map(directories)
    grok = {}
    for depth, activation, seed in sorted({(r.depth, r.activation, r.seed) for r in per_run[mask_runs].itertuples()}):
        same = per_run[(per_run.depth == depth) & (per_run.activation == activation) & (per_run.seed == seed)]
        grok[str(depth)] = {'relabeled': int(same[same.source.isin(directories)].grok_epoch.iloc[0]),
                            'listed_as_corrected_task': int(same[~same.source.isin(directories)
                                                                 & same.task.isin(set(directories.values()))].grok_epoch.iloc[0])}
    return {'evidence': evidence, 'grok_epochs': grok,
            'by_task_proceedings': by_task(per_run), 'by_task_arxiv': by_task(corrected),
            'counts_by_depth_unchanged': by_depth(per_run) == by_depth(corrected),
            'bootstrap_proceedings': _cluster_bootstrap(robustness), 'bootstrap_arxiv': _cluster_bootstrap(relabeled)}


# ---------------------------------------------------------------------------

def compute(root: Path = ROOT) -> dict:
    ref = root / 'results/reference'
    runs = load_kernel_runs()
    return {'E1_kernel_comparison': kernel_comparison(runs), 'E2_reset_costs_by_donor': reset_costs_by_donor(ref),
            'E3_trough_and_scores': trough_and_scores(ref), 'E3_answer_sharing': answer_sharing(runs),
            'relabeled_runs': relabeled_runs(ref, runs)}


def verify_data() -> list[str]:
    records = json.loads((DATA / 'manifest.json').read_text())['files']
    errors = []
    for record in records:
        path = DATA / record['path']
        if not path.is_file():
            errors.append(f"missing: {record['path']}")
        elif path.stat().st_size != record['size'] or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            errors.append(f"checksum mismatch: {record['path']}")
    listed = {r['path'] for r in records}
    present = {str(p.relative_to(DATA)) for p in DATA.rglob('*') if p.is_file()} - {'manifest.json', 'LICENSE'}
    errors += [f'not in manifest: {p}' for p in sorted(present - listed)]
    return errors


def lookup(result, dotted: str):
    value = result
    for part in dotted.split('/'):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def check(result: dict) -> list[str]:
    """Compare with the printed values: a rounded number, an exact count or an upper bound."""
    errors = []
    for entry in json.loads((DATA / 'expected.json').read_text())['values']:
        value = lookup(result, entry['key'])
        if 'at_most' in entry:
            ok, printed = float(value) <= entry['at_most'], f"at most {entry['at_most']}"
        elif 'decimals' in entry:
            printed = entry['printed']
            ok = abs(float(value) * entry.get('scale', 1) - printed) <= .5 * 10 ** -entry['decimals'] + 1e-9
        else:
            printed = entry['printed']
            ok = value == printed
        if not ok:
            errors.append(f"{entry['where']}: {entry['key']} is {value!r}, printed {printed!r}")
    return errors


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def report(result: dict) -> str:
    kernel, donors = result['E1_kernel_comparison']['by_depth'], result['E2_reset_costs_by_donor']
    lines = ['Table 17. Runs meeting fall-and-recovery (recovery read at t_grok / at the maximum)',
             f"{'':28}{'1 layer':>14}{'2 layers':>14}{'3 layers':>14}"]
    for name, label in [('mlp_gcs', 'MLP GCS'), ('kernel_cosine', 'Kernel cosine'), ('stiffness_cosine', 'Stiffness cosine')]:
        cells = [f"{kernel[d][name]['recovery_at_grok']}/{kernel[d]['n']} / {kernel[d][name]['recovery_at_maximum']}/{kernel[d]['n']}"
                 for d in '123']
        lines.append(f'{label:28}' + ''.join(f'{c:>14}' for c in cells))
    for name, label in [('mlp_gcs', 'Recovered share, MLP GCS'), ('kernel_cosine', 'Recovered share, kernel')]:
        lines.append(f'{label:28}' + ''.join(f"{kernel[d][name]['recovered_share_median']:>14.2f}" for d in '123'))
    lines.append(f"{'First-difference correlation':28}" + ''.join(f"{kernel[d]['first_difference_correlation_median']:>14.3f}" for d in '123'))
    lines += ['', 'Table 3. Reset costs by donor checkpoint, mean (median) over 17 runs',
              f"{'donor':26}{'epochs':>8}{'test acc':>10}{'attention':>16}{'MLP':>16}{'attn > MLP':>12}"]
    for row in donors['donor_table']:
        lines.append(f"{row['donor']:26}{row['epochs_from_t_grok_median']:>8.0f}{row['donor_test_accuracy_median']:>10.3f}"
                     f"{row['attention_mean']:>9.3f} ({row['attention_median']:.3f})"
                     f"{row['mlp_mean']:>9.3f} ({row['mlp_median']:.3f}){row['attention_costs_more']:>9}/17")
    trough, relabel = result['E3_trough_and_scores'], result['relabeled_runs']
    lines += ['', f"Test accuracy at the MLP trough is at most 10% in {trough['test_accuracy_at_most_0.10']}/{trough['n']} runs "
                  f"(median {100 * trough['test_accuracy_median']:.1f}%).",
              f"Same-answer share of neighbor pairs, one-layer runs: median {100 * result['E3_answer_sharing']['one_layer']['median']:.1f}%.",
              '', 'Table 10 (Table 9 of the proceedings version) with the two runs counted as multiplication (attention, MLP, joint):']
    for task in ['add', 'sub', 'mul', 'div']:
        new, old = relabel['by_task_arxiv'][task], relabel['by_task_proceedings'][task]
        cell = lambda r: f"{r['attention_rise_fall']}/{r['n']}, {r['mlp_fall_recovery']}/{r['n']}, {r['joint']}/{r['n']}"
        lines.append(f'  {task}: {cell(new)}' + ('' if new == old else f'   (proceedings version: {cell(old)})'))
    new, old = relabel['bootstrap_arxiv']['attention'], relabel['bootstrap_proceedings']['attention']
    lines.append(f"Attention criterion, cluster bootstrap: {new['fraction']:.3f} [{new['ci025']:.3f}, {new['ci975']:.3f}]"
                 f"   (proceedings version: [{old['ci025']:.3f}, {old['ci975']:.3f}])")
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', type=Path, help='Directory for appendix_e.json and the two tables as CSV')
    parser.add_argument('--check', action='store_true', help='Verify checksums and compare with the printed values')
    args = parser.parse_args(argv)
    if args.check:
        errors = verify_data()
        if errors:
            raise SystemExit('\n'.join(errors))
    result = _clean(compute())
    print(report(result))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'appendix_e.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        rows = []
        for depth, row in result['E1_kernel_comparison']['by_depth'].items():
            flat = {'depth': depth, 'n': row['n']}
            for name in CURVES:
                flat |= {f'{name}_{k}': v for k, v in row[name].items()}
            flat |= {f'kernel_label_alignment_{k}': v for k, v in row['kernel_label_alignment'].items()}
            flat['first_difference_correlation_median'] = row['first_difference_correlation_median']
            rows.append(flat)
        pd.DataFrame(rows).to_csv(args.output / 'kernel_comparison.csv', index=False)
        pd.DataFrame(result['E2_reset_costs_by_donor']['donor_table']).to_csv(args.output / 'reset_costs_by_donor.csv', index=False)
    if args.check:
        errors = check(result)
        if errors:
            raise SystemExit('\n' + '\n'.join(errors))
        count = len(json.loads((DATA / 'expected.json').read_text())['values'])
        print(f'\nChecked {count} printed values and the data checksums: all match.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
