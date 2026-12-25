import importlib
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def module():
    try:return importlib.import_module('gcs.reproduce.appendix')
    except ModuleNotFoundError:pytest.fail('Appendix narrative reducers are not implemented')


def test_truncation_and_non_grok_cohorts_do_not_merge():
    result=module().reproduce('app_endpoints',ROOT/'results/reference')
    assert result['truncated']['n']==24
    assert result['truncated']['combined_signature']==2
    assert result['non_grok']['n']==7


def test_recovery_preserves_short_budgets():
    result=module().reproduce('app_interventions',ROOT/'results/reference')
    assert result['recovery']['reset_attn']['median_updates']==20
    assert result['recovery']['reset_mlp']['median_updates']==1


def test_order_uses_signed_upturn_lag():
    result=module().reproduce('app_order',ROOT/'results/reference')
    assert [r['attention_first'] for r in result['by_depth']]==[33,24,11]


def test_reference_counts_distinguish_each_path_from_joint():
    result=module().reproduce('app_reference_variants',ROOT/'results/reference')
    assert sorted((r['n'],r['mlp_recovery']) for r in result['task_references'].values()) == [(34,19),(35,30),(68,37)]
    assert result['shuffled']['attention']==10
    assert result['shuffled']['mlp']==10
    assert result['shuffled']['joint']==8
    assert result['earlier']['block_upturn_before_grok']=={'original':8,'alternative':4}


def test_prompt_source_counts_are_recomputed_from_recovered_trajectories():
    result=module().reproduce('app_reference_variants',ROOT/'results/reference')
    assert 'prompt_sources' in result, 'Recovered prompt-source evidence is not included'
    pilot=result['prompt_sources']
    assert pilot['n_outputs']==36
    assert {k:(v['n'],v['attention'],v['mlp'],v['joint'])
            for k,v in pilot['by_split'].items()} == {
                'train':(12,12,12,12), 'test':(12,11,12,11), 'full_grid':(12,10,12,10)}
    assert len(pilot['per_run'])==36


@pytest.mark.parametrize('damage', ['missing_run', 'duplicate_run', 'truncated_trajectory'])
def test_prompt_source_rejects_incomplete_or_duplicated_cohorts(tmp_path, damage):
    import json
    import shutil
    assert hasattr(module(), 'prompt_sources'), 'Prompt-source reducer is missing'
    source=ROOT/'results/reference/evidence/prompt_sources'
    dest=tmp_path/'evidence/prompt_sources'
    shutil.copytree(source,dest)
    path=dest/'trajectories.json'
    rows=json.loads(path.read_text())
    if damage=='missing_run':rows.pop()
    elif damage=='duplicate_run':rows[-1]=rows[0]
    else:rows[0]['path_gcs_scores']['attention_path'].pop()
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):module().prompt_sources(tmp_path)


def test_prompt_source_counts_change_when_the_test_split_trajectory_changes(tmp_path):
    import json
    import shutil
    assert hasattr(module(), 'prompt_sources'), 'Prompt-source reducer is missing'
    dest=tmp_path/'evidence/prompt_sources'
    shutil.copytree(ROOT/'results/reference/evidence/prompt_sources',dest)
    path=dest/'trajectories.json'
    rows=json.loads(path.read_text())
    for row in rows:
        if row['prompt_source']=='test':
            row['path_gcs_scores']['attention_path']=[1.0]*len(row['epochs'])
    path.write_text(json.dumps(rows))
    result=module().prompt_sources(tmp_path)['by_split']
    assert result['test']=={'n':12,'attention':0,'mlp':12,'joint':0}
    assert result['train']['attention']==12
    assert result['full_grid']['attention']==10


def test_threshold_sweep_and_reported_selector_uncertainty_are_recomputed():
    ref=ROOT/'results/reference'
    robust=module().reproduce('app_robustness',ref)
    assert robust['threshold_sweep']['joint_range']==[88,97]
    attn = robust['summary']['attn_peak_dip_hit']
    assert (round(attn['ci025'], 3), round(attn['ci975'], 3)) == (0.850, 0.952)
    selectors=module().reproduce('app_selectors',ref)
    ci=selectors['six_seed_attention_ci']
    assert ci['test_accuracy_rise']['median_ci']==pytest.approx([.830,.950],abs=.0005)
    assert ci['attention_equivariance_drop']['median_ci']==pytest.approx([.934,.975],abs=.0005)
    offsets=selectors['six_seed_proximity_windows']
    assert {r['n']for r in offsets}=={71}
    assert [min(r['median_abs_start_gap']for r in offsets),max(r['median_abs_start_gap']for r in offsets)]==[3200,5600]
    assert all(r['median_jaccard']==0 for r in offsets)
    assert max(r['median_center_shift']for r in selectors['geometry_sensitivity'])==2400
    assert selectors['grok_free']['null_rates']['gcs']['P1']==pytest.approx(.111,abs=.001)
    measurement=module().reproduce('app_measurement',ref)
    assert measurement['procrustes_shape']=={'n':8,'cosine_pre':6,'procrustes_pre':0,'procrustes_fall':8,'procrustes_post_recovery':6}


def test_algebra_endpoints_include_the_non_grokking_planned_run():
    result=module().reproduce('app_interventions',ROOT/'results/reference')['task_algebra']
    assert result['endpoints']['commutative']['n']==18
    assert result['endpoints']['noncommutative']['n']==18
    assert result['endpoints']['commutative']['maximum']==pytest.approx(.026,abs=.0005)
    assert result['p97']['reset_accuracies']['reset_attn']==pytest.approx(.0439,abs=.00005)
    assert result['p97']['site_swap']['mlp_out']==pytest.approx(.0817,abs=.00005)


def test_precision_and_reference_changes_are_separate():
    order = module().reproduce('app_order', ROOT / 'results/reference')
    audit = order['sensitivity']
    assert audit['sources'] == {'March': 5185, 'December': 9477}
    assert audit['checkpoints'] == 14662
    assert audit['attention_abs_gt_1'] == 74 and len(audit['affected_runs']) == 7
    assert audit['mlp_max_abs'] < .01
    assert audit['batched_vs_pairwise']['checkpoints'] == 10777
    assert audit['batched_vs_pairwise']['larger_by_gt_1'] == 98
    assert audit['changed_flags_on_nine_threshold_pairs'] == []
    counts = audit['counts']
    assert counts['archive'] == counts['float64']
    assert counts['archive']['joint'] == 93
    assert len(audit['endpoint_runs']) == 3
    assert counts['endpoint_reference'] == dict(attention=93, mlp=103, joint=92,
                                                attention_early=96, mlp_late=60)
    assert audit['float64_attention_first'] == {'1': 33, '2': 24, '3': 10}
    assert audit['float64_median_signed_lag']['1'] == 5000
    assert audit['float64_pooled_median_signed_lag'] == 1200
    changes = [r for r in audit['upturn_changes'] if r['order_changed']]
    assert len(changes) == 1 and changes[0]['run'] == '3l_relu_sub_s123'
    for row in order['null_summary_float64']['results'].values():
        assert row['3']['observed'] == 10


def test_scope_distinguishes_s5_thresholds_and_control_subset():
    ref = ROOT / 'results/reference'
    s5 = module().reproduce('app_scope', ref)['s5']
    assert (s5['total'], s5['grok'], s5['joint'], s5['original_report']) == (9, 5, 5, 4)
    for rule in ('earlier', 'union'):
        assert s5['joint_by_rule_and_threshold'][rule + '_0.05'] == 5
        assert s5['joint_by_rule_and_threshold'][rule + '_0.10'] == 4
    control = module().reproduce('app_endpoints', ref)['non_grok']['below_half']
    assert control['n'] == 6 and len(control['rescored']) == 4
    assert control['archive'] == dict(early_mlp=0, late_attention=4, both=0)
    assert control['with_rescored'] == dict(early_mlp=1, late_attention=4, both=0)
