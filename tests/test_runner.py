import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


def runner():
    try:
        return importlib.import_module('gcs.runner')
    except ModuleNotFoundError:
        pytest.fail('Standalone train/analyze runner is not implemented')


def tiny_config():
    return dict(p=7,fraction=.3,seed=42,task='add',num_layers=1,d_vocab=8,d_model=8,
                d_mlp=16,d_head=4,num_heads=2,n_ctx=3,act_type='GeLU',use_ln=False,
                total_epochs=3,lr=.001,weight_decay=1.,record_frequency=1,
                analysis_N=8,analysis_k=3,analysis_d=2)


def test_train_save_load_analyze_and_no_overwrite(tmp_path):
    m = runner()
    torch.set_num_threads(1)
    result = m.train(tiny_config(), tmp_path/'run', device='cpu')
    initial, cfg = m.load_model(tmp_path/'run/initial.pth', device='cpu')
    final, _ = m.load_model(Path(result['final_checkpoint']), device='cpu')
    assert next(final.parameters()).dtype == torch.float64
    assert not torch.equal(initial.embed.W_E, final.embed.W_E)
    scores = m.analyze(Path(result['final_checkpoint']), tmp_path/'analysis', device='cpu')
    assert set(scores['gcs']) == {'overall_path','attention_path','mlp_path'}
    assert all(np.isfinite(x) for x in scores['gcs'].values())
    with pytest.raises(FileExistsError):
        m.train(tiny_config(), tmp_path/'run', device='cpu')


def test_reset_changes_only_selected_component(tmp_path):
    m = runner()
    torch.set_num_threads(1)
    result = m.train(tiny_config(), tmp_path/'run', device='cpu')
    host, _ = m.load_model(Path(result['final_checkpoint']),device='cpu')
    donor, _ = m.load_model(tmp_path/'run/initial.pth',device='cpu')
    changed = m.reset_component(host, donor, 'attention')
    host_state, donor_state = host.state_dict(), donor.state_dict()
    for key, value in changed.state_dict().items():
        expected = donor_state[key] if '.attn.W_' in key else host_state[key]
        torch.testing.assert_close(value, expected, rtol=0,atol=0)


def test_frozen_mlp_receives_neither_gradient_nor_weight_decay(tmp_path):
    m = runner()
    torch.set_num_threads(1)
    result = m.train(tiny_config(), tmp_path/'run', device='cpu')
    outcome = m.continue_fixed(Path(result['final_checkpoint']),tmp_path/'run/initial.pth',
        tmp_path/'branch',component='mlp',updates=3,record_frequency=1,device='cpu')
    assert outcome['frozen_exact']
    assert outcome['completed_updates'] == 3
    assert outcome['trainable_parameters_changed']


def test_paper_protocol_emits_requested_epochs_and_geometry(tmp_path,monkeypatch):
    import pickle
    monkeypatch.setenv('MPLBACKEND','Agg')
    monkeypatch.setenv('MPLCONFIGDIR',str(tmp_path/'mpl'))
    torch.set_num_threads(1)
    config=tiny_config()
    schedule={'checkpoint_epochs':[0,1,2], 'gcs_epochs':[0,2]}
    try:
        from gcs.primary import train_primary
    except ModuleNotFoundError:
        pytest.fail('Primary training does not yet preserve the integrated geometry protocol')
    result=train_primary(config,schedule,tmp_path/'paper',device='cpu')
    with (tmp_path/'paper/gcs_results.pkl').open('rb') as f: scores=pickle.load(f)
    assert scores['epochs']==[0,2]
    assert all(np.isfinite(scores['path_gcs_scores'][k]).all() for k in ['overall_path','attention_path','mlp_path'])
    assert (tmp_path/'paper/final_geometry.pkl').is_file()
    assert result['measurement_layer']==0
    with pytest.raises(FileExistsError):
        train_primary(config,schedule,tmp_path/'paper',device='cpu')


def test_primary_multilayer_canonical_outputs_measure_last_block(tmp_path,monkeypatch):
    import pickle
    from gcs.primary import train_primary
    monkeypatch.setenv('MPLBACKEND','Agg');torch.set_num_threads(1)
    config=dict(tiny_config(),num_layers=2)
    train_primary(config,{'checkpoint_epochs':[0,1,2],'gcs_epochs':[0,2]},tmp_path/'run')
    scores=pickle.loads((tmp_path/'run/gcs_results.pkl').read_bytes())['path_gcs_scores']
    np.testing.assert_array_equal(scores['attention_path'],scores['layer1_attention_path'])
    canonical=pickle.loads((tmp_path/'run/final_geometry.pkl').read_bytes())
    last=pickle.loads((tmp_path/'run/final_geometry_layer1.pkl').read_bytes())
    np.testing.assert_array_equal(canonical['X_sample'],last['X_sample'])


def test_staged_primary_retains_post_update_boundary_and_restarts_optimizer(tmp_path,monkeypatch):
    from gcs.primary import train_primary
    monkeypatch.setenv('MPLBACKEND','Agg');torch.set_num_threads(1)
    config=dict(tiny_config(),total_epochs=6,record_frequency=2)
    schedule={'checkpoint_epochs':[0,2,3,4,5],'gcs_epochs':[0,2,4],'training_stages':[4,6]}
    result=train_primary(config,schedule,tmp_path/'staged')
    before,_=runner().load_model(tmp_path/'staged/checkpoints/gelu_epoch_00003.pth')
    after,_=runner().load_model(tmp_path/'staged/checkpoints/gelu_epoch_00004.pth')
    for k,v in before.state_dict().items():torch.testing.assert_close(v,after.state_dict()[k],atol=0,rtol=0)
    assert result['training_stages']==[4,6]
    assert result['optimizer_restarts']==1
    import pickle
    with (tmp_path/'staged/training_metrics.pkl').open('rb') as stream:
        metrics = pickle.load(stream)
    for field in ['norms', 'norms_attn', 'norms_mlp']:
        assert len(metrics[field]) == len(metrics['log_steps']) == 3
    continuous=runner().train(config,tmp_path/'continuous')
    a,_=runner().load_model(Path(result['final_checkpoint']))
    b,_=runner().load_model(Path(continuous['final_checkpoint']))
    assert any(not torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())


def test_all_primary_manifests_have_executable_stage_schedules():
    import json
    from gcs.primary import plan_stages
    root=Path(__file__).resolve().parents[1]
    rows=json.loads((root/'manifests/primary_runs.json').read_text())
    plans=[plan_stages(json.loads((root/r['config']).read_text()),r)for r in rows]
    assert len(plans)==104
    assert sum(len(p)>1 for p in plans)==7


def test_shared_split_stream_is_opt_in_and_preserves_examples():
    from gcs.core.data import create_data
    cfg = dict(p=7, fraction=.3, seed=42, device='cpu', task='div')
    train, test = create_data(**cfg)
    before = torch.random.get_rng_state()
    old_train, old_test = create_data(**cfg, legacy_split_rng=True)
    after = torch.random.get_rng_state()
    assert train.indices == old_train.indices and test.indices == old_test.indices
    torch.manual_seed(42)
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.randperm(7 * 6)
    assert torch.equal(torch.random.get_rng_state(), after)


@pytest.mark.parametrize('settings', [
    {'optimizer': 'SGD'}, {'betas': [.1,.3]}, {'grad_clip': 1e-6},
])
def test_optimizer_options_affect_updates(tmp_path, settings):
    api = runner()
    cfg = tiny_config()
    def weights(name, options):
        result = api.train(dict(cfg, **options), tmp_path/name)
        model, _ = api.load_model(Path(result['final_checkpoint']))
        return model.state_dict()
    base, changed = weights('base', {}), weights('changed', settings)
    assert not torch.equal(base['embed.W_E'], changed['embed.W_E'])


def test_named_run_resolves_archived_indices_and_training_task():
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    rows = json.loads((root/'manifests/primary_runs.json').read_text())
    samples = json.loads((root/'configs/reference_indices.json').read_text())
    assert set(samples) == {r['run_id'] for r in rows}
    configs = {r['run_id']: json.loads((root/r['config']).read_text()) for r in rows}
    assert sum(bool(cfg.get('record_after_update')) for cfg in configs.values()) == 14
    assert sum(cfg.get('reference_epoch') == 20000 for cfg in configs.values()) == 3
    for rid, cfg in configs.items():
        idx = samples[rid]
        size = cfg['p'] * (cfg['p'] - int(cfg['task'] == 'div'))
        assert len(idx) == len(set(idx)) == cfg['analysis_N']
        assert min(idx) >= 0 and max(idx) < int(cfg['fraction'] * size)
        if rid.endswith('add_s777') and cfg['num_layers'] > 1:
            assert cfg['lr'] == .0005
            assert cfg['task'] == ('mul' if 'relu' in rid else 'add')
            assert cfg['weight_decay'] == (1.5 if rid == '2l_gelu_add_s777' else 1.)
            clip = cfg['num_layers'] == 3 or rid == '2l_gelu_add_s777'
            assert cfg.get('grad_clip') == (1. if clip else None)
    rid = '3l_relu_add_s777'
    command = [sys.executable, str(root/'scripts/train.py'), '--run', rid, '--dry-run']
    resolved = json.loads(subprocess.check_output(command))['config']
    assert resolved['legacy_split_rng'] and resolved['reference_indices'] == samples[rid]
    assert resolved['task'] == 'mul' and resolved['reference_epoch'] == 20000


def test_post_update_weights_and_earlier_reference(tmp_path):
    import pickle
    from gcs.primary import train_primary
    from gcs.analysis.geometry import sample_data_points

    torch.set_num_threads(1)
    cfg = dict(tiny_config(), num_layers=2, record_after_update=True, legacy_split_rng=True,
               reference_indices=list(range(7, -1, -1)), reference_epoch=0)
    run = tmp_path / 'paper'
    train_primary(cfg, {'checkpoint_epochs': [0, 1, 2], 'gcs_epochs': [0, 1]}, run)
    regular = dict(cfg, record_after_update=False)
    runner().train(regular, tmp_path / 'pre')
    for ep in (0, 1):
        saved = torch.load(run/'checkpoints'/f'gelu_epoch_{ep:05d}.pth', weights_only=False)
        assert saved['completed_updates'] == ep + 1
        if ep == 0:
            following = torch.load(tmp_path/'pre/checkpoints/gelu_epoch_00001.pth', weights_only=False)
            for name, w in saved['model_state_dict'].items():
                torch.testing.assert_close(w, following['model_state_dict'][name], rtol=0, atol=0)
    assert torch.load(run/'initial.pth', weights_only=False)['completed_updates'] == 0
    metrics = pickle.loads((run/'training_metrics.pkl').read_bytes())
    pre = pickle.loads((tmp_path/'pre/training_metrics.pkl').read_bytes())
    assert metrics['train_accuracies'] == pre['train_accuracies']
    assert metrics['test_losses'][:2] == pre['test_losses'][1:]
    geometry = pickle.loads((run/'final_geometry.pkl').read_bytes())
    ref, _ = runner().load_model(run/'checkpoints/gelu_epoch_00000.pth')
    train, _ = runner().dataset(cfg)
    states, prompts = sample_data_points(ref, train, 8, 'cpu', sample_indices=cfg['reference_indices'])
    torch.testing.assert_close(geometry['X_sample'], states)
    torch.testing.assert_close(geometry['X_prompts'], prompts)
    with pytest.raises(ValueError):
        sample_data_points(ref, train, 8, 'cpu', sample_indices=[0] * 8)


def test_uniform_attention_loaders_and_normalized_paths(tmp_path):
    from gcs.analysis.paths import create_path_forward_function
    from gcs.legacy import checkpoint_surgery_modular, reanalyze_gcs

    cfg = dict(tiny_config(), num_layers=2, use_ln=True, attention_rate=0.)
    ckpt = Path(runner().train(cfg, tmp_path / 'uniform')['final_checkpoint'])
    original, _ = runner().load_model(ckpt)
    prompts = torch.tensor([[1, 2, 7], [2, 1, 7]])
    for loader in (checkpoint_surgery_modular, reanalyze_gcs):
        loaded = loader.load_checkpoint(ckpt, 'cpu')[0]
        assert loaded.attention_rate == 0.
        torch.testing.assert_close(loaded(prompts), original(prompts))
    cache = {}
    original.cache_all(cache, incl_bwd=False)
    original(prompts)
    embedding = original.embed(prompts)
    for hook in ('hook_attn_out', 'hook_mlp_out', 'hook_resid_post'):
        start = 'hook_resid_mid' if hook == 'hook_mlp_out' else 'hook_resid_pre'
        expected = cache['blocks.1.' + hook][:, -1, :].clone()
        path = create_path_forward_function(original, start, hook, target_layer=1)
        torch.testing.assert_close(path(embedding), expected)
