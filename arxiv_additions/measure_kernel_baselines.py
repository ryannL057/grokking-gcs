#!/usr/bin/env python3
"""Parameter-gradient quantities for one run, on the checkpoints, inputs and reference used for its GCS.

This script produced the files in ``arxiv_additions/appendix_e_data/kernel_baselines`` (Appendix E.1 of the
unpublished extended draft). It needs the model dependencies and a run's saved checkpoints, reference geometry
and GCS scores, which are not bundled. Place the run under ``<data-root>/<historical_directory>``
as listed in ``manifests/primary_runs.json``.

    python arxiv_additions/measure_kernel_baselines.py --data-root data \
        --exp-dir experiments/gelu_1layer_add_p113_s42_20260301_041540 --run-id 1l_gelu_add_s42 \
        --t-grok 7800 --config configs/primary/1l_gelu_add_s42.json --out outputs/kernel_baselines

For each scored checkpoint it records, for the measured block:
  A. the alignment of input-derivative responses (Eq. 6) over neighbor pairs, same-answer pairs and
     different-answer pairs, the recomputed GCS, and the effective mode count of the all-pairs matrix;
  B. for the attention and the MLP parameters, the cosine of per-example gradients over the same
     groups of pairs and the centered alignment with the one-hot answer kernel, for three gradients:
     ``trace`` (all logits, through random output projections), ``logit`` (the correct-class logit)
     and ``loss`` (the cross-entropy loss, as in stiffness).
"""
import argparse, json, pickle, re, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gcs.runner import load_model, dataset
from gcs.analysis.paths import create_path_forward_function, get_path_definitions
from gcs.analysis.batched_gcs import compute_batched_transformed_bases
from gcs.analysis.gmn_tsa import summarize_coherence_matrix, _iter_union_edges
from gcs.core.data import _compute_modular_division

REPOSITORY = Path(__file__).resolve().parents[1]


def geometry_path(exp, L):
    """For deeper runs the historical final_geometry.pkl is a layer-0 alias (docs/methods.md); the measured
    last block is final_geometry_layer{L}.pkl when that file exists. One-layer runs only have final_geometry.pkl."""
    for cand in (exp / f'final_geometry_layer{L}.pkl', exp / 'final_geometry.pkl'):
        if cand.exists(): return cand
    raise FileNotFoundError(f'no reference geometry in {exp}')


def load_pickle(path, device):
    """pickle.load with CUDA storages mapped to `device` (some archives were written on cuda:2)."""
    import io
    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch.storage' and name == '_load_from_bytes':
                return lambda b: torch.load(io.BytesIO(b), map_location=device, weights_only=False)
            return super().find_class(module, name)
    with open(path, 'rb') as f:
        return U(f).load()


def answers_for(prompts: torch.Tensor, task: str, p: int) -> torch.Tensor:
    a, b = prompts[:, 0].long().cpu(), prompts[:, 1].long().cpu()
    if task == 'add': return (a + b) % p
    if task == 'sub': return (a - b) % p
    if task == 'mul': return (a * b) % p
    if task == 'div': return _compute_modular_division(a, b, p)
    raise ValueError(task)


def effective_modes(matrix: torch.Tensor) -> float:
    ev = np.abs(np.linalg.eigvals(matrix.detach().cpu().numpy()))
    q = ev / ev.sum()
    q = q[q > 1e-12]
    return float(2 ** (-(q * np.log2(q)).sum()))


def pair_summary(S: torch.Tensor, masks: dict) -> dict:
    out = {}
    for name, m in masks.items():
        n = int(m.sum())
        out[name] = float(S[m].mean()) if n else None
    return out


def linear_cka(K: torch.Tensor, L: torch.Tensor) -> float:
    n = K.shape[0]
    H = torch.eye(n, dtype=K.dtype, device=K.device) - 1.0 / n
    Kc, Lc = H @ K @ H, H @ L @ H
    return float((Kc * Lc).sum() / (torch.linalg.norm(Kc) * torch.linalg.norm(Lc)))


def per_example_grads(native, params, group_names, tokens, labels, kind, proj=None):
    """Per-example gradients of the correct-class logit ('logit') or the cross-entropy ('loss')
    with respect to one parameter group, as a [N, P] matrix. Tries torch.func.vmap, falls back to a loop."""
    from torch.func import functional_call, grad, vmap
    sub = {k: params[k] for k in group_names}
    rest = {k: v for k, v in params.items() if k not in sub}

    def scalar(s, x, y):
        logits = functional_call(native, {**rest, **s}, (x.unsqueeze(0),))[0, -1]
        if kind == 'logit':
            return logits[y]
        if kind == 'proj':
            return logits @ proj
        return F.cross_entropy(logits.unsqueeze(0), y.unsqueeze(0))

    try:
        g = vmap(grad(scalar), in_dims=(None, 0, 0))(sub, tokens, labels)
        return torch.cat([g[k].reshape(tokens.shape[0], -1) for k in group_names], dim=1), 'vmap'
    except Exception as e:  # noqa: BLE001
        rows = []
        for i in range(tokens.shape[0]):
            gi = grad(scalar)(sub, tokens[i], labels[i])
            rows.append(torch.cat([gi[k].reshape(-1) for k in group_names]))
        return torch.stack(rows), f'loop ({type(e).__name__})'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-root', type=Path, default=Path('data'), help='directory holding the saved runs')
    ap.add_argument('--exp-dir', required=True, help="the run's historical_directory, relative to --data-root")
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--t-grok', type=int, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default='outputs/kernel_baselines')
    ap.add_argument('--projections', type=int, default=16)
    ap.add_argument('--config', help='config json relative to the repository root, used when the run has no config.pkl')
    ap.add_argument('--max-checkpoints', type=int, help='smoke test: score only the first n checkpoints')
    args = ap.parse_args()
    t0 = time.time()
    exp = args.data_root.resolve() / args.exp_dir
    device = args.device
    out_path = Path(args.out) / f'{args.run_id}.json'

    if (exp / 'config.pkl').exists():
        config = pickle.load(open(exp / 'config.pkl', 'rb')); config_source = 'config.pkl'
    else:
        config = json.load(open(REPOSITORY / args.config)); config_source = args.config
    config = dict(config, device=device)
    task, p, L = config['task'], int(config['p']), int(config['num_layers']) - 1
    saved_file = None
    for cand in ('gcs_results_union.pkl', 'training_metrics_final_geo_union.pkl', 'gcs_results.pkl', 'training_metrics_final_geo.pkl'):
        if (exp / cand).exists(): saved_file = exp / cand; break
    saved = load_pickle(saved_file, device)
    if 'gcs_steps_final_geo' in saved: saved = dict(epochs=list(saved['gcs_steps_final_geo']), **saved['path_gcs_scores_final_geo'])
    elif 'path_gcs_scores' in saved and 'mlp_path' not in saved: saved = dict(saved, **saved['path_gcs_scores'])
    if L > 0 and f'layer{L}_mlp_path' in saved:            # deeper named runs: unprefixed keys are the layer-0 alias
        saved = dict(saved, **{k: saved[f'layer{L}_{k}'] for k in ('attention_path', 'mlp_path', 'overall_path')})
    geometry = load_pickle(geometry_path(exp, L), device)
    rec_geometry = geometry_path(exp, L).name

    files = {int(m.group(1)): f for f in (exp / 'checkpoints').iterdir()
             if (m := re.search(r'_epoch_(\d+)\.pth$', f.name))}
    final_epoch = max(files)
    epochs = [e for e in saved['epochs'] if e in files]
    if final_epoch not in epochs: epochs.append(final_epoch)
    if args.max_checkpoints: epochs = epochs[:args.max_checkpoints]
    saved_by_epoch = {e: {k: saved[k][i] for k in ('attention_path', 'mlp_path', 'overall_path')}
                      for i, e in enumerate(saved['epochs'])}

    # Fixed reference quantities
    prompts = geometry['X_prompts'].to(device)
    labels = answers_for(prompts, task, p).to(device)
    N = int(geometry['N'])
    emb = torch.stack([v.to(device=device, dtype=torch.float64) for v in geometry['X_embeddings']])
    tb = torch.stack([v.to(device=device, dtype=torch.float64) for v in geometry['all_input_tangent_bases']])
    knn = geometry['knn_indices']
    W = torch.zeros(N, N, dtype=torch.bool, device=device)
    for i, j in _iter_union_edges(knn):
        W[i, j] = W[j, i] = True
    same = labels[:, None] == labels[None, :]
    offdiag = ~torch.eye(N, dtype=torch.bool, device=device)
    masks = {'within_knn': W, 'within_answer': same & offdiag, 'within_answer_nonknn': same & offdiag & ~W,
             'between': ~same & offdiag}
    Y = F.one_hot(labels, p).to(torch.float64)
    YY = Y @ Y.T
    pair_counts = {k: int(v.sum()) // 2 for k, v in masks.items()}

    train_set, test_set = dataset(config)
    def acc(model, ds):
        x, y = next(iter(torch.utils.data.DataLoader(ds, batch_size=len(ds))))
        with torch.no_grad():
            return float((model(x.to(device))[:, -1].argmax(-1) == y.to(device)).double().mean())

    paths = get_path_definitions()
    tokens = prompts.long()
    gen = torch.Generator(device='cpu').manual_seed(int(config['seed']) * 1000 + 7)
    V = torch.randn(args.projections, p + 1, generator=gen, dtype=torch.float64).to(device)   # d_vocab = p + 1
    rec = {'run_id': args.run_id, 'exp_dir': args.exp_dir, 'depth': L + 1, 'task': task, 'seed': config['seed'],
           'activation': config['act_type'], 't_grok': args.t_grok, 'final_epoch': final_epoch, 'N': N,
           'pair_counts': pair_counts, 'epochs': [], 'train_acc': [], 'test_acc': [],
           'saved_gcs': {k: [] for k in ('attention_path', 'mlp_path', 'overall_path')},
           'A': {k: {q: [] for q in ('within_knn', 'within_answer', 'within_answer_nonknn', 'between',
                                      'gcs_knn', 'modes_full', 'mean_full')} for k in paths},
           'B': {g: {kind: {q: [] for q in ('within_knn', 'within_answer', 'within_answer_nonknn', 'between', 'cka')}
                     for kind in ('trace', 'logit', 'loss')} for g in ('attention', 'mlp')},
           'projections': args.projections, 'saved_file': saved_file.name, 'config_source': config_source, 'geometry_file': rec_geometry,
           'grad_method': None, 'param_groups': None}

    for e in epochs:
        model, _ = load_model(files[e], config=config, device=device)
        native = model.native
        rec['epochs'].append(e)
        rec['train_acc'].append(acc(model, train_set)); rec['test_acc'].append(acc(model, test_set))
        for k in rec['saved_gcs']:
            rec['saved_gcs'][k].append(saved_by_epoch.get(e, {}).get(k))

        # A: responses and all-pairs alignment
        for name, pdef in paths.items():
            fwd = create_path_forward_function(model, pdef['start'], pdef['end'], target_layer=L)
            T = compute_batched_transformed_bases(fwd, emb, tb, token_probe='final')      # [N, d, D]
            Tn = F.normalize(T, p=2, dim=2)
            A = torch.einsum('idk,jdk->ijd', Tn, Tn).abs().mean(dim=2)                   # [N, N]
            A.fill_diagonal_(1.0)
            s = pair_summary(A, masks)
            Mknn = torch.eye(N, dtype=torch.float64, device=device)
            Mknn[W] = A[W]
            gcs_knn = summarize_coherence_matrix(Mknn, knn_indices=knn, N=N)['gcs_score']
            r = rec['A'][name]
            for q in ('within_knn', 'within_answer', 'within_answer_nonknn', 'between'): r[q].append(s[q])
            r['gcs_knn'].append(float(gcs_knn)); r['modes_full'].append(effective_modes(A))
            r['mean_full'].append(float(A[offdiag].mean()))

        # B: per-example parameter gradients per component group
        params = {k: v.detach() for k, v in native.named_parameters() if v.requires_grad}
        groups = {'attention': [k for k in params if k.startswith(f'blocks.{L}.attn.W_')],
                  'mlp': [k for k in params if k.startswith(f'blocks.{L}.mlp.')]}
        rec['param_groups'] = {g: {k: list(params[k].shape) for k in ks} for g, ks in groups.items()}
        for g, names in groups.items():
            for kind in ('trace', 'logit', 'loss'):
                if kind == 'trace':
                    K = torch.zeros(N, N, dtype=torch.float64, device=device)
                    for v in V:
                        G, method = per_example_grads(native, params, names, tokens, labels, 'proj', proj=v)
                        K += (G @ G.T) / args.projections
                else:
                    G, method = per_example_grads(native, params, names, tokens, labels, kind)
                    K = G @ G.T
                rec['grad_method'] = method
                dg = torch.sqrt(torch.diag(K))
                S = K / (dg[:, None] * dg[None, :])
                s = pair_summary(S, masks)
                r = rec['B'][g][kind]
                for q in ('within_knn', 'within_answer', 'within_answer_nonknn', 'between'): r[q].append(s[q])
                r['cka'].append(linear_cka(K, YY))
        del model
    rec['seconds'] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec) + '\n')
    # Fidelity summary against the saved GCS values
    diffs = [abs(a - b) for a, b in zip(rec['A']['mlp_path']['gcs_knn'], rec['saved_gcs']['mlp_path']) if b is not None]
    print(f"{args.run_id}: {len(epochs)} checkpoints, {rec['seconds']} s, grads via {rec['grad_method']}, "
          f"max |gcs_knn - saved| (mlp) = {max(diffs) if diffs else float('nan'):.3e}")


if __name__ == '__main__':
    main()
