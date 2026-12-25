"""Rebuild fixed-reference response norms from twelve reduced checkpoints.

The public inputs contain weights, prompt indices and neighbor identities.
The separate automatic-differentiation export is used only as a cross-check.
"""
from pathlib import Path
import json

import numpy as np
from scipy.special import expit, softmax
from scipy.spatial.distance import cdist

UNIFORM = "tf_pizza_silu_add"


def _block(w, step, embeddings, directions, silu, uniform):
    """One causal block at the last position. Only the last embedding varies."""
    x = embeddings + w["pos_embed.W_pos"][step]
    n = len(x)

    def project(z, which):
        weights = w["blocks.0.attn.W_" + which][step]
        return (z @ weights.reshape(128, 128).T).reshape(n, -1, 4, 32).transpose(0, 2, 1, 3)

    def mix(z):
        return z.transpose(0, 2, 1, 3).reshape(n, -1, 128) @ w["blocks.0.attn.W_O"][step].T

    q, k, v = project(x[:, -1:], "Q"), project(x, "K"), project(x, "V")
    kt = k.swapaxes(-1, -2)
    p = np.full((n, 4, 1, 3), 1 / 3) if uniform else softmax(q @ kt / np.sqrt(32), axis=-1)
    mid = x[:, -1:] + mix(p @ v)
    wi, wo = (w["blocks.0.mlp.W_" + key][step] for key in ("in", "out"))
    y = mid @ wi.T + w["blocks.0.mlp.b_in"][step]
    if directions is None:
        h = y * expit(y) if silu else np.maximum(y, 0)
        return (mid + h @ wo.T + w["blocks.0.mlp.b_out"][step])[:, 0]

    # dP vanishes for uniform attention. Only the last key and value move.
    dv = p[..., -1:] * project(directions, "V")
    if not uniform:
        ds = project(directions, "Q") @ kt
        ds[..., -1] += np.sum(project(directions, "K") * q, axis=-1)
        dp = p * (ds - (p * ds).sum(axis=-1, keepdims=True)) / np.sqrt(32)
        dv += dp @ v
    dmid = directions + mix(dv)
    if silu:
        s = expit(y)
        grad = s * (1 + y * (1 - s))
    else:
        grad = y > 0
    return dmid + ((dmid @ wi.T) * grad) @ wo.T


def _mlp(w, step, x, directions):
    wi = w["layers.0.linear.weight"][step]
    pre = x @ wi.T + w["layers.0.linear.bias"][step]
    if directions is None:
        return np.maximum(pre, 0)
    return ((directions @ wi.T) * (pre > 0)[:, None]) @ w["unembed.weight"][step].T


def _basis(states, neighbors):
    # Use saved identities to break distance ties, checking them against the states.
    n = len(states)
    if (neighbors.shape != (n, 15) or (neighbors < 0).any() or (neighbors >= n).any()
            or (neighbors == np.arange(n)[:, None]).any()
            or (np.diff(np.sort(neighbors, axis=1), axis=1) == 0).any()):
        raise ValueError("Invalid fixed-reference neighbors")
    dist = cdist(states, states)
    np.fill_diagonal(dist, np.inf)
    selected = np.take_along_axis(dist, neighbors, axis=1)
    if not np.allclose(np.sort(selected), np.sort(dist)[:, :15], rtol=1e-10, atol=1e-10):
        raise ValueError("Neighbors disagree with the final reference")
    _, s, vh = np.linalg.svd(states[neighbors] - states[:, None, :], full_matrices=False)
    cond = s[:, 0] / s[:, 7]
    return vh[:, :8], {
        "cond_mean": round(float(cond.mean()), 2),
        "cond_min": round(float(cond.min()), 2),
        "cond_p10": round(float(np.percentile(cond, 10)), 2),
        "near_isotropic_count": int((cond < 1.5).sum()),
    }


def _run(w, name, legacy=False):
    prompts = w["prompts"]
    if prompts.shape != (200, 3) or not (prompts[:, 2] == 113).all() or len(np.unique(prompts, axis=0)) != 200:
        raise ValueError("Expected 200 distinct addition prompts")
    if name.startswith("tf_"):
        silu = name == UNIFORM
        x = w["embed.W_E"].T[prompts]

        def response(step, directions):
            return _block(w, step, x, directions, silu, silu and not legacy)

        states = response(2, None)
    else:
        onehot = name.startswith("mlp_onehot")
        if onehot:
            proj = w["input_proj.weight"].T
            x = np.maximum(proj[prompts[:, 0]] + proj[113 + prompts[:, 1]] + w["input_proj.bias"], 0)
        else:
            x = w["embedding.weight"][prompts[:, :2]].sum(axis=1)

        def response(step, directions):
            return _mlp(w, step, x, directions)

        states = x if onehot else response(2, None)
    basis, static = _basis(states, w["legacy_neighbors" if legacy else "neighbors"])
    norms = np.stack([np.linalg.norm(response(i, basis), axis=-1) for i in range(3)])
    if norms.shape != (3, 200, 8) or not np.isfinite(norms).all():
        raise ValueError("Invalid JVP norms")
    return norms, static


def _summary(norms):
    return {
        "count": int(norms.size),
        "minimum": float(norms.min()),
        "below_1e-8": int((norms < 1e-8).sum()),
        "below_1e-6": int((norms < 1e-6).sum()),
    }


def _measure(w, name, legacy, check):
    norms, static = _run(w, name, legacy)
    expected = check[("legacy_" if legacy else "") + name]
    np.testing.assert_allclose(norms, expected, rtol=1e-8, atol=1e-9)
    return norms, {
        "static": static,
        "max_abs_error_vs_autograd": float(np.max(abs(norms - expected))),
        "checkpoints": [
            dict(epoch=int(epoch), p01=float(np.percentile(v, 1)), **_summary(v))
            for epoch, v in zip(w["epochs"], norms, strict=True)
        ],
    }


def _check_archive(record, measured):
    if measured["static"] != record["static"]:
        raise ValueError("Historical condition numbers differ")
    stages = record["dynamic_jvp_norms"]
    for key, row in zip(("early", "mid", "late"), measured["checkpoints"], strict=True):
        old = stages[key]
        if (row["epoch"] != old["checkpoint"] or round(row["p01"], 2) != old["norm_p01"]
                or row["below_1e-8"] != old["count_lt_1e8"] or row["below_1e-6"] != old["count_lt_1e6"]):
            raise ValueError(f"Archived response summary differs at {key}")


def response_norms(ref: Path) -> dict:
    base = ref / "evidence/response_norms"
    original = json.loads((base / "historical_summary.json").read_text())
    current, historical, runs = [], [], {}
    with np.load(base / "reconstructed_autograd.npz", allow_pickle=False) as check:
        for name, record in original["runs"].items():
            with np.load(base / (name + ".npz"), allow_pickle=False) as data:
                w = dict(data)
            if w["epochs"].tolist() != record["checkpoints"]:
                raise ValueError("Checkpoint schedule differs from archive")
            values, result = _measure(w, name, False, check)
            current.append(values)
            runs[name] = result
            if name == UNIFORM:
                values, result = _measure(w, name, True, check)
                legacy_uniform = result
            historical.append(values)
            _check_archive(record, result)
    earlier = _summary(np.stack(historical))
    now = _summary(np.stack(current))
    expected = original["global_summary"]
    for result in (earlier, now):
        if (result["count"] != expected["total_transformed_vectors"]
                or round(result["minimum"], 3) != expected["global_min_norm"]
                or result["below_1e-8"] != expected["total_count_lt_1e8"]
                or result["below_1e-6"] != expected["total_count_lt_1e6"]):
            raise ValueError("Global response summary differs from the paper")
    return {
        "method": "Reconstructed from checkpoint tensors, fixed prompts and neighbor identities",
        "outputs": "Final-token block residuals for Transformers and logits for standalone MLPs",
        "paper": now,
        "runs": runs,
        "historical_check": {
            "summary": earlier,
            "silu_with_alpha_1": legacy_uniform,
            "all_12_percentiles_match_at_reported_precision": True,
        },
    }
