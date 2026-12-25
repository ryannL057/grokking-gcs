# Where to Look First in Grokking

Code for **Where to Look First in Grokking: Attention and MLP Coherence in Modular Arithmetic** (NeurIPS 2026).

Ruian Lei, Ruoxi Jiang, Marley M. B. R. Vellasco, M. Tanveer, and Zenglin Xu.

How does a network move from memorizing examples to learning a reusable rule for unseen input pairs? We study grokking in modular arithmetic, asking where in the network, and when during training, to look for the changes that accompany generalization.

Geometric Coherence Score (GCS) compares local responses across neighboring inputs, separately for attention and MLP outputs. It gives a retrospective view of training using a fixed reference drawn from late training, without first reconstructing the learned algorithm.

In 17 one-layer addition and multiplication runs, replacing the final model's attention weights with earlier weights cost 40 percentage points of test accuracy on average. Replacing the MLP weights from the same checkpoint cost 3 points. Yet all 17 runs reached 99% test accuracy when training resumed at that checkpoint with attention frozen and the other weights free to adapt. [Reproduce both experiments](docs/reproduction.md#resetting-and-freezing-attention).

[GCS from scratch](examples/gcs_from_scratch.ipynb) · [Figures and tables](#reproduce-figures-and-tables) · [GCS and interventions](#measure-gcs-and-reset-a-component) · [Training](#train-a-model) · [Paper result index](docs/coverage.md)

[![Attention and MLP coherence during grokking](https://cdn.jsdelivr.net/gh/ryannL057/grokking-gcs@0e36c73aee03c1410d36a632728db8d56b4bbce9/docs/assets/overview.png)](https://raw.githubusercontent.com/ryannL057/grokking-gcs/main/docs/assets/overview.png)

## Installation

Use Python 3.11. The figure and table commands run on CPU with the dependencies below; model experiments have an additional installation step.

```bash
git clone https://github.com/ryannL057/grokking-gcs.git
cd grokking-gcs
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/cached.txt
python -m pip install --no-deps .
```

## Reproduce figures and tables

The commands below follow the 38-page December revision of the NeurIPS paper.

Start with Figure 1 and Table 1:

```bash
python scripts/verify_artifacts.py
python scripts/reproduce.py --target fig01 --target tab01 --output outputs/quickstart
```

The command reads the bundled numerical results and writes Figure 1 as PDF, PNG and SVG, and Table 1 as CSV and JSON. Summing the table's depth rows gives 94/104 runs meeting the attention criterion, 103/104 meeting the MLP criterion, and 93/104 meeting both.

Use `python scripts/reproduce.py --list` to find another result, then select it with `--target`. Choose a new output directory each time. The [paper result index](docs/coverage.md) maps IDs to figures, tables and appendix analyses; the [reproduction guide](docs/reproduction.md) explains the calculations and output reports.

The [sensitivity checks](docs/reproduction.md#sensitivity-checks) compare the recorded scores with float64 scores at all 14,662 checkpoints. Both give 93/104. Using the training endpoint as the reference in the three runs with an earlier reference gives 92/104.

## Measure GCS and reset a component

The [GCS notebook](examples/gcs_from_scratch.ipynb) computes the score from the raw weights in about 30 lines of PyTorch and runs the reset test below. To run it, you need only PyTorch, NumPy, Matplotlib and Jupyter.

To use the package, install the model dependencies and analyze the included GELU addition model:

```bash
python -m pip install -r requirements/models.txt
python scripts/analyze.py --checkpoint examples/checkpoints/t_minus.pth \
  --config examples/checkpoints/config.json --geometry examples/checkpoints/geometry.npz \
  --output outputs/example-gcs
python scripts/intervene.py --host examples/checkpoints/final.pth \
  --donor examples/checkpoints/t_minus.pth --config examples/checkpoints/config.json \
  --output outputs/example-reset
```

The first command measures GCS using the saved reference geometry. The second replaces the final model's attention or MLP parameters with those from an earlier checkpoint and measures test accuracy:

| Model | Test accuracy |
|---|---:|
| Final checkpoint | 1.00000 |
| Attention reset | 0.25719 |
| MLP reset | 0.93679 |

The example includes three checkpoints, geometry and metadata, totaling 7.24 MiB. Expected scores and tolerances are in [expected.json](examples/checkpoints/expected.json). Add `--device cuda:0` to use a GPU. See [numerical conventions](docs/methods.md) for the path definitions, precision and reference construction.

## Train a model

Check the training loop with a five-epoch demo:

```bash
python scripts/train.py --config configs/demo.json --output outputs/demo
```

For a paper experiment, inspect the configuration before starting the full run:

```bash
python scripts/train.py --list
python scripts/train.py --run 1l_gelu_add_s42 --dry-run
python scripts/train.py --run 1l_gelu_add_s42 --device cuda:0 \
  --output data/experiments/gelu_1layer_add_p113_s42_20260301_041540
```

Named runs save checkpoints and compute GCS at the epochs specified in their manifests. The demo checks execution; full runs take substantially longer. The [experiment guide](docs/experiments.md) covers the training schedules, ablations and intervention protocols.

## Code layout

Start with [`gmn_tsa.py`](src/gcs/analysis/gmn_tsa.py), which turns a component's responses into its score. The reference graph is built in [`geometry.py`](src/gcs/analysis/geometry.py), and [`paths.py`](src/gcs/analysis/paths.py) defines the attention and MLP paths. `src/gcs/reproduce/` rebuilds the figures and tables from the saved results. More than half of the code is in `src/gcs/legacy/`, the original experiment scripts, which you need only to rerun those experiments.

## Data and reproducibility

The bundled data support 14 figures, 15 tables and 12 appendix analyses. Of 104 training configurations, 87 were saved and 17 were reconstructed from model metadata and paper settings. The full training cohort was not rerun for this release. Its roughly 45 GiB of checkpoints are not bundled.

All **41 checks** pass with the included files. The [response-norm check](docs/data.md#reconstructing-response-norms) recomputes 19,200 values from checkpoint parameters and recovers the reported minimum of 0.135. See [coverage and limitations](docs/known_gaps.md), [data provenance](docs/data.md), and the [verification record](verification/REPORT.md).

## Additional analyses and corrected task labels

The [additional analyses](arxiv_additions/README.md) compare MLP coherence with tangent-kernel and stiffness measures, report reset costs at seven checkpoints and give the unscaled scores.

```bash
python arxiv_additions/appendix_e.py --check
```

Two ReLU runs labeled as addition learned multiplication. Table 9 and the attention bootstrap interval count both under multiplication. The [task corrections](arxiv_additions/README.md#two-relabeled-runs) explain how to trace them back to the raw data.

## Open directions

Three questions remain open. First, what computation does the MLP acquire between its coherence trough and t⁻, and does starting from that stretch simplify circuit reconstruction? Second, why does resetting attention remain costly after the network first reaches 99% test accuracy even though training with attention frozen at t⁻ still generalizes? Third, do the same trajectory patterns appear with subspace angles, input-side probes or task-defined neighbors that need no trained reference? The bundled trajectories, example checkpoints (`examples/checkpoints/`) and unanalyzed attention-parameter baselines (`arxiv_additions/appendix_e_data/kernel_baselines`) provide starting points.

## Citation and license

```bibtex
@inproceedings{lei2026where,
  title = {Where to Look First in Grokking: Attention and MLP Coherence in Modular Arithmetic},
  author = {Lei, Ruian and Jiang, Ruoxi and Vellasco, Marley M. B. R. and Tanveer, M. and Xu, Zenglin},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026}
}
```

Code, configurations and documentation use [MIT](LICENSE). Numerical results and example weights use [CC BY 4.0](LICENSE-DATA); see [license scope](LICENSING.md) for details. We build on the MIT-licensed TransformerLens Grokking Demo and retain its notice. We implemented the centroid alignment measure from the GrokAlign paper. Full credits are in [THIRD_PARTY.md](THIRD_PARTY.md).
