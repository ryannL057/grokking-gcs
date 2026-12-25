# Reproducing paper results

Run these commands from the repository root after following the [installation instructions](../README.md#installation). Write each run to a new output directory so that earlier results are preserved.

## Choose a figure or table

```bash
python scripts/reproduce.py --list
python scripts/reproduce.py --target fig01 --target tab01 --output outputs/figure-table-check
```

Repeat `--target` to select several results. The [result index](coverage.md) lists every figure, table and appendix analysis. The commands verify the size and SHA-256 checksum of each required input, including the [task corrections](data.md#manuscript-version) where applicable. `scripts/verify_artifacts.py` also checks the configs and example weights.

To check every registered result:

```bash
python scripts/reproduce.py --all --output outputs/paper
```

With the bundled inputs, `--all` reports **41 passed** and returns exit code `0`. See [coverage and limitations](known_gaps.md) for what the checks establish.

## What is recalculated

These commands use saved trajectories, measurements or metadata. The calculation depends on the result:

| Saved input | Calculation |
|---|---|
| Primary trajectories | Recomputes the grok anchor from accuracy logs and shape rules from GCS trajectories for all 104 runs |
| Figures 1/2 | Recomputes medians/IQR from individual curves and checks them against saved summaries |
| Figures 6/7 | Recomputes per-curve min-max scaling from all 33 recovered trajectories, preserving their individual epoch grids |
| Other supported figures | Replots the current manuscript's saved numerical arrays; relevant stacks/normalizations are recomputed |
| Freeze experiment | Recomputes nine-arm successes from 153 raw branch logs, censoring at each arm's specified budget |
| Mechanistic selection | Reselects cached donors and reruns the 20,000-sample bootstrap |
| Threshold / Procrustes shape | Recomputes the nine amplitude-threshold combinations from 104 trajectories and matched-epoch Procrustes decisions from eight runs |
| Selector uncertainty | Reruns the 10,000-resample six-seed attention intervals and 20,000-resample NKd intervals; recomputes paired window gaps/Jaccards and median null rates |
| Task algebra | Aggregates all 36 planned endpoint measurements and the p97 reset/sitewise counterexample |
| Fourier control | Recomputes level, difference, and time-adjusted correlations from five trajectories |
| Null controls | Aggregates 1,000 saved null counts; does not rerun every IAAFT draw |
| Other reference/scope pilots | Aggregates saved per-run measurements and flags; does not recompute every Jacobian |
| Input-source pilot | Recomputes grok anchors and path counts from 36 recovered trajectories and 12 training-accuracy logs in `app_reference_variants` |
| Neighbor-label audit | Recomputes means and enrichment ratios from 11,490 original per-input fractions; uses the labeled saved random baseline |
| Uniform-attention control | Summarizes eight runs from their actual accuracy and GCS logs, including differing horizons and missing early logs |
| Response norms | Reconstructs reference states and directions from reduced weights, computes 19,200 JVP norms and checks every value against automatic differentiation |
| Tables 5/7 | Exports recorded configuration and timing metadata; does not benchmark the current machine |

The order statistic is recomputed from all 104 trajectories. Its order-null comparison uses the saved summary because individual draws were not retained. Reference-variant reports give each path's positive count and their intersection separately.

## Sensitivity checks

```bash
python scripts/reproduce.py --target app_order --target app_endpoints --target app_scope --output outputs/sensitivity
```

| Output field | What to check |
|---|---|
| `app_order.json → sensitivity.counts` | Joint positives out of 104 under archived scores (93), pairwise float64 (93) and the three endpoint replacements (92) |
| `sensitivity.changed_flags_on_nine_threshold_pairs` | Any run and threshold pair with a different decision on either path |
| `sensitivity.upturn_changes` | Attention and MLP epochs for the four runs where an upturn moved |
| `null_summary_archive` and `null_summary_float64` | Saved order-null results for both precisions |
| `app_endpoints.json → non_grok.below_half` | Four rescored runs among six controls, with both sets of outcomes |
| `app_scope.json → s5` | Five positives at 5% and four at 10%, out of the five runs that grok |

These commands evaluate the criteria on [saved checkpoint scores](data.md#reference-inputs-and-rescoring). They require no model weights. The [limitations](known_gaps.md) explain which comparisons remain sensitive to the measurement protocol.

## Additional controls

Figures 6–8 replot the original curves on new canvases. Their typography and image dimensions differ from the manuscript rasters. Replot the dimension and sample-size sweeps with `python scripts/reproduce.py --target fig06 --target fig07 --output outputs/ablations`. Each figure is saved as PDF, PNG and SVG. The original arrays and conversion records are bundled in `results/reference/evidence/ablations`.

To examine the response norms, run

```bash
python scripts/reproduce.py --target gap_jvp_norms --output outputs/norms
```

In `gap_jvp_norms.json`, `paper` summarizes the four models, `runs` gives the three checkpoints per model and `historical_check` explains the effect of the earlier SiLU attention setting. The [input description](data.md#reconstructing-response-norms) gives the exact sampling and measurement conventions.

To check the neighbor-label and uniform-attention records, run

```bash
python scripts/reproduce.py --target gap_reference_sampling \
  --target gap_uniform_factorial --output outputs/recovered-controls
```

The `gap_` names are retained for compatibility. The neighbor report separates recomputed per-input means from the saved random baseline. The uniform-attention report lists the configured horizon, last checkpoint, accuracy and GCS intervals, and threshold observations for each run. When a log begins above 0.95, `threshold_status` is `left_censored` and `threshold_epoch` is null because the original crossing time is unknown.

## Resetting and freezing attention

Run both comparisons on the same 17 one-layer addition and multiplication runs.

```bash
python scripts/reproduce.py --target tab15 --target tab03 --output outputs/reset-and-freeze
```

- **Reset.** In `tab15.csv`, read `mean_drop` for `reset_attn` (0.398) and `reset_mlp` (0.031). The final model's other parameters stay fixed.
- **Freeze.** In `tab03.json`, `successes.L_attn_frozen` is 17. Training resumes at t⁻ with attention fixed. The embeddings, MLP and unembedding can adapt. The CSV lists only the six arms in Table 3.
- **Earlier start.** From the MLP coherence trough, 15 runs reach 99% within budget with the t⁻ MLP frozen (`LV`), 12 with all weights trainable (`V_unfrozen`), 3 with the trough MLP frozen (`VV`) and 4 with the initial MLP frozen (`0V`).

## Reading the outputs

Table 12 exports the unrounded accuracy endpoints. For the CKA window, `0.9423873424530028 - 0.1315583437681198 = 0.810828998684883`, or 0.81 to two decimal places.

Each run writes `report.json` with per-target status, output hashes and elapsed time. A `passed` result means the listed calculation completed successfully. Missing or corrupt bundled files and runtime errors produce `failed` and a nonzero exit code. The registry reserves `incomplete` for unavailable source material. Model analysis and new training are separate steps, described below and in the [experiment guide](experiments.md).

## Analyze a checkpoint

The [checkpoint example](../README.md#measure-gcs-and-reset-a-component) reuses the saved reference inputs, graph and tangent directions. Compare its output with [expected.json](../examples/checkpoints/expected.json): the absolute tolerances are `1e-5` for GCS and `1e-12` for accuracy. The model and reference use float64. Device and library versions can cause small numerical differences.

Use `analyze.py --reference CHECKPOINT` to build a new reference with a fixed sampling seed. To compare with the archived scores, use `--geometry` with the saved reference. Named training runs (`train.py --run`) construct their reference as part of the original training protocol. Load `.pth` and legacy pickle files only from sources you trust.

## Run the tests

```bash
python -m pip install -r requirements/test.txt
python -m pytest -q
```

The tests cover small numerical examples, batched/scalar agreement, input integrity, paper counts, output paths, and training, reset and freeze behavior.

Figures use Matplotlib's noninteractive Agg backend and portable fonts. Set `GCS_FIGURE_FONT_DIR` to use matching fonts you have permission to use. Typography can differ across machines; the numerical checks are independent of it.

The Procrustes post-grok recovery count uses the first saved value exceeding the global trough by strictly more than 10% of the full span, after a fall of at least 10%; its epoch must follow the grok anchor. This descriptive full-trajectory check is separate from the pre-grok shape criterion.
