# Additions in the arXiv version

The version of the paper prepared for arXiv revises the presentation of the NeurIPS 2026 proceedings version, corrects the task label of two runs and adds Appendix E. This directory holds the measurements behind the added analyses and a script that recomputes their numbers. The [paper result index](../docs/coverage.md) and its 41 targets continue to follow the proceedings version. The arXiv version reports the reset costs by donor checkpoint as Table 3 of its main text, so its Tables 4 to 16 are Tables 3 to 15 of the proceedings version (the targets `tab03` to `tab15`).

## Recompute Appendix E

After the [installation](../README.md#installation) steps, run:

```bash
python arxiv_additions/appendix_e.py --check
python arxiv_additions/appendix_e.py --output outputs/appendix_e
```

The first command verifies the data files against `appendix_e_data/manifest.json` and compares 198 recomputed values with those printed in the paper, listed in `appendix_e_data/expected.json`. The second writes `appendix_e.json`, `kernel_comparison.csv` and `reset_costs_by_donor.csv`. Both run on CPU with the dependencies used for the saved figures and tables.

| Paper result | Output key | Computed from |
|---|---|---|
| Table 17 and Appendix E.1: tangent-kernel and stiffness quantities | `E1_kernel_comparison` | `appendix_e_data/kernel_baselines` |
| Table 3 and Appendix E.2: reset costs by donor checkpoint | `E2_reset_costs_by_donor` | Reset records of the 17 addition and multiplication runs in `results/reference` |
| Appendix E.3: test accuracy at the MLP trough, unscaled scores | `E3_trough_and_scores` | Trajectories and accuracy logs of the 104 runs in `results/reference` |
| Appendix E.3: answer sharing among neighbor pairs | `E3_answer_sharing` | `appendix_e_data/kernel_baselines` |
| Table 10 and the cluster bootstrap with corrected labels | `relabeled_runs` | `results/reference` and `appendix_e_data/task_corrections.json` |

## Tangent-kernel and stiffness measurements

`appendix_e_data/kernel_baselines` has one gzip-compressed JSON file for each of the 104 runs. Each file covers the checkpoints scored for GCS and the run's last saved checkpoint, on the 200 inputs and the reference used for that run's GCS.

| Field | Content |
|---|---|
| `epochs`, `train_acc`, `test_acc`, `t_grok` | Checkpoints, accuracies at them and the grokking time |
| `pair_counts` | Numbers of neighbor pairs, same-answer pairs, same-answer pairs outside the neighbor graph and different-answer pairs |
| `A[path]` | For `attention_path`, `mlp_path` and `overall_path`: mean alignment of input-derivative responses over each group of pairs, the recomputed GCS (`gcs_knn`) and the mode count and mean of the all-pairs matrix |
| `B[group][kind]` | For the `attention` and `mlp` parameters of the measured block: mean cosine of per-example gradients over each group of pairs and centered alignment with the one-hot answer kernel (`cka`) |
| `saved_gcs` | The scores saved with the run, for comparison with `gcs_knn` |

The gradient kinds are `trace` (all logits, through 16 random output projections fixed per run), `logit` (the correct-class logit) and `loss` (the cross-entropy loss, as in stiffness). The paper uses the MLP parameters: `B.mlp.trace.within_answer` is the kernel cosine, `B.mlp.loss.within_answer` the stiffness cosine and `B.mlp.trace.cka` the kernel–label alignment. Appendix E.1 states the criteria, which were written before the measurements, and reports which expectations held. The other recorded quantities are not analyzed in the paper.

`measure_kernel_baselines.py` produced these files. It needs the model dependencies and each run's saved checkpoints, reference geometry and scores, which are part of the 45 GiB archive and are not bundled. On three checkpoints of one archived run, the script as released reproduces the bundled values exactly.

## Two relabeled runs

The runs `2l_relu_add_s777` and `3l_relu_add_s777` are stored and listed as ReLU addition with seed 777. Their final models compute multiplication. They agree with a·b mod 113 on 99.55% and 100% of the 12,769 input pairs, and with a+b mod 113 on 0.88%, the chance level. We found this on 22 November 2026, after the proceedings version was final.

The arXiv version differs from the proceedings version in two places. The trajectory criteria by operation are Table 9 of the proceedings version and Table 10 of the arXiv version.

| Result | Proceedings version | arXiv version |
|---|---|---|
| Criteria by operation, addition (attention, MLP, joint) | 25/26, 26/26, 25/26 | 23/24, 24/24, 23/24 |
| Criteria by operation, multiplication | 25/27, 26/27, 24/27 | 27/29, 28/29, 26/29 |
| Attention criterion, cluster bootstrap interval | [0.851, 0.952] | [0.850, 0.952] |

The cohort still has 104 runs. The counts by depth in Table 1, the one-layer results and the interventions, which use one-layer runs, are unchanged. Each of the two- and three-layer cohorts has two ReLU multiplication runs with seed 777 and no ReLU addition run with that seed. The relabeled runs grok at epochs 10,300 and 10,100 and the other two at 5,200 and 4,800, so they are separate trainings.

In this repository the run IDs, directory names, `manifests/primary_runs.json`, the two configuration files and the `task` column of the reference tables keep the archived label. The targets `tab09` and `app_robustness` therefore reproduce the proceedings version. `appendix_e_data/task_corrections.json` records the correction, and `appendix_e.py` applies it to recompute both results. The two configurations are among the 17 reconstructed from model metadata, and their `task` field came from the directory name. A new run from either file trains addition and is a different run from the archived one.

The kernel and stiffness quantities need each input's answer. For the two runs, `appendix_e_data/kernel_baselines` holds the measurement with multiplication answers. The first pass with addition answers is kept in `appendix_e_data/kernel_baselines_addition_labels` and is where the chance-level agreement comes from.

## Licenses

The files in `appendix_e_data/` use CC BY 4.0, and the scripts and this document use MIT. See [license scope](../LICENSING.md).
