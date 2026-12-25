# Paper result index

Choose an ID below and run `python scripts/reproduce.py --target ID --output outputs/ID`. Use a new output directory for each run. These commands work from the bundled results; the [reproduction guide](reproduction.md#what-is-recalculated) explains each calculation.

All 41 registered targets run from the bundled files. The [coverage notes](known_gaps.md) distinguish checkpoint calculations from summaries of saved results.

| ID | Paper result | Evidence level | Status |
|---|---|---|---|
| `fig01` | The score and its trajectories | numeric recomputation | passed |
| `fig02` | Attention and MLP trajectories across depths | numeric recomputation | passed |
| `fig03` | Replacing attention costs the final model more accuracy than replacing the MLP | numeric recomputation | passed |
| `fig04` | Changing the probed token position changes the measured response | numeric recomputation | passed |
| `fig05` | Coherence trajectories with three references from the same run | numeric recomputation | passed |
| `fig06` | Number of probe directions | numeric recomputation | passed |
| `fig07` | Number of sampled inputs | numeric recomputation | passed |
| `fig08` | Number of neighbors | numeric recomputation | passed |
| `fig09` | Removing the derivative through attention | numeric recomputation | passed |
| `fig10` | MLP trajectories by activation | numeric recomputation | passed |
| `fig11` | Attention trajectories by task | numeric recomputation | passed |
| `fig12` | MLP coherence recovery with learned or uniform attention | Redraw from saved scores with the corrected uniform reference | passed |
| `fig13` | Attention patterns at five checkpoints | numeric recomputation | passed |
| `fig14` | Parameter-count-matched MLP resets for each run | numeric recomputation | passed |
| `tab01` | Attention and MLP trajectory counts across model depths | numeric recomputation | passed |
| `tab02` | Trajectory counts under different references | numeric recomputation | passed |
| `tab03` | Continued learning with a fixed MLP | numeric recomputation | passed |
| `tab04` | Changes captured by selected windows on held-out runs | numeric recomputation | passed |
| `tab05` | Evidence sets, their scope and where they are reported | descriptive metadata | passed |
| `tab06` | Recorded ranges for the 104 primary runs | numeric recomputation | passed |
| `tab07` | Wall-clock times of four one-layer runs (single RTX 4090, from file timestamps) | descriptive metadata | passed |
| `tab08` | Alternative aggregations across 35 one-layer runs | numeric recomputation | passed |
| `tab09` | Trajectory criteria by operation, pooled over one to three layers | numeric recomputation | passed |
| `tab10` | Null baselines for the 104-run schedule criteria (post hoc) | numeric recomputation | passed |
| `tab11` | Difference between attention and MLP reset costs for selected donors | numeric recomputation | passed |
| `tab12` | Three selected windows in the same addition run | numeric recomputation | passed |
| `tab13` | Operand-swap distances within the coherence window | numeric recomputation | passed |
| `tab14` | Attention GCS and restricted Fourier progress before grokking | numeric recomputation | passed |
| `tab15` | Full and partial resets in 17 addition/multiplication runs | numeric recomputation | passed |
| `app_scope` | Architecture and group pilots, including S5 thresholds | aggregate per run metrics | passed |
| `app_endpoints` | Truncated trajectories and non-grokking controls | aggregate per run metrics | passed |
| `app_measurement` | Probe, SVD, Procrustes and detached-gradient checks | numeric recomputation | passed |
| `app_order` | Upturn order, numerical precision and reference sensitivity | numeric recomputation | passed |
| `app_robustness` | Cluster bootstrap and leave-one-factor-out | numeric recomputation | passed |
| `app_selectors` | Six-seed selection and reference/geometry controls | aggregate per run metrics | passed |
| `app_interventions` | Recovery, alternative donors, reverse-patching gap closure and nine fixed-component arms | numeric recomputation | passed |
| `app_uniform_graphs` | Uniform edge-weight sweeps over 35 saved graphs | numeric recomputation | passed |
| `app_reference_variants` | Input-source, other-task, shuffled, earlier-layer and hybrid reference controls | aggregate per run metrics | passed |
| `gap_jvp_norms` | 19,200 response-norm audit | Fixed-reference JVPs from 12 reduced checkpoints, compared with automatic differentiation | passed |
| `gap_reference_sampling` | Reference-neighbor label enrichment | means from 11,490 saved per-input fractions; archived random baseline | passed |
| `gap_uniform_factorial` | Uniform-attention factorial control | eight runs; accuracy/GCS summaries with actual horizons and partial-log flags | passed |

The machine-readable [registry](../manifests/paper_map.json) gives input paths and commands. Table 7 uses the recorded experiment timings; it does not benchmark your machine. The following keys locate additional paper results in the output JSON:

| Reported claim | Target / JSON output key |
|---|---|
| Float64, endpoint-reference and upturn comparisons | `app_order.sensitivity` |
| Non-grokking controls below 50% | `app_endpoints.non_grok.below_half` |
| S5 thresholds and edge rules | `app_scope.s5.joint_by_rule_and_threshold` |
| Threshold-halving/doubling 88–97 matches | `app_robustness.threshold_sweep` |
| Procrustes 6/8 vs 0/8 pre-grok; 6/8 post-grok recovery | `app_measurement.procrustes_shape` |
| Six-seed 10k-bootstrap intervals | `app_selectors.six_seed_attention_ci` |
| 71-run Jaccard and absolute start gaps | `app_selectors.six_seed_proximity_windows` |
| NKd center shifts and bootstrap intervals | `app_selectors.geometry_sensitivity` |
| Grok-free circular-shift null rates | `app_selectors.grok_free.null_rates` |
| 36 planned endpoints, p97 counterexample and downstream sites | `app_interventions.task_algebra` |

Figure and table numbers, titles, pages and values follow the December revision of the NeurIPS paper.

Run `python arxiv_additions/appendix_e.py --check` to verify these [additional analyses](../arxiv_additions/README.md).

| NeurIPS result | Output in `appendix_e.json` with `--output outputs/extra` |
|---|---|
| Median same-answer share among one-layer neighbor pairs at N = 200, 9.8% (Section 2.1 and Appendix B.5) | `E3_answer_sharing.one_layer.median` |
| Mean MLP accuracy drops for plateau, near 0.8 times the grokking epoch and t⁻, 0.21, 0.18 and 0.03 (Section 4.2 and Appendix D.1) | `E2_reset_costs_by_donor.donor_table` |
| [Stored and corrected labels](../arxiv_additions/README.md#two-relabeled-runs) for Table 9 and the cluster bootstrap | `relabeled_runs` |

The main `tab09` and `app_robustness` targets use the corrected labels. `gap_reference_sampling` covers a separate check on the full training inputs of three models.
