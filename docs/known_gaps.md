# Reproduction coverage and limitations

The saved results support 40 figure, table and appendix-analysis targets. One additional control remains incomplete. The [result index](coverage.md) lists each target; the [reproduction guide](reproduction.md) explains what its command calculates.

## Response norms

The original 19,200 per-response values and inline generating code for the reported minimum norm of 0.135 have not been located. We include the unchanged [historical summary and provenance](../results/reference/evidence/response_norms/provenance.json), but cannot independently recompute its minimum or threshold counts from this release.

The summary records four model regimes, three checkpoints per regime, and fixed geometry with N=200, k=15 and d=8. Those twelve weights and four geometries remain in the research archive and are not bundled. The summary's checksum verifies the file's integrity; it does not verify the original calculation. Accordingly, `gap_jvp_norms` stays `incomplete`, and the full check reports 40 passed, one incomplete and zero failed.

## Precision and reference choice

The [sensitivity checks](reproduction.md#sensitivity-checks) compare the archived float32 trajectories with pairwise float64 scores at every primary checkpoint. The four shape decisions agree run by run at all nine pairs of thresholds. No MLP score changes by 0.01. Attention changes by more than one point at 74 checkpoints across seven three-layer runs, with a maximum absolute change of 9.1.

The three-layer upturn order is sensitive to one run. For ReLU subtraction with seed 123, a difference of 0.06 at epoch 9,200 moves the attention upturn from 9,000 to 10,600, past the MLP upturn at 10,400. This changes the attention-first count from 11/35 to 10/35. The two-sided label-swap and IAAFT p-values move from 0.064 and 0.086 to 0.024 and 0.034. The reports use saved null summaries.

Very small responses can make a score sensitive to the norm floor. On the 10,777 shared checkpoints the batched attention score (floor 1e-12) exceeds the float64 pairwise score (floor 1e-8) by more than one at 98 checkpoints and by as much as 86. At 115 checkpoints selected for discrepancies with the archive, float32 pairwise replay agreed with the archive to within 0.06. The residual differences remain unexplained. The precision comparison covers primary trajectories. It does not extend to all aggregation, probe, Procrustes, reduced-control or post-reset analyses.

In three three-layer runs the saved reference is from epoch 20,000 even though training continued to 29,999. Replacing only those references with endpoint references, keeping the inputs and scoring grid fixed, gives 92/104 joint positives versus 93/104 with the saved references.

## Edge rules and scope pilots

An earlier scorer kept a pair only if the lower-indexed input listed the other as a neighbor. Five non-grokking controls used this rule, retaining 73–86% of the union edges. Two of them also used first-block scores. Five runs were rescored at the last block with the edge union. Four of those five belong to the six controls ending below 50% accuracy. For those six, the number with early MLP recovery rises from zero to one. Four show late attention and none show both. The other two retain their nine-checkpoint measurements at N=80 and k=10.

Among the five S5 runs that grok, 5/5 meet the joint criterion at a 5% attention threshold. A 10% threshold reproduces the recorded 4/5. Both results hold for either edge rule. The original decision code is unavailable, so the historical threshold remains uncertain. LayerNorm, C120 and D60 scores have not been independently rescored. The path code now applies the target block's LayerNorm when enabled. This change does not verify the historical pilot implementation.

The eight-run normalization and direction-matching checks used the saved N=200, k=15, d=8 references. The 12-run token-position control used N=80, k=10, d=8. Figure 12 uses the uniform-attention trajectories rescored with the edge union. The separate factorial report summarizes the original records and their log coverage.

## Controls with partial records

The neighbor-label records contain 3,830 per-input same-answer fractions for each of three addition models: ReLU, GeLU and SiLU, with seed 777 and k=15. All three recomputed means are 1.000. The random baseline of 0.0088 is a saved scalar; original neighbor indices and random draws were not retained. A deterministic replay of the baseline procedure matched that scalar. The bundled calculation uses the saved fractions and baseline.

The uniform-attention records cover four seed-777 figure runs and four targeted seed extensions. The learned-attention / wd=0.1 runs have last logged accuracies of 0.0157735765 for the 40k seed-777 run, and 0.0043629041 and 0.0166685312 for the seed-42/123 30k continuations. These agree with the manuscript's reported 0.004–0.017 range.

The two uniform-attention / wd=1 seed-42/123 extensions have checkpoints through epoch 4,999, accuracy entries only at 4,600 and 4,800, and 25 GCS points through 4,800. Their directory and config labels say 30k. Reports use the actual saved horizons and leave the threshold-crossing time null because the earlier accuracy log is missing. The historical onset-by-1,600 claim remains unverified. Both learned-attention extensions also lack early accuracy logs. A last logged accuracy is not a new evaluation of the final checkpoint.

The commands retain the IDs `gap_reference_sampling` and `gap_uniform_factorial` and return `passed` when these calculations succeed. [Data provenance](data.md#recovered-neighbor-and-uniform-attention-records) describes the original files and export boundaries. Figure 6/7 inputs contain all 33 original d/N curves; the input-source pilot includes all 36 trajectories. No new training was used to reconstruct these records.

## Figure 3c

The accuracy drops in the left panel use all 17 runs. The coherence comparison on the right uses 16. For one-layer ReLU addition with seed 777, the recomputed score differs from the saved value by 0.0030, above the 0.001 tolerance (Appendix D.3). This is a different run from the [two deeper models with corrected task labels](../arxiv_additions/README.md#two-relabeled-runs).

## Interpreting counts and rounding

In the one-layer LayerNorm pilot, each path criterion has 10/11 positives, while their intersection has 9/11. In the shuffled-reference pilot, the corresponding counts are 10/12 per path and 8/12 jointly. Reports expose both per-path and joint counts.

The CKA window gain from the unrounded Table 12 endpoints is 0.810829, or 0.81 at the precision used in the text.

## New training runs

Of the 104 primary configurations, 87 have saved configs and 17 are reconstructions. The [training guide](experiments.md#train-a-paper-configuration) covers the six optimizer exceptions, 14 post-update records and seven restarts. The original probe indices are available for all 104. A short replay cannot establish identical training histories. At the first nonzero checkpoint, some reconstructed GELU and SiLU runs diverged despite close agreement at the first update.

Full training, the complete intervention cohorts and every archived pilot protocol were not rerun for this release. The [experiment guide](experiments.md) lists their inputs and execution order. Some protocols check hashes of the original cohorts; new experiments need their own recorded manifests with the checks enabled.
