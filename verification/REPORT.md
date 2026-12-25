# Verification

The following local checks used Python 3.11 on CPU and a wheel built from a clean export of the repository on 24 December 2026. The [test workflow](../.github/workflows/verify.yml) also defines automated checks for pushes and pull requests.

| Check | Result |
|---|---|
| Test suite | 114 passed, one third-party deprecation warning |
| Bundled inputs | 530 files verified by size and SHA-256 |
| All paper targets | 41 passed, zero incomplete or failed |
| Additional analyses | All 198 reference values matched |
| Figures and tables | All 29 numbers, titles and page locations checked against the paper |
| Examples | Checkpoint GCS and reset accuracies within their stated tolerances, five-epoch training demo completed |

For the 11 figures included in the manuscript as PDFs, we compared the regenerated figures with the paper assets rendered at 180 dpi using the same font files. The pixels matched for all 11. Figures 6–8 replot the saved numerical series on new canvases. The paper uses raster images with different resolutions. Fonts and file hashes may vary across systems.

The response-norm command recomputes all 19,200 values from reduced checkpoint tensors. The largest absolute difference from an independent PyTorch calculation was below 5e-12. The minimum was 0.1354801421, with zero values below 1e-6. The original per-response arrays remain unavailable. See [coverage and limitations](../docs/known_gaps.md).

For Figure 12, we used the uniform model both for the final reference and at every checkpoint. Automatic differentiation and an independent analytic calculation agreed within 3e-13 on all three curves at all 100 plotted checkpoints. The bundled figure command reads those saved curves.

## Run the checks

```bash
python -m pip install -r requirements/test.txt
python scripts/verify_artifacts.py
python -m pytest -q
python arxiv_additions/appendix_e.py --check
python scripts/reproduce.py --all --output outputs/verification
```

Use a fresh output directory for each run. The [reproduction report](reproduction.json) records each target and its output hashes. The [test record](results.json) gives the environment, example results and replay errors.

## Training checks

At commit `bd6a4dd` we replayed the first 202 full-batch updates of three runs on CPU, comparing the saved weights at labels 0 and 200. The runs were one-layer ReLU addition with seed 42, one-layer GELU addition with seed 777 and three-layer ReLU multiplication with seed 777 (archived as addition). The maximum absolute weight error at label 200 was below 1e-11 in each case. For these short checks we reduced the subsequent geometry to 12 prompts. The full runs use 200.

Short checks leave uncertainty about later training, particularly for the 17 reconstructed configurations. The [earlier adapter checks](model_compatibility.json) cover model compatibility. The complete training and intervention cohorts were not rerun for this release.
