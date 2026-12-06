# Model selection

All three checkpoints share the carbon-only architecture; the output coefficient vector differs. Registry SHA256 values identify the exact trained files. Public aliases model-1, model-2, model-3 (underscores also accepted) and custom JSON paths are supported.

| Metric | model-1 | model-2 | model-3 | GAP-20 |
|---|---:|---:|---:|---:|
| Fresh fullerene force MAE (eV/A) | 0.5321 | 0.5495 | 0.6671 | 0.4133 |
| Fresh amorphous force MAE (eV/A) | 1.0080 | 1.0196 | 1.0863 | 0.7744 |
| Graphene dispersion RMSE (cm^-1) | 46.76 | 45.82 | 44.91 | 22.99 |
| CNT dispersion RMSE (cm^-1) | 29.28 | 29.59 | 29.62 | 29.42 |
| Diamond dispersion RMSE (cm^-1) | 22.07 | 21.74 | 21.39 | 39.54 |
| C60 breathing (reference 496 cm^-1) | 476.51 | 478.37 | 460.70 | not measured here |
| C60 pinch (reference 1467 cm^-1) | 1381.77 | 1365.19 | 1327.85 | not measured here |

Force MAEs use 24 previously reserved indices per class from the same DFT archive; not independent source validation. The three crystal Hessians were calibration targets. Raman comparison is experimental but harmonic isolated/condensed-phase conditions differ. These results do not guarantee rankings for new systems.

Model-1 is the broad-domain default; model-2 gives a near-zero sampled graphdiyne minimum, versus -4.38 cm^-1 for model-1. Model-3 has the strongest tested isotope spatial-contrast accuracy and the original NVE/NVT/NPT coverage. All satisfy the chosen -10 cm^-1 sampled relaxed stability threshold on the five tested crystalline networks. The fixed-geometry CNT Hessian retains a negative mode. Choose based on your own validation, not just this table.
