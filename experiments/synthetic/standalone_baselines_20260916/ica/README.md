# Windowed FastICA on the synthetic place-cell recording

Run from the repository root. The first command recomputes the diagnostics from
the five saved rotations. Append `--refit` to regenerate the rotations too.
Both commands use the original PCA inputs without modifying them.

```bash
uv run --no-sync python -m experiments.synthetic.standalone_baselines_20260916.ica.run_ica
uv run --no-sync python -m pytest -q experiments/synthetic/standalone_baselines_20260916/ica
```

## Fit

The frozen [PCA fit](../pca/REPORT.md) uses all 11,981 overlapping 1-s windows
in the 600-s recording. Each row concatenates twenty consecutive 50-ms count
vectors of 100 units with a 50-ms stride. Columns were centered without scaling.
The 128 retained PCs account for 15.645% of the centered variance. The script
checks the original input and PCA array hashes and the alignment of window starts.

We divide these PC scores by their population standard deviations once. This is
the only whitening step. Scikit-learn 1.5.2 fits symmetric FastICA to the
resulting 128-dimensional observations with internal whitening disabled, cubic
nonlinearity, tolerance 0.0001, and a 1,500-iteration cap. In a seed-0 convergence
pilot, logcosh and exp reached 500 iterations without converging, while cube
converged in 251. All five cubic fits converged in 251, 181, 235, 188 and 346
iterations for seeds 0–4, respectively. Four BLAS threads were used.

If S holds the original PC scores, D their diagonal scale matrix, V the PCA
components in rows and W the FastICA rotation, signed scores are
`S @ inv(D) @ W.T`. The count-space mixing vectors are rows of `W @ D @ V`.
Their product with the scores preserves the PCA reconstruction. Unit fractions
sum squared mixing weights over time and divide by total squared weight per IC.

## Results

Spatial tuning averages signed scores across all windows in 40 equal bins of
the midpoint position (average of raw samples 49 and 50). Each cell's best
absolute Pearson correlation with its exact field selected a different IC in
every seed. A one-to-one assignment maximizing total absolute correlation
therefore produced the same answers. All summaries below describe five fits
on the same recording.

| Cell | Median absolute r | Range | Median target energy | Strongest unit in all fits |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.944 | 0.940–0.957 | 53.3% | 1 |
| 2 | 0.966 | 0.946–0.974 | 51.4% | 2 |
| 3, broad | 0.934 | 0.898–0.969 | 26.3% | 3 |
| 4, narrow | 0.964 | 0.950–0.975 | 16.1% | 3 |

Other ICs had cell 4 as their strongest unit in all five fits. Their best
narrow-field correlations ranged from 0.766 to 0.964, with median 0.910.
A good tuning match alone gives limited evidence about source identity.

Direction scores use [the PCA evaluator](../pca/run_pca.py) on the same mean-position
bins, crossing masks and global eligibility masks. Within each eligible bin
with at least ten windows per direction, we compute rightward AUROC, giving
ties half credit. We weight bins by the smaller directional count, then choose
the orientation maximizing the pooled clean-crossing AUROC for each IC.
The best of 128 axes per run reached a median of 0.864 (0.850–0.889). Keeping
the same sign for full-track evaluation gave 0.456 (0.453–0.466). Cell 2
supplied 81.7–86.9% of these axes' mixing energy. Among ICs passing the PCA
pair-structure screen, the best crossing AUROC ranged from 0.584 to 0.638.

Greedy selection of the 16 highest nonoverlapping windows per signed tail
gave 6–8 forward and 7–9 backward matches across the full recording. Restricting
the candidate pool to clean crossings gave 16 forward and 11–14 backward
matches. The two tails describe a single axis per fit. All searches and scoring
used the fit recording, so results are descriptive. The SED spatial study used
different per-bin inputs and a separate nonnegative feature selection rule.

## Files

- `fit.npz` stores the rotations, seeds, convergence records and fit settings.
- `summary.json` gives per-seed results with signed one-based IC numbers.
- `diagnostics.npz` stores shared `position_centers` and `exact_fields`.
  Arrays with a leading seed dimension include `spatial_tuning` (5, 128, 40),
  `shape_correlation` (5, 4, 128), `unit_energy` (5, 128, 100),
  `right_clean_auc`, `right_global_auc`, the four trajectory pools and their
  indices. All array indices are zero-based. To orient the selected spatial
  curves for seed s, use the following snippet with the loaded diagnostics d.

```python
ids = d["distinct"][s]
r = d["shape_correlation"][s, np.arange(4), ids]
curves = np.sign(r[:, None]) * d["spatial_tuning"][s, ids]
```


## Manuscript figure

From the repository root, run
`uv run --no-sync python -m experiments.synthetic.standalone_baselines_20260916.ica.figure`
to render `paper/icml_paper/figures/linear_baselines.pdf` from saved PCA and ICA results.
This step does not fit models or select components.
