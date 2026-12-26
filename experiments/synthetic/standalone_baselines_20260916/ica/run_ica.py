"""Windowed FastICA using the frozen PCA subspace and the PCA evaluation protocol."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from beartype import beartype
from einops import rearrange, reduce
from jaxtyping import Float, jaxtyped
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from experiments.synthetic.standalone_baselines_20260916.pca import run_pca as pca

OUT = Path(__file__).resolve().parent
SYNTHETIC = OUT.parents[1]
DATA = SYNTHETIC / "data/matryoshka_overlap"
WINDOWS = SYNTHETIC / "outputs/runs/temporal_transformer/analysis_windows.csv"
OPTIONS = dict(algorithm="parallel", whiten=False, fun="cube", tol=1e-4, max_iter=1500)
SEEDS = range(5)


@beartype
def load_inputs() -> tuple[dict, dict, pd.DataFrame]:
    """Verify the frozen PCA fit and its data, allowing CRLF in text checkouts.

    Returns:
        PCA fit arrays, reference diagnostics and matching trajectory metadata.

    Raises:
        ValueError: An input differs from the frozen PCA record.
    """
    manifest = json.loads((pca.OUT / "artifact_manifest.json").read_text())
    hashes = json.loads((pca.OUT / "summary.json").read_text())["hashes"]
    for name in ("pca_fit.npz", "diagnostics.npz"):
        hashes[str((pca.OUT / name).relative_to(pca.ROOT))] = manifest[name]["sha256"]
    for name, expected in hashes.items():
        path = pca.ROOT / name
        raw = path.read_bytes()
        if path.suffix in (".json", ".csv"):
            raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"PCA input checksum mismatch for {name}")
    with np.load(pca.OUT / "pca_fit.npz") as fit, np.load(pca.OUT / "diagnostics.npz") as diag:
        fitted, reference = dict(fit), dict(diag)
    windows = pd.read_csv(WINDOWS)
    np.testing.assert_array_equal(fitted["starts"], windows.start)
    np.testing.assert_array_equal(reference["clean_mask"], windows.ramp_clean)
    return fitted, reference, windows


@jaxtyped(typechecker=beartype)
def whiten(
    scores: Float[np.ndarray, "n k"],
) -> tuple[Float[np.ndarray, "n k"], Float[np.ndarray, " k"]]:
    """Scale centered orthogonal PCA scores to unit population variance.

    Args:
        scores: One row per window and one column per retained principal axis.

    Returns:
        Whitened scores and the original population standard deviation of each PC.
    """
    scale = scores.std(axis=0)
    x = np.ascontiguousarray(scores / scale)
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-11)
    np.testing.assert_allclose(x.T @ x / len(x), np.eye(len(scale)), atol=1e-11)
    return x, scale


@jaxtyped(typechecker=beartype)
def fit_rotations(x: Float[np.ndarray, "11981 128"]) -> None:
    """Fit every seed with identical settings and retain any convergence failures.

    Args:
        x: Whitened PCA scores shared by all seeds.
    """
    rotations, iterations, converged = [], [], []
    for seed in SEEDS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = FastICA(random_state=seed, **OPTIONS).fit(x)
        rotations.append(model.components_)
        iterations.append(model.n_iter_)
        converged.append(not any(issubclass(w.category, ConvergenceWarning) for w in caught))
        print(f"seed={seed} iterations={model.n_iter_} converged={converged[-1]}", flush=True)
    np.savez_compressed(
        OUT / "fit.npz",
        rotation=rotations,
        iterations=iterations,
        converged=converged,
        seeds=list(SEEDS),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        settings=json.dumps(OPTIONS, sort_keys=True),
    )


@jaxtyped(typechecker=beartype)
def project(
    x: Float[np.ndarray, "n k"],
    scale: Float[np.ndarray, " k"],
    components: Float[np.ndarray, "k d"],
    rotation: Float[np.ndarray, "k k"],
) -> tuple[Float[np.ndarray, "n k"], Float[np.ndarray, "k d"]]:
    """Map whitened scores to ICs and undo whitening in the count-space decoder.

    Args:
        x: Whitened PC scores for the recording.
        scale: Population standard deviations of the original PC scores.
        components: PCA directions, with one row per PC.
        rotation: FastICA unmixing matrix on the whitened subspace.

    Returns:
        Signed IC scores and mixing vectors. Their matrix product recovers the
        same centered rank-128 reconstruction as the original PCA projection.
    """
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(len(scale)), atol=1e-10)
    scores = x @ rotation.T
    mixing = (rotation * scale) @ components
    np.testing.assert_allclose(scores @ rotation, x, atol=1e-10)
    return scores, mixing


@jaxtyped(typechecker=beartype)
def evaluate(
    scores: Float[np.ndarray, "n k"],
    mixing: Float[np.ndarray, "k 2000"],
    reference: dict,
    windows: pd.DataFrame,
    position: Float[np.ndarray, " samples"],
) -> dict:
    """Evaluate signed axes with the frozen PCA protocol.

    Args:
        scores: Signed component scores for all windows.
        mixing: Count-space mixing vectors in time-then-unit order.
        reference: Frozen exact fields and raw window midpoints.
        windows: Trajectory metadata in the same order as scores.
        position: Raw position samples at 10-ms resolution.

    Returns:
        Per-component diagnostics, zero-based selected indices and trajectories.
    """
    curves = pca.tuning(scores, reference["midpoint"])
    corr = pca.correlations(reference["exact_fields"], curves)
    _, distinct = linear_sum_assignment(-np.abs(corr))
    loadings = rearrange(mixing, "k (time unit) -> k time unit", time=20)
    energy = reduce(loadings**2, "k time unit -> k unit", "sum")
    energy /= energy.sum(axis=1, keepdims=True)

    clean, _ = pca.matched_auc(scores, windows, 40, "ramp_clean")
    global_auc, _ = pca.matched_auc(scores, windows, 10, "clean")
    best = np.abs(clean - 0.5).argmax()
    pair = energy[:, :2].sum(axis=1)
    structural = (
        (pair >= 0.5 * energy[:, :4].sum(axis=1))
        & (energy[:, :2].min(axis=1) >= 0.1 * pair)
        & (pair / 2 >= 2 * energy[:, 4:].mean(axis=1))
    )
    result = dict(
        spatial_tuning=curves,
        shape_correlation=corr,
        unit_energy=energy,
        independent=np.abs(corr).argmax(axis=1),
        distinct=distinct,
        right_clean_auc=clean,
        right_global_auc=global_auc,
        passes_pair_structure=structural,
        direction_component=best,
        direction_loadings=loadings[best, :, :4],
    )
    starts = windows.start.to_numpy()
    for label, side in (("forward", 1), ("backward", -1)):
        oriented = scores[:, best] * (side if clean[best] >= 0.5 else -side)
        for pool, mask in (
            ("unrestricted", np.ones(len(scores), bool)),
            ("clean_crossing", windows.ramp_clean.to_numpy()),
        ):
            idx = pca.top_disjoint(oriented, starts, mask)
            result[f"{label}_{pool}_indices"] = idx
            result[f"{label}_{pool}_trajectories"] = position[starts[idx, None] + np.arange(100)]
    return result


@beartype
def summarize(data: dict, windows: pd.DataFrame) -> dict:
    """Summarize one fit using one-based component and cell identifiers.

    Args:
        data: Diagnostics from evaluate.
        windows: Trajectory metadata used to count the two tails.

    Returns:
        Spatial and directional results with a sign for each selected axis.
    """
    corr, energy = data["shape_correlation"], data["unit_energy"]
    dominant = energy.argmax(axis=1)
    result = {}
    for rule in ("independent", "distinct"):
        ids = data[rule]
        signed = corr[np.arange(4), ids]
        result[rule] = dict(
            oriented_ic=((ids + 1) * np.where(signed >= 0, 1, -1)).tolist(),
            shape_r=abs(signed).tolist(),
            target_energy=energy[ids, np.arange(4)].tolist(),
            dominant_unit=(dominant[ids] + 1).tolist(),
            span_m=[
                pca.width(np.sign(r) * data["spatial_tuning"][i]) for i, r in zip(ids, signed)
            ],
        )
    result["dominant_counts"] = np.bincount(dominant, minlength=4)[:4].tolist()
    result["max_energy"] = energy[:, :4].max(axis=0).tolist()
    result["best_dominant_r"] = [
        float(abs(row[dominant == cell]).max()) if cell in dominant else None
        for cell, row in enumerate(corr)
    ]
    best = data["direction_component"]
    clean = data["right_clean_auc"]
    auc = np.maximum(clean, 1 - clean)
    global_auc = data["right_global_auc"][best]
    pair = data["passes_pair_structure"]
    direction = dict(
        forward_ic=int((best + 1) * (1 if clean[best] >= 0.5 else -1)),
        clean_auc=float(auc[best]),
        global_auc=float(global_auc if clean[best] >= 0.5 else 1 - global_auc),
        place_unit_energy=energy[best, :4].tolist(),
        pair_structure_count=int(pair.sum()),
        best_pair_auc=float(auc[pair].max()) if pair.any() else None,
    )
    for label, side in (("forward", 1), ("backward", -1)):
        for pool in ("unrestricted", "clean_crossing"):
            subset = windows.iloc[data[f"{label}_{pool}_indices"]]
            direction[f"{label}_{pool}"] = dict(
                n=len(subset),
                preferred=int((subset.direction == side).sum()),
                clean_crossings=int(subset.ramp_clean.sum()),
                mean_position=float(subset.position.mean()),
            )
    result["direction"] = direction
    return result


@beartype
def main() -> None:
    """Evaluate saved rotations, optionally regenerating them from the PCA fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Refit all five ICA rotations.")
    args = parser.parse_args()
    fitted, reference, windows = load_inputs()
    position = np.load(DATA / "positions.npy")
    x, scale = whiten(fitted["scores"])
    if args.refit:
        fit_rotations(x)
    with np.load(OUT / "fit.npz") as saved:
        fit = dict(saved)
    np.testing.assert_array_equal(fit["seeds"], list(SEEDS))
    if json.loads(str(fit["settings"])) != OPTIONS:
        raise ValueError("Saved ICA solver settings differ. Use --refit to regenerate.")
    results, runs = [], []
    for seed in SEEDS:
        scores, mixing = project(x, scale, fitted["components"], fit["rotation"][seed])
        data = evaluate(scores, mixing, reference, windows, position)
        results.append(data)
        runs.append(
            dict(
                seed=seed,
                iterations=int(fit["iterations"][seed]),
                converged=bool(fit["converged"][seed]),
                **summarize(data, windows),
            )
        )
    np.savez_compressed(
        OUT / "diagnostics.npz",
        position_centers=reference["position_centers"],
        exact_fields=reference["exact_fields"],
        seeds=fit["seeds"],
        **{k: np.stack([d[k] for d in results]) for k in results[0]},
    )
    summary = dict(
        method="FastICA on unit-variance scores of the frozen unscaled 128-PC fit",
        settings=OPTIONS,
        sklearn=str(fit["sklearn"]),
        numpy=str(fit["numpy"]),
        runs=runs,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
