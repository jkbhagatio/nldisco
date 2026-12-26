"""Regression tests for the synthetic windowed ICA comparison."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.synthetic.standalone_baselines_20260916.ica import run_ica as ica


def test_project_preserves_reconstruction_and_source_units():
    """A nontrivial rotation must undo whitening in the count-space decoder."""
    scores = np.array([[3.0, 1.0], [-3.0, 1.0], [3.0, -1.0], [-3.0, -1.0]])
    components = np.eye(2, 3)
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    x, scale = ica.whiten(scores)
    sources, mixing = ica.project(x, scale, components, rotation)
    np.testing.assert_allclose(mixing, [[1.8, -0.8, 0], [2.4, 0.6, 0]])
    np.testing.assert_allclose(sources @ mixing, scores @ components)
    np.testing.assert_allclose(sources.std(axis=0), 1)


def test_signed_identity_rotation_matches_frozen_pca():
    """The same evaluator recovers PCA's published diagnostics under a sign flip."""
    with threadpool_limits(limits=2):
        fitted, reference, windows = ica.load_inputs()
        x, scale = ica.whiten(fitted["scores"])
        sources, mixing = ica.project(x, scale, fitted["components"], -np.eye(128))
        result = ica.evaluate(
            sources, mixing, reference, windows, np.load(ica.DATA / "positions.npy")
        )
    np.testing.assert_allclose(
        result["shape_correlation"], -reference["shape_correlation"], atol=1e-11
    )
    np.testing.assert_allclose(result["unit_energy"], reference["unit_energy"])
    selected = pd.read_csv(ica.pca.OUT / "spatial_selected.csv")
    np.testing.assert_array_equal(result["distinct"], selected.pc - 1)
    direction = pd.read_csv(ica.pca.OUT / "direction_all_candidates.csv")
    for metric in ("right_clean_auc", "right_global_auc"):
        np.testing.assert_allclose(result[metric], 1 - direction[metric], atol=1e-12)
    np.testing.assert_array_equal(result["passes_pair_structure"], direction.passes_pair_structure)
    for key in reference:
        if key.endswith("_indices"):
            np.testing.assert_array_equal(result[key], reference[key])


def test_frozen_ica_rotations_reproduce_all_reported_runs():
    """Check every seed and output array without fitting FastICA again."""
    fitted, reference, windows = ica.load_inputs()
    positions = np.load(ica.DATA / "positions.npy")
    summary = json.loads((ica.OUT / "summary.json").read_text())
    with np.load(ica.OUT / "fit.npz") as fit, np.load(ica.OUT / "diagnostics.npz") as saved:
        diag = dict(saved)
        rotations = fit["rotation"]
        np.testing.assert_array_equal(fit["seeds"], list(ica.SEEDS))
        np.testing.assert_array_equal(diag["seeds"], fit["seeds"])
        assert np.all(fit["converged"])
        assert len(summary["runs"]) == len(ica.SEEDS)
        with threadpool_limits(limits=2):
            x, scale = ica.whiten(fitted["scores"])
            for seed, run in enumerate(summary["runs"]):
                scores, mixing = ica.project(x, scale, fitted["components"], rotations[seed])
                actual = ica.evaluate(scores, mixing, reference, windows, positions)
                for key, value in actual.items():
                    np.testing.assert_allclose(diag[key][seed], value, atol=1e-11)
                assert run["seed"] == seed and run["converged"]
                assert run["iterations"] == fit["iterations"][seed]
                stored = {key: diag[key][seed] for key in actual}
                for key, value in ica.summarize(stored, windows).items():
                    assert run[key] == value
