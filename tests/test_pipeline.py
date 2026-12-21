"""Run with: python -m unittest discover tests"""

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import run_pipeline  # noqa: E402
from src.clustering import cluster_states, match_clusters_to_states  # noqa: E402
from src.compute_features import compute_firing_rates  # noqa: E402
from src.simulate_spikes import simulate_spikes  # noqa: E402


class Matching(unittest.TestCase):
    def test_undoes_any_renumbering(self):
        rng = np.random.default_rng(0)
        truth = rng.integers(0, 4, 500)
        for _ in range(24):
            np.testing.assert_array_equal(match_clusters_to_states(rng.permutation(4)[truth], truth), truth)

    def test_copes_with_a_state_that_never_occurs(self):
        truth = np.array([0, 0, 2, 2, 3, 3])
        np.testing.assert_array_equal(match_clusters_to_states(np.array([3, 3, 1, 1, 0, 0]), truth), truth)

    def test_only_renames_and_never_moves_a_timestep(self):
        rng = np.random.default_rng(1)
        labels, truth = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
        matched = match_clusters_to_states(labels, truth)
        self.assertEqual(len(set(zip(labels.tolist(), matched.tolist()))), 4)


class Recovery(unittest.TestCase):
    def test_each_cluster_gets_the_right_name_for_many_simulations(self):
        for seed in range(10):
            spikes, truth = simulate_spikes(seed=seed)
            labels = match_clusters_to_states(cluster_states(compute_firing_rates(spikes)), truth)
            for state in np.unique(truth):
                self.assertGreater(np.mean(labels[truth == state] == state), 0.9, (seed, state))


    def test_smoothing_is_what_makes_the_states_recoverable(self):
        """The three numbers in the README's table."""
        spikes, truth = simulate_spikes()
        rates = compute_firing_rates(spikes)
        inputs = {"raw": spikes.T.astype(float), "two components": PCA(2).fit_transform(rates), "rates": rates}
        score = {name: adjusted_rand_score(truth, cluster_states(x, k=4)) for name, x in inputs.items()}
        self.assertAlmostEqual(score["raw"], 0.50, delta=0.05)
        self.assertAlmostEqual(score["two components"], 0.92, delta=0.03)
        self.assertAlmostEqual(score["rates"], 0.98, delta=0.01)


class Pipeline(unittest.TestCase):
    def run_pipeline(self, **kwargs):
        with tempfile.TemporaryDirectory() as out, patch.object(run_pipeline, "RESULTS_DIR", out):
            with contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.run(**kwargs)
            files = {p.name for p in pathlib.Path(out).iterdir()}
            results = json.loads((pathlib.Path(out) / "summary.json").read_text())["results"]
            return files, results, (pathlib.Path(out) / "RESULTS.md").read_text()

    def test_simulated_run_reports_the_right_sizes_under_the_right_names(self):
        files, results, report = self.run_pipeline()
        self.assertEqual(len(files), 8)
        self.assertGreater(results["adjusted_rand_index"], 0.95)
        for name, size in results["true_state_sizes"].items():
            self.assertLess(abs(results["cluster_sizes"][name] - size), 30, name)
            self.assertIn(f"| {name} | {results['cluster_sizes'][name]} | {size} |", report)

    def test_real_recording_claims_no_ground_truth_and_can_be_small(self):
        spikes, _ = simulate_spikes(n_neurons=12, n_timesteps=400)
        with patch("loaders.nwb_loader.load_nwb_spikes", return_value=(spikes, np.zeros(400, int))) as load:
            files, results, report = self.run_pipeline(mode="real", dandiset="000409")
        load.assert_called_once_with("000409")
        self.assertEqual(len(files), 8)
        self.assertNotIn("adjusted_rand_index", results)
        self.assertEqual(list(results["cluster_sizes"]), ["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4"])
        self.assertNotIn("Rest", report)


if __name__ == "__main__":
    unittest.main()
