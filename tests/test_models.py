"""Regression checks for the deterministic dynamics and observation model."""

import unittest

import numpy as np

from src.observation_model import (
    add_under_reporting,
    generate_observations,
    mean_to_negative_binomial_params,
)
from src.seir_simulator import SEIRParameters, simulate_epidemic


class DynamicsTests(unittest.TestCase):
    params = SEIRParameters(beta=0.3, sigma=0.2, gamma=0.1)

    def test_conservation_and_flow_alignment(self):
        for model in ("sir", "seir"):
            with self.subTest(model=model):
                out = simulate_epidemic(1000, 160, self.params, model=model)
                states = np.stack([out[key] for key in "SEIR"])
                self.assertEqual(states.shape, (4, 161))
                self.assertTrue((states >= 0).all())
                np.testing.assert_allclose(states.sum(axis=0), 1000, rtol=1e-12)
                np.testing.assert_allclose(-np.diff(out["S"]), out["new_exposed"], atol=1e-12)
                np.testing.assert_allclose(
                    np.diff(out["I"]), out["new_infectious"] - out["new_recovered"],
                    atol=1e-12,
                )
                np.testing.assert_allclose(np.diff(out["R"]), out["new_recovered"], atol=1e-12)

    def test_first_step_distinguishes_exposure_from_infectious_onset(self):
        sir = simulate_epidemic(100, 1, self.params, model="sir")
        seir = simulate_epidemic(100, 1, self.params, model="seir")
        self.assertAlmostEqual(sir["new_infectious"][0], 0.297)
        self.assertAlmostEqual(seir["new_exposed"][0], 0.297)
        self.assertEqual(seir["new_infectious"][0], 0)
        self.assertAlmostEqual(seir["I"][1], 0.9)

    def test_sir_cannot_silently_drop_exposed_people(self):
        with self.assertRaisesRegex(ValueError, "initial_exposed"):
            simulate_epidemic(1000, 3, self.params, model="sir", initial_exposed=10)

    def test_unknown_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "model"):
            simulate_epidemic(100, 2, self.params, model="other")

    def test_nonfinite_inputs_are_rejected(self):
        for args in ({"initial_infected": np.nan}, {"initial_recovered": np.inf}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                simulate_epidemic(100, 2, self.params, **args)
        for field in ("beta", "gamma", "sigma"):
            values = dict(beta=0.3, gamma=0.1, sigma=0.2)
            values[field] = np.nan
            with self.subTest(field=field), self.assertRaises(ValueError):
                simulate_epidemic(100, 2, SEIRParameters(**values))

    def test_impossible_daily_flows_are_rejected(self):
        for params in (
            SEIRParameters(beta=3, gamma=0.1, sigma=0.2),
            SEIRParameters(beta=0.3, gamma=2, sigma=0.2),
            SEIRParameters(beta=0.3, gamma=0.1, sigma=2),
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                simulate_epidemic(100, 3, params, initial_infected=50, initial_exposed=10)


class ObservationTests(unittest.TestCase):
    def test_negative_binomial_moments(self):
        mu = np.array([0, 2, 15], dtype=float)
        n, p = mean_to_negative_binomial_params(mu, phi=5)
        np.testing.assert_allclose(n * (1 - p) / p, mu)
        np.testing.assert_allclose(n * (1 - p) / p**2, mu + mu**2 / 5)

    def test_reproducible_observation_and_expected_counts(self):
        incidence = np.array([0, 1, 10, 25])
        a = generate_observations(incidence, 0.4, 5, seed=42)
        b = generate_observations(incidence, 0.4, 5, seed=42)
        np.testing.assert_array_equal(a["observed_counts"], b["observed_counts"])
        self.assertEqual(a["observed_counts"][0], 0)
        np.testing.assert_allclose(a["mean_reported"], [0, 0.4, 4, 10])
        np.testing.assert_allclose(a["mean_reported"], add_under_reporting(incidence, 0.4))

    def test_invalid_observations_are_rejected(self):
        for value in (-1, np.nan, np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    add_under_reporting([value], 0.4)
                with self.assertRaises(ValueError):
                    mean_to_negative_binomial_params([value], 5)
                with self.assertRaises(ValueError):
                    generate_observations([1], 0.4, value)
        for rate in (0, 1.2, np.nan):
            with self.assertRaises(ValueError):
                generate_observations([1], rate, 5)


if __name__ == "__main__":
    unittest.main()
