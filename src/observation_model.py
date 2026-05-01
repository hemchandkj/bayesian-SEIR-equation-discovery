from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def mean_to_negative_binomial_params(mu: np.ndarray, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert mean/dispersion parameterization to NumPy's negative binomial parameters.

    Uses the NB2 parameterization:
        Var(Y) = mu + mu^2 / phi

    NumPy expects:
        negative_binomial(n, p)
    where:
        n = phi
        p = phi / (phi + mu)

    Parameters
    ----------
    mu : np.ndarray
        Mean count array, must be non-negative.
    phi : float
        Dispersion parameter, must be positive.
        Smaller phi => more over-dispersion.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        n and p parameters for np.random.Generator.negative_binomial
    """
    mu = np.asarray(mu, dtype=float)

    if np.any(mu < 0):
        raise ValueError("mu must be non-negative")
    if phi <= 0:
        raise ValueError("phi must be positive")

    n = np.full_like(mu, fill_value=phi, dtype=float)
    p = np.where(mu > 0, phi / (phi + mu), 1.0)
    return n, p


def generate_observations(
    true_incidence: np.ndarray,
    reporting_rate: float,
    dispersion: float,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Generate observed epidemic counts from latent incidence.

    Observation model:
        mean_reported = reporting_rate * true_incidence
        observed ~ NegativeBinomial(mean=mean_reported, dispersion=dispersion)

    Parameters
    ----------
    true_incidence : np.ndarray
        Latent daily incidence, must be non-negative.
    reporting_rate : float
        Fraction of cases reported, must be in (0, 1].
    dispersion : float
        Negative binomial dispersion parameter phi > 0.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary containing latent incidence, expected reported counts,
        observed noisy counts, and parameters used.
    """
    true_incidence = np.asarray(true_incidence, dtype=float)

    if np.any(true_incidence < 0):
        raise ValueError("true_incidence must be non-negative")
    if not (0 < reporting_rate <= 1):
        raise ValueError("reporting_rate must be in (0, 1]")
    if dispersion <= 0:
        raise ValueError("dispersion must be positive")

    rng = np.random.default_rng(seed)

    mean_reported = reporting_rate * true_incidence
    n, p = mean_to_negative_binomial_params(mean_reported, phi=dispersion)
    observed_counts = rng.negative_binomial(n=n, p=p)

    return {
        "true_incidence": true_incidence,
        "mean_reported": mean_reported,
        "observed_counts": observed_counts.astype(int),
        "reporting_rate": np.array(reporting_rate),
        "dispersion": np.array(dispersion),
    }


def add_under_reporting(true_incidence: np.ndarray, reporting_rate: float) -> np.ndarray:
    """
    Apply deterministic under-reporting without stochastic noise.
    """
    true_incidence = np.asarray(true_incidence, dtype=float)
    if np.any(true_incidence < 0):
        raise ValueError("true_incidence must be non-negative")
    if not (0 < reporting_rate <= 1):
        raise ValueError("reporting_rate must be in (0, 1]")
    return reporting_rate * true_incidence


if __name__ == "__main__":
    latent = np.array([0, 1, 3, 8, 15, 22, 19, 10, 5, 2], dtype=float)
    out = generate_observations(
        true_incidence=latent,
        reporting_rate=0.4,
        dispersion=5.0,
        seed=42,
    )
    print("Latent incidence: ", out["true_incidence"])
    print("Mean reported:    ", np.round(out["mean_reported"], 2))
    print("Observed counts:  ", out["observed_counts"])
