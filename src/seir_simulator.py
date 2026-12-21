from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional

import numpy as np


ModelType = Literal["sir", "seir"]


@dataclass
class SEIRParameters:
    beta: float
    gamma: float
    sigma: Optional[float] = None


def _validate_inputs(
    population: int,
    days: int,
    initial_infected: float,
    initial_recovered: float,
    initial_exposed: float,
    params: SEIRParameters,
    model: ModelType,
) -> None:
    if model not in ("sir", "seir"):
        raise ValueError("model must be 'sir' or 'seir'")
    if model == "sir" and initial_exposed != 0:
        raise ValueError("initial_exposed must be zero for model='sir'")
    if not np.isfinite([initial_infected, initial_recovered, initial_exposed]).all():
        raise ValueError("initial compartment values must be finite")
    if not np.isfinite(population) or population <= 0:
        raise ValueError("population must be positive")
    if days <= 0:
        raise ValueError("days must be positive")
    if initial_infected < 0 or initial_recovered < 0 or initial_exposed < 0:
        raise ValueError("initial compartment values must be non-negative")
    if initial_infected + initial_recovered + initial_exposed >= population:
        raise ValueError("initial compartments must sum to less than population")
    if not np.isfinite([params.beta, params.gamma]).all():
        raise ValueError("beta and gamma must be finite")
    if params.beta <= 0 or params.gamma <= 0:
        raise ValueError("beta and gamma must be positive")
    if model == "seir":
        if params.sigma is None or not np.isfinite(params.sigma) or params.sigma <= 0:
            raise ValueError("sigma must be finite and positive for model='seir'")


def simulate_epidemic(
    population: int,
    days: int,
    params: SEIRParameters,
    model: ModelType = "seir",
    initial_infected: float = 1.0,
    initial_recovered: float = 0.0,
    initial_exposed: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Simulate a discrete-time SIR or SEIR epidemic model.

    Parameters
    ----------
    population : int
        Total population size.
    days : int
        Number of days to simulate.
    params : SEIRParameters
        Model parameters. For SIR use beta and gamma.
        For SEIR also provide sigma.
    model : {"sir", "seir"}
        Epidemic model type.
    initial_infected : float
        Initial infected population.
    initial_recovered : float
        Initial recovered population.
    initial_exposed : float
        Initial exposed population. Must be zero for SIR.

    Returns
    -------
    dict
        States include day zero. Flow entry t covers the interval [t, t+1).
        For SIR, new_exposed and new_infectious both record the S to I flow.

    Raises
    ------
    ValueError
        If inputs are invalid or a one-day flow exceeds its source compartment.
    """
    _validate_inputs(
        population=population,
        days=days,
        initial_infected=initial_infected,
        initial_recovered=initial_recovered,
        initial_exposed=initial_exposed,
        params=params,
        model=model,
    )

    s0 = float(population - initial_infected - initial_recovered - initial_exposed)
    e0 = float(initial_exposed) if model == "seir" else 0.0
    i0 = float(initial_infected)
    r0 = float(initial_recovered)

    s = np.zeros(days + 1, dtype=float)
    e = np.zeros(days + 1, dtype=float)
    i = np.zeros(days + 1, dtype=float)
    r = np.zeros(days + 1, dtype=float)

    new_exposed = np.zeros(days, dtype=float)
    new_infectious = np.zeros(days, dtype=float)
    new_recovered = np.zeros(days, dtype=float)

    s[0], e[0], i[0], r[0] = s0, e0, i0, r0

    for t in range(days):
        infections = params.beta * s[t] * i[t] / population
        recoveries = params.gamma * i[t]
        progression = params.sigma * e[t] if model == "seir" else infections

        if infections > s[t] or recoveries > i[t] or (model == "seir" and progression > e[t]):
            raise ValueError(f"Daily flow exceeds its source compartment on day {t}")

        s[t + 1] = s[t] - infections
        if model == "seir":
            e[t + 1] = e[t] + infections - progression
        i[t + 1] = i[t] + progression - recoveries
        r[t + 1] = r[t] + recoveries

        new_exposed[t] = infections
        new_infectious[t] = progression
        new_recovered[t] = recoveries

    return {
        "time": np.arange(days + 1),
        "S": s,
        "E": e,
        "I": i,
        "R": r,
        "new_exposed": new_exposed,
        "new_infectious": new_infectious,
        "new_recovered": new_recovered,
        "population": np.full(days + 1, population, dtype=float),
        "model": np.array([model] * (days + 1), dtype=object),
    }


if __name__ == "__main__":
    params = SEIRParameters(beta=0.3, sigma=0.2, gamma=0.1)
    out = simulate_epidemic(population=1000, days=160, params=params, model="seir")
    print("Peak infected:", out["I"].max())
    print("Peak day:", out["I"].argmax())
