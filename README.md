# Bayesian SEIR and Equation Discovery

Source code for a research project on Bayesian discrete-time SIR/SEIR modelling of infection time-series, including realistic observation processes, posterior predictive checks, and interpretable equation discovery from latent trajectories.

## Overview

This repository implements a modular workflow for epidemic time-series modelling and scientific discovery. The codebase focuses on:

- discrete-time SIR/SEIR simulation
- realistic observation models with under-reporting and over-dispersed counts
- Bayesian parameter inference using MAP and MCMC
- posterior predictive checks for calibration and uncertainty
- interpretable equation discovery from inferred latent dynamics

The repository is structured as source code rather than exploratory notebooks.

## Repository structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
└── src/
    ├── seir_simulator.py
    ├── observation_model.py
    ├── bayesian_map.py
    ├── bayesian_mcmc.py
    ├── posterior_checks.py
    └── equation_discovery.py
```

## Current modules

- `src/seir_simulator.py`  
  Discrete-time SIR/SEIR simulation with configurable epidemic parameters and compartment trajectories.

- `src/observation_model.py`  
  Observation model for transforming latent incidence into reported counts using under-reporting and negative-binomial noise.
## Scientific scope

The repository supports the following pipeline:

1. simulate latent epidemic dynamics  
2. generate noisy observed infection counts  
3. infer latent mechanisms and model parameters using Bayesian methods  
4. assess fit with posterior predictive checks  
5. recover interpretable governing equations from latent trajectories  
6. benchmark discovery performance on synthetic data  

## Installation

Create a Python environment and install the required packages:

```bash
pip install -r requirements.txt
```

## Minimal example

```python
from src.seir_simulator import SEIRParameters, simulate_epidemic
from src.observation_model import generate_observations

params = SEIRParameters(beta=0.3, sigma=0.2, gamma=0.1)

sim = simulate_epidemic(
    population=1000,
    days=160,
    params=params,
    model="seir",
)

obs = generate_observations(
    true_incidence=sim["new_infectious"],
    reporting_rate=0.4,
    dispersion=5.0,
    seed=42,
)

print(obs["observed_counts"][:10])
```

## Status

The repository is under active development. Current work focuses on simulation, observation modelling, Bayesian inference, and interpretable equation discovery for epidemic time-series.

## Citation

If this repository is used in academic work, please cite it using the metadata provided in `CITATION.cff`.

## License

This repository is released under the MIT License.
