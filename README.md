# Bayesian SEIR and Equation Discovery

How much of an epidemic’s underlying dynamics can we recover from incomplete, noisy reports? This project starts with a controlled experiment. It simulates an epidemic, then generates the counts an observer might see. Because the underlying trajectory is known, it can serve as a reference for testing inference methods.

**Implemented** — deterministic, discrete-time SIR and SEIR models and a negative binomial observation model for synthetic data.

**Planned** — Bayesian parameter estimation (MAP and MCMC), posterior predictive checks and recovery of governing equations from inferred trajectories.

![Synthetic SEIR example. The exposed population peaks before the infectious population. Daily reports fluctuate around the expected count.](examples/synthetic_counts.svg)

The left panel shows how many people are in each of two compartments at a given time. The right panel shows daily reports generated from the **flow into the infectious compartment**. A person can remain infectious for several days but contributes to this flow only once.

## Reproduce the figure

From the repository root, use a Python environment with NumPy and Matplotlib. The two model modules require only NumPy. The broader research dependencies in [requirements.txt](requirements.txt) are optional for this example.

```bash
python -m pip install numpy "matplotlib>=3.6"
python -m examples.synthetic_counts
python -m unittest discover -s tests -v
```

The [example script](examples/synthetic_counts.py) writes the figure to `examples/synthetic_counts.svg`. It starts with one infectious person, 999 susceptible people and no one exposed or recovered. With a one-day step and $\beta=0.3$, $\sigma=0.2$ and $\gamma=0.1$, the infectious population peaks on **day 77** at about **202 people**.

Over 160 days the model predicts **377.29 reports in expectation** at a 40% reporting rate. With dispersion 5 and seed 42, the example produced **396 reports** using Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8. The simulated compartment sizes are continuous. The sampled reports are integer counts.

## Use the models in Python

```python
from src.seir_simulator import SEIRParameters, simulate_epidemic
from src.observation_model import generate_observations

params = SEIRParameters(beta=0.3, sigma=0.2, gamma=0.1)
sim = simulate_epidemic(population=1000, days=160, params=params, model="seir")
obs = generate_observations(
    sim["new_infectious"], reporting_rate=0.4, dispersion=5.0, seed=42
)
print(obs["observed_counts"].sum())
```

## Model and time convention

The [simulator](src/seir_simulator.py) tracks susceptible ($S$), exposed ($E$), infectious ($I$) and recovered ($R$) people in a closed population of size $N$. In SEIR, the daily flows are

$$
a_t = \beta S_t I_t / N, \qquad b_t = \sigma E_t, \qquad c_t = \gamma I_t.
$$

All flows use the state at the beginning of the day. The update is

$$
(S, E, I, R)_{t+1} = (S, E, I, R)_t + (-a_t, a_t-b_t, b_t-c_t, c_t).
$$

SIR skips the exposed compartment, so $E_t=0$ and $b_t=a_t$. The simulator rejects a step if a flow would remove more people than its source compartment contains.

| Output | Meaning | Length for a run of D days |
| --- | --- | --- |
| `S`, `E`, `I`, `R` | Compartment sizes, including the initial state | D + 1 |
| `new_exposed` | People leaving the susceptible compartment | D |
| `new_infectious` | People entering the infectious compartment | D |
| `new_recovered` | People entering the recovered compartment | D |

Flow index `t` covers the transition from state `t` to state `t + 1`. Use `sim["time"][1:]` to plot flows by the day on which each interval ends.

## From incidence to reports

The [observation model](src/observation_model.py) takes a daily incidence series. The example uses $b_t$, a reporting rate $\rho$ and dispersion $\phi$. For the daily report count $Y_t$, the negative binomial model gives

$$
\mathbb{E}[Y_t] = \mu_t = \rho b_t, \qquad
\operatorname{Var}(Y_t) = \mu_t + \mu_t^2/\phi.
$$

The reporting rate scales the mean. It does not cap the sampled count, so reports can exceed the underlying daily incidence. This example omits reporting delays and uses synthetic data throughout.

## Tests and citation

The [tests](tests/test_models.py) check population conservation, daily flow indexing, invalid inputs, negative binomial moments and repeatability with a fixed seed.

For academic use, see [CITATION.cff](CITATION.cff). The code is available under the [MIT License](LICENSE).
