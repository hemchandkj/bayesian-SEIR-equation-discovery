"""Generate the README figure from synthetic data with a fixed random seed."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from src.observation_model import generate_observations
from src.seir_simulator import SEIRParameters, simulate_epidemic


def main():
    sim = simulate_epidemic(
        population=1000,
        days=160,
        params=SEIRParameters(beta=0.3, sigma=0.2, gamma=0.1),
        model="seir",
    )
    obs = generate_observations(
        sim["new_infectious"], reporting_rate=0.4, dispersion=5.0, seed=42
    )
    peak = sim["I"].argmax()
    print(f'Peak infectious population: {sim["I"][peak]:.2f} on day {peak}')
    print(f'Expected total reports: {obs["mean_reported"].sum():.2f}')
    print(f'Sampled total reports: {obs["observed_counts"].sum()}')

    mpl.rcParams.update({"svg.hashsalt": "seir-example", "svg.fonttype": "none"})
    fig, (states, counts) = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.16, wspace=0.23)
    navy, teal, orange = "#162e49", "#087c72", "#b14620"
    fig.text(0.07, 0.9, "From simulated infections to reported counts",
             fontsize=18, weight="bold", color=navy)
    fig.text(0.07, 0.82, "Synthetic SEIR series   /   1,000 people   /   40% reporting rate",
             fontsize=11, color="#46576a")

    time = sim["time"]
    for name, label, colour, style in [
        ("I", "Infectious", navy, "-"),
        ("E", "Exposed", teal, "--"),
    ]:
        states.plot(time, sim[name], style, color=colour, lw=2.4, label=label)
    states.set_ylabel("People")
    # A flow at index t spans the day ending at t + 1.
    days = time[1:]
    counts.plot(days, obs["mean_reported"], color=teal, lw=2.4, label="Expected reports")
    counts.scatter(days, obs["observed_counts"], s=16, facecolor="none",
                   edgecolor=orange, lw=1.0, label="Sampled reports", zorder=3)
    counts.set_ylabel("Reports per day")

    for ax in (states, counts):
        ax.set(xlim=(0, 160), xticks=range(0, 161, 40), xlabel="Day")
        ax.set_ylim(bottom=-0.025 * ax.get_ylim()[1])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9caebb")
        ax.tick_params(length=0, pad=6, colors=navy)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ea")
        ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=navy)
    output = Path(__file__).with_suffix(".svg")
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)
    # Keep generated SVG paths free of trailing whitespace in Git diffs.
    lines = output.read_text(encoding="utf-8").splitlines()
    output.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")


if __name__ == "__main__":
    main()
