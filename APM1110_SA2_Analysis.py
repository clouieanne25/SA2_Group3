"""Reproduce the APM1110 SA2 Abalone analysis.

Install dependencies: python -m pip install numpy pandas scipy matplotlib
Run: python APM1110_SA2_Analysis.py
Keep abalone.csv beside this script, or set --data PATH. The original
abalone.data format is also supported. If neither input is present, the
script tries the original UCI download. Results and figures go to --out.
Dataset: Nash et al. (1994), UCI, https://doi.org/10.24432/C55C7W (CC BY 4.0).
"""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


UCI_DATA = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
COLUMNS = ["Sex", "Length", "Diameter", "Height", "Whole", "Shucked",
           "Viscera", "Shell", "Rings"]
LEVELS = ["Low", "Medium", "High"]
SEED = 1110
REPETITIONS = 50_000
SIZES = [10, 30, 50, 100]
TEAL, BLUE, ORANGE = "#137F81", "#225488", "#B05029"


def save_figure(fig, output, filename):
    fig.savefig(output / filename, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def load_data(path):
    """Validate the complete UCI release and audit unusual observations."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(UCI_DATA, path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        has_header = next(csv.reader(stream), []) == COLUMNS
    frame = pd.read_csv(path, header=0 if has_header else None)
    if frame.shape != (4177, 9):
        raise ValueError(f"Expected UCI shape (4177, 9), found {frame.shape}")
    frame.columns = COLUMNS
    numeric = frame[COLUMNS[1:]].apply(pd.to_numeric, errors="raise")
    frame[COLUMNS[1:]] = numeric
    audit = {
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "zero_heights": int(numeric.Height.eq(0).sum()),
        "max_height": float(numeric.Height.max()),
        "max_height_row": int(numeric.Height.idxmax()) + 1,
        "second_height": float(numeric.Height.nlargest(2).iloc[1]),
        "height_gt_length": int(numeric.Height.gt(numeric.Length).sum()),
        "negative_values": int(numeric.lt(0).sum().sum()),
    }
    if audit["missing_cells"] or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Unexpected missing or nonfinite data in the UCI release")
    if set(frame.Sex) != {"F", "M", "I"} or audit["negative_values"]:
        raise ValueError("Unexpected label or negative reading in the UCI release")
    if not numeric.Rings.mod(1).eq(0).all():
        raise ValueError("Rings must be integer counts")
    return frame, audit


def explore(frame, output):
    fields = ["Length", "Whole", "Shucked", "Viscera", "Rings"]
    desc = frame[fields].describe().T.drop(columns="std")
    desc.insert(2, "SD (emp.)", frame[fields].std(ddof=0))
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.65), layout="constrained")
    for ax, field, label in zip(axes, ["Length", "Whole", "Rings"],
                                ["Length (scaled)", "Whole weight (scaled)", "Rings (count)"]):
        values = frame[field]
        bins = np.arange(values.min() - .5, values.max() + 1.5) if field == "Rings" else 25
        ax.hist(values, bins=bins, color=TEAL, edgecolor="white", linewidth=.4)
        ax.set(xlabel=label, ylabel="Observations")
    save_figure(fig, output, "exploration.pdf")
    return desc, frame.Sex.value_counts().reindex(["F", "M", "I"])


def transformation(x, output):
    y = np.log1p(x)
    t_values = np.array([-1., -.5, 0., .5, 1.])
    mgf = np.exp(np.outer(t_values, x)).mean(axis=1)
    summary = pd.DataFrame({
        "Quantity": ["E[X]", "E[Y]", "E[X^2]", "Var(X)", "Var(Y)", "E[Y^2]",
                     "SD(X)", "SD(Y)", "Skewness X", "Skewness Y"],
        "Value": [x.mean(), y.mean(), np.mean(x**2), x.var(), y.var(),
                  np.mean(y**2), x.std(), y.std(), stats.skew(x), stats.skew(y)],
    })
    sorted_x, sorted_y = np.sort(x), np.sort(y)
    unique, counts = np.unique(sorted_x, return_counts=True)
    transformed_support = np.log1p(unique)
    cumulative_counts = counts.cumsum()
    np.testing.assert_array_equal(
        np.searchsorted(sorted_y, transformed_support, side="right"), cumulative_counts
    )
    # Check the inverse between jumps to avoid expm1 rounding across a jump.
    midpoints = (transformed_support[:-1] + transformed_support[1:]) / 2
    np.testing.assert_array_equal(
        np.searchsorted(sorted_x, np.expm1(midpoints), side="right"),
        np.searchsorted(sorted_y, midpoints, side="right"),
    )
    assert np.isclose(np.mean(x**2) - x.mean()**2, x.var())
    assert np.isclose(np.mean(y**2) - y.mean()**2, y.var())
    step = 1e-3
    before, after = np.exp(-step*x).mean(), np.exp(step*x).mean()
    assert np.isclose((after-before)/(2*step), x.mean(), rtol=1e-6)
    assert np.isclose((after-2+before)/step**2, np.mean(x**2), rtol=1e-6)
    ecdf = pd.DataFrame({"X": unique, "count": counts, "mass": counts/len(x),
                         "cdf": cumulative_counts/len(x), "Y": transformed_support})
    ecdf.to_csv(output / "transformation_ecdf.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 4.25), layout="constrained")
    for col, (v, label, color) in enumerate([
        (x, "X = whole weight (scaled)", BLUE), (y, "Y = log(1 + X)", TEAL)
    ]):
        axes[0, col].hist(v, bins=26, weights=np.full(len(v), 1/len(v)),
                          color=color, edgecolor="white", linewidth=.5)
        axes[0, col].set(xlabel=label, ylabel="Relative frequency")
        support, ties = np.unique(v, return_counts=True)
        axes[1, col].step(np.r_[0, support], np.r_[0, ties.cumsum()/len(v)],
                          where="post", color=color, lw=2)
        axes[1, col].set(xlabel=label, ylabel="Cumulative probability", ylim=(0, 1.03))
    save_figure(fig, output, "transformation.pdf")
    return summary, pd.Series(mgf, index=t_values), int(np.sum(x <= .75))


def joint_and_conditional(frame, output):
    length_cut = frame.Length.quantile([1/3, 2/3], interpolation="linear").to_numpy()
    whole_cut = frame.Whole.quantile([1/3, 2/3], interpolation="linear").to_numpy()
    length_bin = pd.cut(frame.Length, [-np.inf, *length_cut, np.inf], labels=LEVELS)
    whole_bin = pd.cut(frame.Whole, [-np.inf, *whole_cut, np.inf], labels=LEVELS)
    counts = pd.crosstab(length_bin, whole_bin).reindex(index=LEVELS, columns=LEVELS)
    joint = counts / len(frame)
    row, col = joint.sum(axis=1), joint.sum(axis=0)
    product = pd.DataFrame(np.outer(row, col), index=LEVELS, columns=LEVELS)
    conditional = joint.div(row, axis=0)
    np.testing.assert_allclose(joint.to_numpy().sum(), 1)
    np.testing.assert_allclose(row, length_bin.value_counts(normalize=True).reindex(LEVELS))
    np.testing.assert_allclose(col, whole_bin.value_counts(normalize=True).reindex(LEVELS))
    np.testing.assert_allclose(conditional.sum(axis=1), 1)
    high_high = (frame.Length.gt(length_cut[1]) & frame.Whole.gt(whole_cut[1])).mean()
    np.testing.assert_allclose(high_high, joint.loc["High", "High"])
    joint["Length marginal"] = row
    joint.loc["Weight marginal"] = [*col, 1.]
    fig, ax = plt.subplots(figsize=(5.1, 3.2), layout="constrained")
    cells = joint.loc[LEVELS, LEVELS].to_numpy()
    img = ax.imshow(cells, cmap="Blues", vmin=0, vmax=.35, aspect="auto")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=LEVELS, yticklabels=LEVELS,
           xlabel="Whole-weight category", ylabel="Length category")
    for i, j in np.ndindex(3, 3):
        ax.text(j, i, f"{cells[i, j]:.3f}", ha="center", va="center",
                color="white" if cells[i, j] > .18 else "#122745", fontsize=12)
    fig.colorbar(img, ax=ax, label="Joint probability")
    save_figure(fig, output, "joint.pdf")
    return {"length_cut": length_cut, "whole_cut": whole_cut, "counts": counts,
            "joint": joint, "product": product,
            "difference": joint.loc[LEVELS, LEVELS] - product, "conditional": conditional}


def weight_by_sex(frame, output):
    bins = np.linspace(frame.Whole.min(), frame.Whole.max(), 32)
    fig, ax = plt.subplots(figsize=(8.1, 2.65), layout="constrained")
    rows = []
    for code, label, color in [("F", "Female", BLUE), ("M", "Male", ORANGE),
                               ("I", "Infant", TEAL)]:
        x = frame.loc[frame.Sex.eq(code), "Whole"].to_numpy()
        ax.hist(x, bins=bins, density=True, histtype="step", linewidth=2,
                color=color, label=f"{label} (n={len(x):,})")
        rows.append([label, len(x), x.mean(), x.var(), np.median(x)])
    ax.set(xlabel="Whole weight (scaled)", ylabel="Conditional density")
    ax.legend(frameon=False)
    save_figure(fig, output, "weight_by_sex.pdf")
    return pd.DataFrame(rows, columns=["Group", "Count", "Mean", "Variance", "Median"])


def independent_sums(frame, rng, output):
    a, b = frame.Shucked.to_numpy(), frame.Viscera.to_numpy()
    paired = a + b
    independent = rng.choice(a, REPETITIONS) + rng.choice(b, REPETITIONS)
    covariance = float(np.mean((a-a.mean())*(b-b.mean())))
    assert np.isclose(paired.var(), a.var()+b.var()+2*covariance)
    result = pd.DataFrame([
        ["Original paired", paired.mean(), paired.var(), *np.quantile(paired, [.05, .95])],
        ["Independent simulation", independent.mean(), independent.var(),
         *np.quantile(independent, [.05, .95])],
        ["Exact independent model", a.mean()+b.mean(), a.var()+b.var(), np.nan, np.nan],
    ], columns=["Sum", "Mean", "Variance", "Q05", "Q95"])

    fig, ax = plt.subplots(figsize=(8.1, 2.65), layout="constrained")
    bins = np.linspace(0, max(paired.max(), independent.max()), 45)
    for values, label, color in [(paired, "Original paired", BLUE),
                                  (independent, "Independent simulation", ORANGE)]:
        ax.hist(values, bins=bins, density=True, histtype="step", lw=2, label=label, color=color)
    ax.set(xlabel="Shucked + viscera weight (scaled)", ylabel="Density")
    ax.legend(frameon=False)
    save_figure(fig, output, "sums.pdf")
    mgfs = [np.exp(a).mean()*np.exp(b).mean(), np.exp(independent).mean(),
            np.exp(paired).mean()]
    return result, covariance, mgfs


def limit_theorems(rings, rng, output):
    mu, variance = rings.mean(), rings.var()
    sigma = np.sqrt(variance)
    markov, cheb = rings >= 15, np.abs(rings - mu) >= 5
    bounds = {"mu": mu, "variance": variance, "sigma": sigma,
              "markov_count": int(markov.sum()), "markov_empirical": markov.mean(),
              "markov_bound": mu/15, "cheb_count": int(cheb.sum()),
              "cheb_empirical": cheb.mean(), "cheb_bound": variance/25}
    assert bounds["markov_empirical"] <= bounds["markov_bound"]
    assert bounds["cheb_empirical"] <= bounds["cheb_bound"]

    wlln_fig, wlln_axes = plt.subplots(2, 2, figsize=(8.65, 4.35),
                                        layout="constrained", sharex=True, sharey=True)
    clt_fig, clt_axes = plt.subplots(2, 2, figsize=(8.65, 4.35),
                                      layout="constrained", sharex=True, sharey=True)
    z_axis = np.linspace(-4.5, 5.5, 450)
    ring_pmf = np.bincount(rings) / len(rings)
    entries = []
    threshold = 10.5
    for n, ax_wlln, ax_clt in zip(SIZES, wlln_axes.flat, clt_axes.flat):
        sums = rng.choice(rings, size=(REPETITIONS, n), replace=True).sum(axis=1)
        means = sums / n
        se = sigma / np.sqrt(n)
        z = (means - mu) / se
        event = sums >= int(np.ceil(n * threshold))
        sim = event.mean()
        normal = stats.norm.sf((threshold-mu)/se)
        corrected = stats.norm.sf(((np.ceil(n*threshold)-.5)/n-mu)/se)
        # Exact probability under the empirical i.i.d. model via n-fold convolution.
        exact_pmf = np.array([1.])
        for _ in range(n):
            exact_pmf = np.convolve(exact_pmf, ring_pmf)
        assert np.isclose(exact_pmf.sum(), 1)
        exact = exact_pmf[int(np.ceil(n*threshold)):].sum()
        entries.append([n, means.mean(), means.std(), se, (np.abs(means-mu) >= .5).mean(),
                        min(1., variance/(n*.5**2)), sim, normal, corrected, exact,
                        np.sqrt(sim*(1-sim)/REPETITIONS)])
        ax_wlln.hist(means, bins=np.arange(.875, 29.126, .25), density=True, color=TEAL)
        ax_wlln.axvline(mu, lw=1.5, color=ORANGE, linestyle="--")
        ax_wlln.set(title=f"n = {n}", xlim=(6.375, 14.375), xlabel="Mean ring count")
        ax_clt.hist(z, bins=np.arange(-30.1, 60.151, .25), density=True, color=BLUE, alpha=.76)
        ax_clt.plot(z_axis, stats.norm.pdf(z_axis), color=ORANGE, lw=1.7)
        ax_clt.set(title=f"n = {n}", xlim=(-4.5, 5.5), xlabel="Standardized mean")
    for axes in [wlln_axes, clt_axes]:
        for ax in axes[:, 0]:
            ax.set_ylabel("Density")
    save_figure(wlln_fig, output, "wlln.pdf")
    save_figure(clt_fig, output, "clt.pdf")
    table = pd.DataFrame(entries, columns=["n", "MC mean", "MC SD", "Theory SE", "MC outside 0.5",
                                            "WLLN bound", "MC tail", "Normal tail",
                                            "Corrected normal", "Exact empirical model", "MC SE"])
    return bounds, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("sa2_results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    data_path = args.data
    if data_path is None:
        data_path = Path(__file__).with_name("abalone.csv")
        if not data_path.exists():
            data_path = data_path.with_suffix(".data")
    frame, audit = load_data(data_path)
    rng_sums, rng_rings = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    desc, sex_counts = explore(frame, args.out)
    moments, mgf, cdf_count = transformation(frame.Whole.to_numpy(), args.out)
    joint = joint_and_conditional(frame, args.out)
    by_sex = weight_by_sex(frame, args.out)
    sums, covariance, sum_mgfs = independent_sums(frame, rng_sums, args.out)
    bounds, limit = limit_theorems(frame.Rings.to_numpy(dtype=int), rng_rings, args.out)
    tables = {"descriptive": desc, "sex_counts": sex_counts, "moments": moments,
              "mgf": mgf, "joint_counts": joint["counts"], "joint_pmf": joint["joint"],
              "marginal_products": joint["product"], "joint_differences": joint["difference"],
              "conditional_pmf": joint["conditional"], "whole_by_sex": by_sex,
              "sums": sums, "limit_theorems": limit}
    diagnostics = {"audit": audit, "bounds": bounds, "sum_covariance": covariance,
                   "mgfs_at_one_independent_exact_simulated_paired": sum_mgfs,
                   "length_cut": joint["length_cut"].tolist(),
                   "whole_cut": joint["whole_cut"].tolist(), "cdf_count_at_0.75": cdf_count,
                   "seed": SEED, "repetitions": REPETITIONS}
    for name, table in tables.items():
        print(f"\n{name}\n{table.to_string(float_format=lambda value: f'{value:.6f}')}")
        table.to_csv(args.out / f"{name}.csv")
    print(json.dumps(diagnostics, indent=2))
    (args.out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
