"""Reproduce the Ethereum Shapiro-Wilk analysis for APM1110 SA2.

Install: python -m pip install numpy pandas scipy matplotlib
Run: python APM1110_SA2_Ethereum.py
Input: ETH_USD_2024_2025.csv beside this script, or --data PATH.
Source: Coin Metrics community data, ETH PriceUSD, CC BY-NC 4.0.
Archive: https://github.com/coinmetrics/data/blob/master/csv/eth.csv
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


START = "2023-12-31"
END = "2025-12-31"
ALPHA = 0.05
TAIL_THRESHOLD = 10.0
BLUE, TEAL, ORANGE = "#225488", "#137F81", "#B05029"


def prepare_returns(path):
    prices = pd.read_csv(path, usecols=["date", "PriceUSD"], parse_dates=["date"])
    prices = prices.sort_values("date", ignore_index=True)
    expected_dates = pd.date_range(START, END, freq="D")
    if prices.date.duplicated().any() or not pd.DatetimeIndex(prices.date).equals(expected_dates):
        raise ValueError("Expected one price for each calendar date in the analysis window.")
    price = pd.to_numeric(prices.PriceUSD, errors="raise").to_numpy()
    if not np.isfinite(price).all() or np.any(price <= 0):
        raise ValueError("All prices must be finite and positive.")
    returns = prices.iloc[1:].copy()
    returns["LogReturnPct"] = 100 * np.diff(np.log(price))
    np.testing.assert_allclose(returns.LogReturnPct.sum(), 100 * np.log(price[-1] / price[0]))
    return prices, returns


def compare_models(returns):
    x = returns.LogReturnPct.to_numpy()
    q1, median, q3 = np.quantile(x, [.25, .5, .75])
    iqr = q3 - q1
    extreme = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    w, p = stats.shapiro(x)
    models = [
        ("Normal", stats.norm, stats.norm.fit(x)),
        ("Student t", stats.t, stats.t.fit(x)),
    ]
    fitted = []
    for label, distribution, parameters in models:
        loglik = distribution.logpdf(x, *parameters).sum()
        tail = distribution.cdf(-TAIL_THRESHOLD, *parameters)
        tail += distribution.sf(TAIL_THRESHOLD, *parameters)
        fitted.append({"model": label, "parameters": list(parameters), "loglik": loglik,
                       "aic": 2 * len(parameters) - 2 * loglik, "tail_pct": 100 * tail})
    tail_count = int((np.abs(x) >= TAIL_THRESHOLD).sum())
    minimum = returns.loc[returns.LogReturnPct.idxmin()]
    maximum = returns.loc[returns.LogReturnPct.idxmax()]
    summary = {
        "n_returns": len(x), "mean_pct": x.mean(), "median_pct": median,
        "sample_sd_pct": x.std(ddof=1), "skewness": stats.skew(x, bias=False),
        "excess_kurtosis": stats.kurtosis(x, bias=False), "q1": q1, "q3": q3,
        "iqr_fences": [q1 - 1.5 * iqr, q3 + 1.5 * iqr], "flagged": int(extreme.sum()),
        "minimum_pct": minimum.LogReturnPct, "minimum_date": minimum.date.date().isoformat(),
        "maximum_pct": maximum.LogReturnPct, "maximum_date": maximum.date.date().isoformat(),
        "shapiro_W": w, "shapiro_p": p, "alpha": ALPHA, "reject_normality": bool(p < ALPHA),
        "empirical_tail_count": tail_count, "empirical_tail_pct": 100 * tail_count / len(x),
        "lag1_return_correlation": returns.LogReturnPct.autocorr(),
        "lag1_absolute_return_correlation": returns.LogReturnPct.abs().autocorr(),
        "fits": fitted,
    }
    return summary, models


def plot_diagnostics(returns, models, path):
    x = returns.LogReturnPct.to_numpy()
    fig = plt.figure(figsize=(9.1, 5.2), layout="constrained")
    layout = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    timeline = fig.add_subplot(layout[0, :])
    density = fig.add_subplot(layout[1, 0])
    qq = fig.add_subplot(layout[1, 1])
    timeline.plot(returns.date, x, color=BLUE, linewidth=.65)
    timeline.axhline(0, color="#7C8997", linewidth=.65)
    timeline.set(title="Daily ETH/USD log returns", ylabel="Log return (%)")
    bins = np.arange(2 * np.floor(x.min() / 2), 2 * np.ceil(x.max() / 2) + 2, 2)
    density.hist(x, bins=bins, density=True, color="#a6c8db", edgecolor="white",
                 label="Empirical")
    grid = np.linspace(bins[0], bins[-1], 500)
    for (label, distribution, parameters), color in zip(models, (ORANGE, TEAL)):
        density.plot(grid, distribution.pdf(grid, *parameters), color=color, lw=1.75, label=label)
    density.set(title="Fitted densities", xlabel="Log return (%)", ylabel="Density")
    density.legend(frameon=False, fontsize=8)
    (theoretical, ordered), (slope, intercept, _) = stats.probplot(x, dist="norm")
    qq.scatter(theoretical, ordered, s=8, color=BLUE, alpha=.65, linewidths=0)
    qq.plot(theoretical, intercept + slope * theoretical, color=ORANGE, linewidth=1.3)
    qq.set(title="Normal Q–Q plot", xlabel="Theoretical normal quantile",
           ylabel="Observed log return (%)")
    fig.savefig(path, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).with_name("ETH_USD_2024_2025.csv"))
    parser.add_argument("--out", type=Path, default=Path("sa2_ethereum_results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    prices, returns = prepare_returns(args.data)
    summary, models = compare_models(returns)
    summary["n_prices"] = len(prices)
    summary["first_price"] = prices.PriceUSD.iloc[0]
    summary["first_return_pct"] = returns.LogReturnPct.iloc[0]
    returns.to_csv(args.out / "ethereum_log_returns.csv", index=False)
    plot_diagnostics(returns, models, args.out / "ethereum_diagnostics.pdf")
    text = json.dumps(summary, indent=2)
    (args.out / "ethereum_results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
