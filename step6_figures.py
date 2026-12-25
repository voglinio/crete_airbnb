"""Step 6. Draw the three figures of the paper from the results of step 4."""

import os

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")  # draw to files, without a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

import config

BLUE = "#1F6F8B"
RED = "#B5482A"
GREY = "#6B6B6B"

STYLE = {
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
}


def result_file(name):
    return os.path.join(config.RESULTS, name)


def save(figure, name):
    figure.savefig(result_file(name))
    plt.close(figure)


def add_letter(axes, letter):
    axes.text(-0.12, 1.03, letter, transform=axes.transAxes, fontsize=10, fontweight="bold")


class Map:
    """The map of the island, in kilometres from its south-west corner."""

    def __init__(self, listings):
        self.origin = np.array([listings["x"].min(), listings["y"].min()])
        self.points = self.to_km(listings[["x", "y"]].values)
        land = gpd.read_file(config.SHORELINE).to_crs(config.MAP_PROJECTION)
        pieces = land.geometry.explode()
        self.land = pieces[pieces.area > 500_000]  # very small islets are left out

    def to_km(self, metres):
        return (metres - self.origin) / 1000

    def draw(self, axes, values, **style):
        """Draw the land and one coloured dot per listing."""
        for piece in self.land:
            outline = self.to_km(np.array(piece.exterior.coords))
            axes.fill(outline[:, 0], outline[:, 1], fc="#EFEDE8", ec="#8A8A8A", lw=0.5)

        # Random order, so that no group of listings hides the others.
        order = np.random.default_rng(1).permutation(len(self.points))
        x, y = self.points[order].T
        dots = axes.scatter(x, y, c=values.values[order], s=2, lw=0, **style)

        axes.set_aspect("equal")
        axes.set_xlim(x.min() - 8, x.max() + 8)
        axes.set_ylim(y.min() - 12, y.max() + 12)
        axes.set_xlabel("East (km)")
        axes.set_ylabel("North (km)")
        return dots

    def add_towns(self, axes):
        for name, (longitude, latitude) in config.MAP_LABELS.items():
            town = gpd.GeoSeries(gpd.points_from_xy([longitude], [latitude]), crs=4326)
            town = town.to_crs(config.MAP_PROJECTION).iloc[0]
            axes.annotate(
                name,
                self.to_km(np.array([town.x, town.y])),
                xytext=(6, 26),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#444"),
            )


def draw_figure_1(listings, crete):
    """Figure 1: the listings and their prices."""
    figure, axes = plt.subplots(figsize=(7, 3), layout="constrained")
    dots = crete.draw(axes, listings["price"], cmap="viridis_r", norm=LogNorm(50, 800))
    crete.add_towns(axes)

    bar = figure.colorbar(dots, ax=axes, shrink=0.85, extend="both")
    ticks = [50, 100, 200, 400, 800]
    bar.set_ticks(ticks, labels=[str(tick) for tick in ticks])
    bar.minorticks_off()
    bar.set_label("Nightly price (€)")
    save(figure, "figure1_map.png")


def draw_figure_2(listings, crete, calibration):
    """Figure 2: where prices are hard to predict, and whether the model knows it."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(6.9, 2.9), layout="constrained", width_ratios=[1.95, 1]
    )

    # (a) Map of the expected error
    dots = crete.draw(left, listings["expected_sd"], cmap="cividis_r", vmin=0.27, vmax=0.43)
    bar = figure.colorbar(dots, ax=left, shrink=0.8, extend="both", location="top", aspect=30)
    bar.set_label("Expected error spread (SD of ln price)")

    # (b) Expected against actual error, new listings in five groups
    constant = calibration["constant"].mean()
    right.plot([0.22, 0.48], [0.22, 0.48], color=GREY, lw=0.8)
    right.axhline(constant, color=RED, lw=1, ls="--")
    right.text(
        0.224, constant + 0.005, "constant\nvariance", color="#A03F24", fontsize=7, va="bottom"
    )
    right.text(0.452, 0.442, "expected =\nactual", color=GREY, fontsize=7, va="top")

    below = calibration["actual"] - calibration["lo"]
    above = calibration["hi"] - calibration["actual"]
    right.errorbar(
        calibration["expected"],
        calibration["actual"],
        yerr=[below, above],
        fmt="o",
        color=BLUE,
        ms=5,
        lw=1.1,
        capsize=2,
    )
    right.set_xlim(0.22, 0.52)
    right.set_ylim(0.22, 0.48)
    right.set_xlabel("Expected spread")
    right.set_ylabel("Actual spread, new listings")

    add_letter(left, "a")
    add_letter(right, "b")
    save(figure, "figure2_error_spread.png")


def draw_effect(axes, x, change, estimate, observed, label):
    """Draw the price difference in % with its 95% band.

    x:        the values on the axis
    change:   the same values as they enter the price equation
    observed: the values of the listings, shown as small grey bars
    """

    def percent(b):
        return 100 * (np.exp(b * change) - 1)

    b, se = estimate["b"], estimate["se"]
    axes.fill_between(
        x, percent(b - 1.96 * se), percent(b + 1.96 * se), color=BLUE, alpha=0.2, lw=0
    )
    axes.plot(x, percent(b), color=BLUE, lw=1.6)
    axes.axhline(0, color=GREY, lw=0.7, ls="--")
    axes.set_xlim(x[0], x[-1])
    axes.set_xlabel(label)

    counts, edges = np.histogram(observed, bins=40, range=(x[0], x[-1]))
    bottom = axes.get_ylim()[0] - 4
    axes.bar(
        edges[:-1],
        counts / counts.max() * 3.5,
        width=np.diff(edges),
        bottom=bottom,
        align="edge",
        color="#B5B5B5",
        lw=0,
    )
    axes.set_ylim(bottom, None)


def draw_figure_3(listings, coefficients):
    """Figure 3: price by distance to the coast and by review sentiment."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.6), layout="constrained")

    km = np.linspace(0, 10, 200)
    draw_effect(
        left,
        km,
        np.log1p(km),
        coefficients.loc["ln_coast"],
        listings["km"],
        "Distance to the coast (km)",
    )
    sentiment = np.linspace(-2.5, 1.5, 200)
    draw_effect(
        right,
        sentiment,
        sentiment,
        coefficients.loc["sentiment"],
        listings["sentiment"],
        "Review sentiment (SD from the mean)",
    )

    left.set_ylabel("Price difference (%)")
    add_letter(left, "a")
    add_letter(right, "b")
    save(figure, "figure3_effects.png")


def main():
    plt.rcParams.update(STYLE)
    listings = pd.read_csv(result_file("figure_data.csv"))
    coefficients = pd.read_csv(result_file("coefficients.csv"), index_col=0)
    calibration = pd.read_csv(result_file("calibration.csv"))
    crete = Map(listings)

    draw_figure_1(listings, crete)
    draw_figure_2(listings, crete, calibration)
    draw_figure_3(listings, coefficients)
    print("The figures are in", config.RESULTS)


if __name__ == "__main__":
    main()
