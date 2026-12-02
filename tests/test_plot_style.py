"""The MINT figure style (mint.plot_tools, mint/styles/mint.mplstyle)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from mint import plot_tools as pt


@pytest.fixture(autouse=True)
def _restore_style():
    yield
    pt.use_style()
    plt.close("all")


def test_style_sheet_ships_with_the_package_and_loads_by_name():
    with plt.style.context("mint.styles.mint"):
        assert plt.rcParams["xtick.direction"] == "in"
    with plt.style.context(pt.STYLE_SHEET):
        assert plt.rcParams["legend.frameon"] is False


def test_use_style_sets_the_look_of_the_paper_figures():
    plt.rcdefaults()
    pt.use_style(usetex=False)
    rc = plt.rcParams
    assert rc["xtick.direction"] == rc["ytick.direction"] == "in"
    assert rc["xtick.top"] and rc["ytick.right"]
    assert rc["legend.frameon"] is False
    assert rc["axes.labelsize"] == 14 and rc["savefig.bbox"] == "tight"
    assert rc["text.usetex"] is False
    # without LaTeX, no font that only LaTeX provides is requested
    assert "Computer Modern Roman" not in rc["font.serif"]
    assert tuple(rc["figure.figsize"]) == pt.std_figsize


def test_weighted_hist_returns_sum_and_mc_error():
    x = np.array([0.5, 0.5, 1.5])
    w = np.array([3.0, 4.0, 2.0])
    y, yerr = pt.weighted_hist(x, [0, 1, 2], weights=w)
    assert np.allclose(y, [7.0, 2.0])
    assert np.allclose(yerr, [5.0, 2.0])          # sqrt(3^2 + 4^2), sqrt(2^2)
    y, yerr = pt.weighted_hist(x, [0, 1, 2])
    assert np.allclose(y, [2, 1]) and np.allclose(yerr, np.sqrt([2, 1]))


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_stairs_band_draws_a_step_and_a_positive_band(orientation):
    pt.use_style(usetex=False)
    fig, ax = plt.subplots()
    edges = np.array([1.0, 2.0, 3.0])
    line = pt.stairs_band(ax, edges, [5.0, 1.0], [1.0, 2.0], color="crimson", label="mc",
                          orientation=orientation)
    assert line.get_linewidth() == plt.rcParams["lines.linewidth"]
    band = [p for p in ax.patches if p is not line]
    assert len(band) == 1 and band[0].get_fill()
    # The band of the second bin would reach -1. It is clipped to stay positive
    # on a log axis, and it must not drag the autoscaled range down with it.
    ax.set_yscale("log") if orientation == "vertical" else ax.set_xscale("log")
    fig.canvas.draw()
    lo, hi = ax.get_ylim() if orientation == "vertical" else ax.get_xlim()
    assert 0.1 < lo < 1.0 and 5.0 < hi < 50.0
    pt.legend_above(ax, ncol=1)
    assert ax.get_legend().get_frame_on() is False
