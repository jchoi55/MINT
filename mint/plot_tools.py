"""Figure style and plotting helpers.

The MINT figure style lives in one style sheet, ``mint/styles/mint.mplstyle``,
and is applied when ``mint`` is imported (:func:`use_style`). It sets what the
paper figures share: Computer Modern text (through LaTeX when it is installed),
inward ticks on all four sides, frameless legends, thin gray grids, and 14 pt
labels on a 5 in x 4 in canvas. Individual figures then only state what is
specific to them::

    from mint import plot_tools as pt

    fig, ax = pt.std_fig(figsize=(5, 5))
    y, yerr = pt.weighted_hist(E, bins, weights=w)
    pt.stairs_band(ax, bins, y, yerr, color="crimson", label="signal")
    ax.grid(True)
    pt.legend_above(ax, ncol=2)
    fig.savefig("plots/spectrum.pdf")       # cropped, 400 dpi for rasterized artists
"""

import shutil
from importlib.resources import files

import numpy as np

from math import log10, floor

import colorsys
import matplotlib.colors as mc
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import StepPatch
from scipy.spatial.distance import pdist, squareform


###########################
#: The style sheet, also usable as ``plt.style.use("mint.styles.mint")``.
STYLE_SHEET = str(files("mint.styles") / "mint.mplstyle")


def use_style(usetex=None):
    """Apply the MINT figure style to matplotlib's rcParams.

    Called on ``import mint``; call it again after ``plt.style.use`` or
    ``plt.rcdefaults`` to restore it.

    Parameters
    ----------
    usetex : bool, optional
        Render text with LaTeX. The default is to do so when a ``latex``
        executable is found, and to fall back on matplotlib's mathtext with
        Computer Modern math otherwise, so figures render everywhere.
    """
    plt.style.use(STYLE_SHEET)
    if usetex is None:
        usetex = shutil.which("latex") is not None
    rcParams["text.usetex"] = bool(usetex)
    if usetex:
        rcParams["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{amssymb}"
    else:
        # Computer Modern text is only available through LaTeX; listing it
        # here would make matplotlib warn about a missing font on every draw.
        rcParams["font.serif"] = ["DejaVu Serif", "Times New Roman", "serif"]


use_style()

# Sizes of the style, for code that needs them explicitly.
fsize = rcParams["axes.labelsize"]
fsize_annotate = rcParams["legend.fontsize"]
std_figsize = tuple(rcParams["figure.figsize"])
std_axes_form = [0.18, 0.16, 0.79, 0.76]

#: Color cycle of the style (color-blind safe).
cblind_safe_wheel = rcParams["axes.prop_cycle"].by_key()["color"]


##########################
#
def std_fig(ax_form=std_axes_form, figsize=std_figsize, rasterized=False):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes(ax_form, rasterized=rasterized)
    ax.patch.set_alpha(0.0)
    return fig, ax


def legend_above(ax, ncol=2, **kwargs):
    """Frameless legend in rows above the axes, aligned with its left edge.

    Keeps the legend out of the data region, as in the paper figures. Extra
    keyword arguments go to :meth:`matplotlib.axes.Axes.legend`.
    """
    kwargs.setdefault("loc", (-0.02, 1.0))
    return ax.legend(ncol=ncol, **kwargs)


def weighted_hist(x, bins, weights=None):
    """Histogram of weighted Monte Carlo and its statistical error.

    Returns ``(sum of weights, sqrt(sum of weights^2))`` per bin, the inputs of
    :func:`stairs_band`.
    """
    x = np.asarray(x)
    w = np.ones(x.shape) if weights is None else np.asarray(weights)
    y, _ = np.histogram(x, bins=bins, weights=w)
    y2, _ = np.histogram(x, bins=bins, weights=w**2)
    return y, np.sqrt(y2)


def stairs_band(ax, edges, y, yerr=None, color=None, band_alpha=0.2, **kwargs):
    """Step histogram with a shaded ``y +- yerr`` band.

    The band is the Monte Carlo statistical error when ``yerr`` comes from
    :func:`weighted_hist`. Extra keyword arguments go to
    :meth:`matplotlib.axes.Axes.stairs`. Returns the step artist.
    """
    y = np.asarray(y, dtype=float)
    if "lw" not in kwargs:      # stairs is a patch: give it the line width of the style
        kwargs.setdefault("linewidth", rcParams["lines.linewidth"])
    line = ax.stairs(y, edges, color=color, **kwargs)
    if yerr is not None:
        yerr = np.asarray(yerr, dtype=float)
        # Keep the lower edge positive so the band survives a log axis, and add
        # it as a bare artist so it never enters the autoscaled data limits:
        # the axis range follows the histogram, not the bottom of its errors.
        lo = np.clip(y - yerr, 1e-300, None)
        band = StepPatch(y + yerr, edges, baseline=lo, fill=True, lw=0, alpha=band_alpha,
                         color=line.get_edgecolor(), zorder=line.get_zorder() - 0.1,
                         orientation=kwargs.get("orientation", "vertical"))
        ax.add_artist(band)
    return line


# Function to find the path that connects points in order of closest proximity


def get_ordered_closed_region(points, logx=False, logy=False):
    xraw, yraw = points

    # check for nans
    if np.isnan(points).sum() > 0:
        raise ValueError("NaN's were found in input data. Cannot order the contour.")

    # check for repeated x-entries -- remove them
    # x, mask_diff = np.unique(x, return_index=True)
    # y = y[mask_diff]

    if logy:
        if (yraw == 0).any():
            raise ValueError("y values cannot contain any zeros in log mode.")
        yraw = np.log10(yraw)
    if logx:
        if (xraw == 0).any():
            raise ValueError("x values cannot contain any zeros in log mode.")
        xraw = np.log10(xraw)

    # Transform to unit square space:
    xmin, xmax = np.min(xraw), np.max(xraw)
    ymin, ymax = np.min(yraw), np.max(yraw)

    x = (xraw - xmin) / (xmax - xmin)
    y = (yraw - ymin) / (ymax - ymin)

    points = np.array([x, y]).T
    # points_s     = (points - points.mean(0))
    # angles       = np.angle((points_s[:,0] + 1j*points_s[:,1]))
    # points_sort  = points_s[angles.argsort()]
    # points_sort += points.mean(0)

    # if np.isnan(points_sort).sum()>0:
    #     raise ValueError("NaN's were found in sorted points. Cannot order the contour.")
    # # print(points.mean(0))
    # # return points_sort
    # tck, u = splprep(points_sort.T, u=None, s=0.0, per=0, k=1)
    # # u_new = np.linspace(u.min(), u.max(), len(points[:,0]))
    # x_new, y_new = splev(u, tck, der=0)
    # # x_new, y_new = splev(u_new, tck, der=0)
    dist_matrix = squareform(pdist(points))

    # Set diagonal to a large number to avoid self-loop
    np.fill_diagonal(dist_matrix, np.inf)

    # Start from the first point
    current_point = 0
    path = [current_point]

    # Find the nearest neighbor of each point
    while len(path) < len(points):
        # Find the nearest point that is not already in the path
        nearest = np.argmin(dist_matrix[current_point])
        # Add the nearest point to the path
        path.append(nearest)
        # Update the current point
        current_point = nearest
        # Mark the visited point so it's not revisited
        dist_matrix[:, current_point] = np.inf

    # Return the ordered path indices and the corresponding points
    x_new, y_new = points[path].T

    x_new = x_new * (xmax - xmin) + xmin
    y_new = y_new * (ymax - ymin) + ymin

    if logx:
        x_new = 10 ** (x_new)
    if logy:
        y_new = 10 ** (y_new)
    return x_new, y_new




def round_sig(x, sig):
    return round(x, sig - int(floor(log10(abs(x)))) - 1)


def sci_notation(
    num,
    sig_digits=1,
    precision=None,
    exponent=None,
    notex=False,
    optional_sci=False,
):
    """
    Returns a string representation of the scientific
    notation of the given number formatted for use with
    LaTeX or Mathtext, with specified number of significant
    decimal digits and precision (number of decimal digits
    to show). The exponent to be used can also be specified
    explicitly.
    """
    if num != 0:
        if exponent is None:
            exponent = int(np.floor(np.log10(abs(num))))
        coeff = round(num / float(10**exponent), sig_digits)
        if coeff == 10:
            coeff = 1
            exponent += 1
        if precision is None:
            precision = sig_digits

        if optional_sci and np.abs(exponent) < optional_sci:
            string = rf"{round_sig(num, precision)}"
        else:
            string = r"{0:.{2}f}\times 10^{{{1:d}}}".format(coeff, exponent, precision)

        if notex:
            return string
        else:
            return f"${string}$"

    else:
        return r"0"


# https://stackoverflow.com/questions/37765197/darken-or-lighten-a-color-in-matplotlib
def lighten_color(color, amount=0.5):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """
    try:
        c = mc.cnames[color]
    except KeyError:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])


###########################


# define an object that will be used by the legend
class MulticolorPatch(object):
    def __init__(self, colors):
        self.colors = colors


# define a handler for the MulticolorPatch object
