"""Shared plotting style for CCLX notebooks."""

import cmasher as cmr
import matplotlib.pyplot as plt

PALETTE = "cmr.pride"
CMAP_RANGE = (0.2, 0.8)

__all__ = [
    "apply_style",
    "get_colors",
    "get_cmap",
    "add_k_axis",
]


def apply_style():
    """Applies the default CCLX plotting style."""
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.figsize": (6.4, 4.5),
        "font.size": 12,
        "font.family": "sans-serif",
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.5,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.top": False,
        "ytick.right": True,
        "legend.fontsize": 13,
        "legend.title_fontsize": 14,
        "legend.frameon": True,
    })


def get_colors(n, cmap=PALETTE, cmap_range=CMAP_RANGE):
    """Returns colors sampled from a CMasher colormap."""
    return cmr.take_cmap_colors(
        cmap, n, cmap_range=cmap_range
    )


def get_cmap(cmap=PALETTE, cmap_range=CMAP_RANGE):
    """Returns a continuous colormap restricted to the specified range.

    Args:
        cmap: CMasher colormap name.
        cmap_range: Lower and upper bounds of the colormap range.

    Returns:
        Restricted Matplotlib colormap.
    """
    return cmr.get_sub_cmap(cmap, *cmap_range)


def add_k_axis(ax, h):
    """Adds a secondary wavenumber axis in CCL units.

    Args:
        ax: Matplotlib axes with wavenumbers in h/Mpc.
        h: Dimensionless Hubble parameter.

    Returns:
        Secondary axes with wavenumbers in 1/Mpc.
    """
    ax_top = ax.secondary_xaxis(
        "top",
        functions=(lambda x: x * h, lambda x: x / h),
    )
    ax_top.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
    return ax_top
