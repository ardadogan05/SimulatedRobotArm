"""Shared look for every arm plot and animation.

The palette follows the cart-pole project: warm paper background, dark links
and one accent colour per solver. Each theme has a light and a dark version.
"""

from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

FONT_DIR = Path(__file__).parent / "fonts"

THEMES = {
    "light": {
        "background": "#FAF8F4",
        "panel": "#FFFFFF",
        "line": "#E2DCD1",
        "dots": "#DDD6CA",
        "text": "#191816",
        "muted": "#6B655D",
        "arm": "#191816",
        "mount": "#EFEAE1",
        "mount_edge": "#4A453E",
        "solvers": ["#C4552D", "#1F9070", "#4560B8"],
    },
    "dark": {
        "background": "#22201D",
        "panel": "#1A1916",
        "line": "#38342E",
        "dots": "#3A362F",
        "text": "#F2EFE9",
        "muted": "#9E978D",
        "arm": "#F2EFE9",
        "mount": "#2B2824",
        "mount_edge": "#9E978D",
        "solvers": ["#D9693C", "#2F9E78", "#5B86D6"],
    },
}


def serif(size):
    return FontProperties(fname=FONT_DIR / "CrimsonText-Regular.ttf", size=size)


def mono(size):
    return FontProperties(fname=FONT_DIR / "DMMono-Regular.ttf", size=size)


def style_workspace(ax, theme, reach, limit=None):
    """Turn an axes into a quiet workspace: dot grid and reach circle."""
    limit = limit or reach * 1.08
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(theme["panel"])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(theme["line"])

    ticks = np.arange(-np.floor(limit), np.floor(limit) + 0.5, 0.5)
    grid_x, grid_y = np.meshgrid(ticks, ticks)
    ax.scatter(grid_x, grid_y, s=2.5, color=theme["dots"], linewidths=0, zorder=0)
    ax.add_patch(
        Circle((0, 0), reach, fill=False, edgecolor=theme["line"], linewidth=1.2, zorder=0)
    )


def style_chart(ax, theme):
    """Recessive axes for a normal line chart."""
    ax.set_facecolor(theme["panel"])
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(theme["line"])
    ax.grid(True, axis="y", color=theme["line"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=theme["muted"])
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontproperties(mono(10))
        label.set_color(theme["muted"])


class ArmArtist:
    """Draws an arm with any number of links, a base mount and a gripper.

    The last point is the end effector, which sits between the gripper fingers.
    """

    def __init__(self, ax, theme, accent, num_links, scale=1.0, animated=False):
        common = {"animated": animated, "solid_capstyle": "round", "solid_joinstyle": "round"}
        self.mount = Circle(
            (0, 0), 0.24, facecolor=theme["mount"], edgecolor=theme["mount_edge"],
            linewidth=1.8 * scale, zorder=3, animated=animated,
        )
        ax.add_patch(self.mount)

        widths = np.linspace(11, 7, num_links) * scale
        self.links = [
            ax.add_line(Line2D([], [], color=theme["arm"], linewidth=width, zorder=4, **common))
            for width in widths
        ]
        self.gripper = ax.add_line(
            Line2D([], [], color=theme["arm"], linewidth=3.2 * scale, zorder=4, **common)
        )
        self.joints = ax.add_line(
            Line2D(
                [], [], linestyle="none", marker="o", markersize=10 * scale,
                markerfacecolor=accent, markeredgecolor=theme["panel"],
                markeredgewidth=1.6 * scale, zorder=5, animated=animated,
            )
        )
        self.artists = [self.mount, *self.links, self.gripper, self.joints]

    def set_points(self, points):
        points = np.asarray(points, dtype=float)
        direction = points[-1] - points[-2]
        direction = direction / np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        palm = points[-1] - 0.2 * direction

        ends = [*points[1:-1], palm]
        for link, start, end in zip(self.links, points[:-1], ends):
            link.set_data([start[0], end[0]], [start[1], end[1]])

        fingers = np.array([
            points[-1] + 0.1 * direction + 0.13 * normal,
            palm + 0.15 * normal,
            palm - 0.15 * normal,
            points[-1] + 0.1 * direction - 0.13 * normal,
        ])
        self.gripper.set_data(fingers[:, 0], fingers[:, 1])
        self.joints.set_data(points[:-1, 0], points[:-1, 1])


def add_target(ax, theme, animated=False, scale=1.0):
    """Target marker: a ring with a small centre dot."""
    (ring,) = ax.plot(
        [], [], linestyle="none", marker="o", markersize=17 * scale,
        markerfacecolor="none", markeredgecolor=theme["text"],
        markeredgewidth=1.6 * scale, zorder=6, animated=animated,
    )
    (dot,) = ax.plot(
        [], [], linestyle="none", marker="o", markersize=4 * scale,
        markerfacecolor=theme["text"], markeredgecolor=theme["panel"],
        markeredgewidth=0.8 * scale, zorder=6, animated=animated,
    )
    return [ring, dot]
