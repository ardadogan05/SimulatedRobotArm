import matplotlib.pyplot as plt
import numpy as np

from visualization.style import THEMES, ArmArtist, add_target, serif, style_workspace


def plot_arm(xvalues, yvalues, reach, target=None, theme="light"):
    colors = THEMES[theme]
    points = np.column_stack([xvalues, yvalues])
    num_links = len(points) - 1

    fig, ax = plt.subplots(figsize=(6, 6), facecolor=colors["background"])
    style_workspace(ax, colors, reach)

    arm = ArmArtist(ax, colors, colors["solvers"][0], num_links, scale=1.4)
    arm.set_points(points)

    if target is not None:
        for artist in add_target(ax, colors, scale=1.2):
            artist.set_data([target[0]], [target[1]])

    ax.set_title(f"{num_links}-link planar arm", fontproperties=serif(20), color=colors["text"])
    plt.show()
