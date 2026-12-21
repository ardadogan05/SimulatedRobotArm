from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from arms.planar_2link import forward_kinematics
from arms.planar_3link import forward_kinematics_3link
from solvers.utils import wrap_to_pi
from visualization.style import (
    THEMES,
    ArmArtist,
    add_target,
    mono,
    serif,
    style_workspace,
)

# Layout of the solver comparison in pixels. 16:10 so it fits a normal image frame.
WIDTH, HEIGHT = 1200, 750
MARGIN = 28
GAP = 20
PANEL = (WIDTH - 2 * MARGIN - 2 * GAP) / 3
PANEL_BOTTOM = 252
REACH = 3.0
BLENDS = (0.15, 0.3, 0.45, 0.6, 0.75, 0.9)  # Antialiasing steps kept in the GIF palette.
PATH_DETAIL = 24  # Points per solver step in the end-effector path.


def animate_arm(angle_sequence, L1=1.0, L2=1.0, interval=50, theme="light"):
    colors = THEMES[theme]
    fig, ax = plt.subplots(figsize=(6, 6), facecolor=colors["background"])
    style_workspace(ax, colors, L1 + L2)
    ax.set_title(
        "2-link planar arm", fontproperties=serif(20), color=colors["text"]
    )
    arm = ArmArtist(ax, colors, colors["solvers"][0], num_links=2, scale=1.4)

    def update(frame):
        theta1, theta2 = angle_sequence[frame]
        arm.set_points(forward_kinematics(theta1, theta2, L1=L1, L2=L2))
        return arm.artists

    animation = FuncAnimation(
        fig,
        update,
        frames=len(angle_sequence),
        interval=interval,
        blit=True,
    )
    plt.show()

    return animation


def animate_3link_solver_comparison(results, target, output_path, **kwargs):
    """Animate one comparison (kept as a backwards-compatible convenience)."""
    return animate_3link_solver_examples(
        [{"target": target, "results": results}],
        output_path,
        **kwargs,
    )


def ease(fraction):
    return fraction * fraction * (3 - 2 * fraction)


def points_at(theta_history, progress):
    """Arm points at a fractional solver step.

    Whole numbers are actual solver steps. Between them the joints turn the
    short way around, which is only there to make the movement readable.
    """
    step = min(int(progress), len(theta_history) - 1)
    theta = np.asarray(theta_history[step], dtype=float)
    if step < len(theta_history) - 1:
        delta = wrap_to_pi(np.asarray(theta_history[step + 1]) - theta)
        theta = theta + (progress - step) * delta
    return np.array(forward_kinematics_3link(*theta))


def animate_3link_solver_examples(
    examples,
    output_path,
    theme="light",
    tween=6,
    frame_ms=50,
    start_hold_ms=900,
    end_hold_ms=2600,
):
    """Animate solver examples one after another in a single looping GIF.

    All solvers take one step at the same time, so the GIF compares the number
    of steps and not the calculation time.
    """
    if not examples:
        raise ValueError("At least one solver example is required")

    colors = THEMES[theme]
    method_names = list(examples[0]["results"].keys())
    if len(method_names) > len(colors["solvers"]):
        raise ValueError("The comparison has room for at most three solvers")

    fig = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=colors["background"])
    canvas = FigureCanvasAgg(fig)

    def add_axes(left, bottom, width, height):
        return fig.add_axes([left / WIDTH, bottom / HEIGHT, width / WIDTH, height / HEIGHT])

    def add_text(x, y, text="", font=None, color=colors["text"], **kwargs):
        return fig.text(
            x / WIDTH, y / HEIGHT, text, fontproperties=font, color=color, **kwargs
        )

    panels = []
    for i, (name, accent) in enumerate(zip(method_names, colors["solvers"])):
        left = MARGIN + i * (PANEL + GAP)
        ax = add_axes(left, PANEL_BOTTOM, PANEL, PANEL)
        style_workspace(ax, colors, REACH, limit=3.25)
        add_text(left, 685, name, serif(25))

        (trail,) = ax.plot([], [], color=accent, linewidth=2.2, alpha=0.75, zorder=1, animated=True)
        (steps,) = ax.plot(
            [], [], linestyle="none", marker="o", markersize=5.5, color=accent,
            markeredgewidth=0, zorder=2, animated=True,
        )
        panels.append({
            "arm": ArmArtist(ax, colors, accent, num_links=3, animated=True),
            "trail": trail,
            "steps": steps,
            "target": add_target(ax, colors, animated=True),
            "status": add_text(left, 650, font=mono(15), color=colors["muted"], animated=True),
        })

    # Distance to the target after every step, shared by all three solvers.
    max_steps = max(
        len(result["theta_history"]) - 1
        for example in examples
        for result in example["results"].values()
    )
    max_error = max(
        np.linalg.norm(forward_kinematics_3link(*theta)[3] - np.asarray(example["target"]))
        for example in examples
        for result in example["results"].values()
        for theta in result["theta_history"]
    )
    add_text(MARGIN, 208, "Distance to target after each step", serif(20))
    counter = add_text(
        WIDTH - MARGIN, 208, font=mono(14), color=colors["muted"], ha="right", animated=True
    )
    chart = add_axes(MARGIN + 34, 48, WIDTH - 2 * MARGIN - 34, 138)
    chart.set_xlim(0, max_steps + 0.15)
    chart.set_ylim(-0.12, max_error * 1.05)
    chart.set_facecolor("none")
    for side, spine in chart.spines.items():
        spine.set_visible(False)
    chart.tick_params(length=0, pad=8)
    chart.set_yticks(np.arange(0, np.floor(max_error) + 1, 2))
    chart.set_xticks(np.arange(0, max_steps + 1, 2 if max_steps > 8 else 1))
    chart.grid(True, axis="y", color=colors["line"], linewidth=1)
    for label in [*chart.get_xticklabels(), *chart.get_yticklabels()]:
        label.set_fontproperties(mono(13))
        label.set_color(colors["muted"])
    for panel, accent in zip(panels, colors["solvers"]):
        (panel["error"],) = chart.plot(
            [], [], color=accent, linewidth=2.4, animated=True, clip_on=False
        )
        (panel["error_head"],) = chart.plot(
            [], [], linestyle="none", marker="o", markersize=9, color=accent,
            markeredgecolor=colors["background"], markeredgewidth=1.5,
            animated=True, clip_on=False,
        )

    # Everything that does not move is drawn once.
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)

    def render():
        canvas.restore_region(background)
        for panel in panels:
            moving = [
                panel["trail"], panel["steps"], *panel["arm"].artists, *panel["target"],
                panel["error"], panel["error_head"],
            ]
            for artist in sorted(moving, key=lambda artist: artist.get_zorder()):
                artist.axes.draw_artist(artist)
            fig.draw_artist(panel["status"])
        fig.draw_artist(counter)
        return Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3].copy())

    frames = []
    durations = []
    for example_index, example in enumerate(examples):
        target = np.asarray(example["target"])
        counter.set_text(f"Target {example_index + 1} of {len(examples)}")

        tracks = []
        for name in method_names:
            result = example["results"][name]
            history = result["theta_history"]
            last = len(history) - 1
            path_progress = np.linspace(0, last, last * PATH_DETAIL + 1)
            step_tips = np.array([points_at(history, step)[3] for step in range(last + 1)])
            tracks.append({
                "result": result,
                "last": last,
                "path_progress": path_progress,
                "path": np.array([points_at(history, value)[3] for value in path_progress]),
                "step_tips": step_tips,
                "errors": np.linalg.norm(step_tips - target, axis=1),
            })

        num_frames = max(track["last"] for track in tracks) * tween + 1
        for frame in range(num_frames):
            for panel, track in zip(panels, tracks):
                last = track["last"]
                step, remainder = divmod(min(frame, last * tween), tween)
                progress = step + ease(remainder / tween)
                points = points_at(track["result"]["theta_history"], progress)
                travelled = track["path"][track["path_progress"] < progress]

                panel["arm"].set_points(points)
                panel["trail"].set_data(*np.vstack([travelled, points[3]]).T)
                panel["steps"].set_data(*track["step_tips"][: step + 1].T)
                for artist in panel["target"]:
                    artist.set_data([target[0]], [target[1]])

                # Errors are only measured at the steps, with straight lines between.
                steps = np.arange(last + 1)
                error = np.interp(progress, steps, track["errors"])
                panel["error"].set_data(
                    [*steps[: step + 1], progress], [*track["errors"][: step + 1], error]
                )
                panel["error_head"].set_data([progress], [error])

                if step < last:
                    panel["status"].set_text(f"step {step}")
                    panel["status"].set_color(colors["muted"])
                else:
                    count = track["result"]["iterations"]
                    reached = track["result"]["success"]
                    panel["status"].set_text(
                        f"reached in {count} steps" if reached else f"not reached, {count} steps"
                    )
                    panel["status"].set_color(colors["text"])

            frames.append(render())
            if frame == 0:
                durations.append(start_hold_ms)
            elif frame == num_frames - 1:
                durations.append(end_hold_ms)
            else:
                durations.append(frame_ms)

    save_gif(frames, durations, output_path, theme_palette(colors))


def theme_palette(colors):
    """GIF palette with the exact theme colours and their antialiasing blends."""
    def rgb(value):
        return np.array([int(value[i : i + 2], 16) for i in (1, 3, 5)])

    surfaces = [rgb(colors["background"]), rgb(colors["panel"])]
    inks = [rgb(colors[name]) for name in ("text", "muted", "line", "dots", "mount_edge")]
    inks += [rgb(value) for value in colors["solvers"]]
    entries = [*surfaces, rgb(colors["mount"])]
    for ink in inks:
        entries.append(ink)
        for surface in surfaces:
            entries.extend(surface + amount * (ink - surface) for amount in BLENDS)
    for accent in inks[-3:]:
        entries.extend(accent + amount * (inks[0] - accent) for amount in BLENDS)

    entries = np.unique(np.round(entries).astype(int), axis=0)
    entries = np.vstack([entries, np.repeat(entries[:1], 256 - len(entries), axis=0)])
    palette = Image.new("P", (1, 1))
    palette.putpalette(entries.flatten().tolist())
    return palette


def save_gif(frames, durations, output_path, palette):
    """Save with one shared palette, so the colours stay exact in every frame."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(
        output_path,
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
    )
