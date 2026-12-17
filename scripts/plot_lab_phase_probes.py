"""Make contact sheets of the archived lab commands and compare the input bases."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_lab_benchmark import DEFAULT_CAPTURE, capture_directory
from run_slm_geometry import protocol_definitions
from tmbench.acquisition.capture import layout_for, read_json
from tmbench.acquisition.patterns import LEVELS_PER_2PI
from tmbench.acquisition.readout import polarization_channel


PROBES_PER_SHEET = 100
PHASE = plt.get_cmap("twilight_shifted").with_extremes(bad="#e7eaf0")


def phase_legend(fig, sample, position):
    bar = fig.colorbar(sample, cax=fig.add_axes(position), orientation="horizontal")
    bar.set_ticks(np.linspace(0, LEVELS_PER_2PI, 5), labels=["0", "π/2", "π", "3π/2", "2π"])
    bar.set_label("Commanded phase in radians · 0 and 2π are equivalent")


def turn_off_ticks(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def phase_panel(layout, commands):
    phase = np.full((layout.slm_height, layout.slm_width), np.nan, np.float32)
    for command, region in zip(commands, layout.active_regions):
        if layout.footprint_mask is None:
            phase[region] = command
        else:
            phase[region][layout.footprint_mask] = command
    return phase


def show_phase(ax, phase):
    picture = ax.imshow(phase, cmap=PHASE, vmin=0, vmax=LEVELS_PER_2PI, interpolation="nearest")
    turn_off_ticks(ax)
    return picture


def history_figure(layout, commands, camera, sample_ids):
    fig, axes = plt.subplots(2, len(sample_ids), figsize=(10.5, 6.5), squeeze=False)
    fig.subplots_adjust(left=.11, right=.98, top=.82, bottom=.19, wspace=.12, hspace=.22)
    fig.suptitle("In the lab, each pattern assigned new phases to the same 64 blocks", y=.975, fontsize=16)
    changed = int(np.count_nonzero(commands[0] != commands[1]))
    fig.text(.5, .9, f"Probe 2 changed {changed} of {layout.n_modes} phase commands from probe 1. "
             "The block boundaries stayed fixed.", ha="center", fontsize=10)
    vmax = max(1, float(np.percentile(camera, 99.5)))
    for column, index in enumerate(sample_ids):
        panel = show_phase(axes[0, column], phase_panel(layout, commands[index]))
        axes[0, column].set_title(f"Training probe {index + 1:,}", fontsize=11)
        response = axes[1, column].imshow(camera[column], cmap="gray", vmin=0, vmax=vmax,
                                          interpolation="nearest")
        turn_off_ticks(axes[1, column])
    axes[0, 0].set_ylabel("SLM phase", fontsize=11)
    axes[1, 0].set_ylabel("Measured camera", fontsize=11)
    phase_legend(fig, panel, [.13, .105, .36, .025])
    counts = fig.colorbar(response, cax=fig.add_axes([.56, .105, .36, .025]), orientation="horizontal")
    counts.set_label("Camera counts · 0° channel · shared display scale")
    fig.text(.5, .018, "Each SLM panel shows the full aperture. The fixed column grating is omitted from the phase view.",
             ha="center", fontsize=9)
    return fig


def layout_figure(hardware, old_layout, commands):
    factorial = protocol_definitions("factorial")
    placement = protocol_definitions("placement")
    comparisons = [
        ("Lab grid", old_layout),
        ("Ordered ring", layout_for(hardware, {"pattern": factorial["ring_64_medium"][1]})),
        ("Perturbed ring", layout_for(hardware, {"pattern": placement["perturbed_ring_64_strong"][1]})),
        ("Full panel grid", layout_for(hardware, {"pattern": factorial["full_panel_64_tight"][1]})),
        ("Full panel grid", layout_for(hardware, {"pattern": factorial["full_panel_16_tight"][1]})),
        ("Full panel grid", layout_for(hardware, {"pattern": factorial["full_panel_04_tight"][1]})),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 8), squeeze=False)
    fig.subplots_adjust(left=.08, right=.98, top=.82, bottom=.16, wspace=.18, hspace=.42)
    fig.suptitle("Across experiments, the SLM blocks define a different input basis", y=.976, fontsize=16)
    fig.text(.5, .91, "The examples reuse training probe 1. Layouts with fewer blocks use its first phase values.",
             ha="center", fontsize=10)
    for ax, (name, layout) in zip(axes.flat, comparisons):
        sample = show_phase(ax, phase_panel(layout, commands[:layout.n_modes]))
        first_y, first_x = layout.active_regions[0]
        height, width = first_y.stop - first_y.start, first_x.stop - first_x.start
        ax.set_title(f"{name}\n{layout.n_modes} phase controls · {height} × {width} active px/block", fontsize=10)
    phase_legend(fig, sample, [.27, .09, .46, .024])
    fig.text(.5, .018, "The new layouts are renderings. The corresponding optical measurements are still pending.",
             ha="center", fontsize=9)
    return fig


def contact_sheet(commands, first, number, sheet_count, grid):
    # One raster for all 100 thumbnails leaves the probe numbers as searchable PDF text.
    cell, stride, columns = 64, 81, 10
    rows = (len(commands) + columns - 1) // columns
    canvas = np.full((rows * stride, columns * stride), np.nan, np.float32)
    for index, command in enumerate(commands):
        row, col = divmod(index, columns)
        thumb = np.repeat(np.repeat(command.reshape(grid), cell // grid[0], axis=0), cell // grid[1], axis=1)
        y, x = row * stride, col * stride
        canvas[y:y + thumb.shape[0], x:x + thumb.shape[1]] = thumb

    fig = plt.figure(figsize=(10.5, 11.1), facecolor="white")
    fig.suptitle("Lab training phase probes", y=.98, fontsize=23, fontweight="bold")
    fig.text(.5, .935, f"Probes {first + 1:,}–{first + len(commands):,}  ·  Sheet {number} of {sheet_count}",
             ha="center", fontsize=12)
    ax = fig.add_axes([.06, .12, .89, .78])
    image = ax.imshow(canvas, cmap=PHASE.with_extremes(bad="white"), vmin=0, vmax=LEVELS_PER_2PI,
                      interpolation="nearest")
    ax.set_axis_off()
    for index in range(len(commands)):
        row, col = divmod(index, columns)
        ax.text(col * stride + cell / 2, row * stride + cell + 4, f"{first + index + 1:04d}",
                ha="center", va="center", fontsize=7)
    phase_legend(fig, image, [.28, .075, .44, .017])
    fig.text(.5, .018, "Each thumbnail shows the 8 × 8 phase commands from the capture in display order.",
             ha="center", fontsize=9)
    return fig


def write_gallery(capture, output):
    with capture_directory(capture) as directory:
        meta = read_json(directory / "metadata.json")
        stage = meta["splits"]["train"]
        if stage["status"] != "complete" or stage["n_completed"] != stage["n_requested"]:
            raise ValueError("The gallery requires a complete lab training capture")
        commands = np.load(directory / "train/levels.npy")
        layout = layout_for(meta["hardware"], meta["protocol"])
        if commands.shape != (stage["n_completed"], layout.n_modes) or np.prod(layout.grid) != layout.n_modes:
            raise ValueError("The training commands must fill the recorded lab grid")
        sample_ids = (0, 1, 2, len(commands) - 1)
        frames = np.load(directory / "train/frames.npy", mmap_mode="r")
        camera = polarization_channel(frames[list(sample_ids)], "0")
        del frames

    output.mkdir(parents=True, exist_ok=False)
    files = []
    title = "Lab phase probes and Meadowlark layout comparison"
    sheet_count = (len(commands) + PROBES_PER_SHEET - 1) // PROBES_PER_SHEET
    with PdfPages(output / "lab_phase_probe_gallery.pdf", metadata={"Title": title}) as pdf:
        for name, figure in (("what_changed_in_lab", history_figure(layout, commands, camera, sample_ids)),
                             ("what_changes_between_layouts", layout_figure(meta["hardware"], layout, commands[0]))):
            file = output / f"{name}.png"
            figure.savefig(file, dpi=160)
            pdf.savefig(figure)
            plt.close(figure)
            files.append(file)
        for index, start in enumerate(range(0, len(commands), PROBES_PER_SHEET), start=1):
            subset = commands[start:start + PROBES_PER_SHEET]
            figure = contact_sheet(subset, start, index, sheet_count, layout.grid)
            file = output / f"sheet_{index:02d}_probes_{start + 1:04d}-{start + len(subset):04d}.png"
            figure.savefig(file, dpi=145)
            pdf.savefig(figure)
            plt.close(figure)
            files.append(file)
    with ZipFile(output / "lab_phase_probe_sheets.zip", "w", compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.name)
    print(f"Wrote {len(commands)} training probes on {sheet_count} sheets to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gallery(args.capture, args.output)


if __name__ == "__main__":
    main()
