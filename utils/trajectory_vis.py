import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_DATA_DIR = Path(
    "results"
) / "64x64_RandomPoint_S40960_ZoomPaVasculature_DISP_16_ROT_5_FREQ_SHIFT_HZ_5_BW_SHIFT_HZ_2_FREQ_ANGLE_HZ_5_BW_ANGLE_HZ_2" / "nstm_decoupled" / "exp_results_X1"
DEFAULT_PIXEL_TO_CM = 9.5 / 64.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize saved trajectory/jitter comparison data without rerunning training."
    )
    parser.add_argument(
        "--data_path",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing jitter_comparison_data.npz/csv, or the data file itself.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <data_dir>/jitter_comparison_large.png.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output figure DPI.")
    parser.add_argument(
        "--unit",
        choices=("cm", "pixel"),
        default="cm",
        help="Translation unit to plot. Defaults to real-world cm using 64 pixels = 9.5 cm.",
    )
    parser.add_argument(
        "--pixel_to_cm",
        type=float,
        default=DEFAULT_PIXEL_TO_CM,
        help="Pixel-to-centimeter conversion factor. Default: 9.5 / 64.",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Save with transparent background.",
    )
    return parser.parse_args()


def resolve_data_file(path):
    path = Path(path)
    if path.is_file():
        return path

    npz_path = path / "jitter_comparison_data.npz"
    csv_path = path / "jitter_comparison_data.csv"
    if npz_path.exists():
        return npz_path
    if csv_path.exists():
        return csv_path
    raise FileNotFoundError(f"Cannot find jitter_comparison_data.npz or .csv under {path}")


def load_data(path):
    data_file = resolve_data_file(path)
    if data_file.suffix.lower() == ".npz":
        with np.load(data_file) as data:
            arrays = {key: data[key] for key in data.files}
    elif data_file.suffix.lower() == ".csv":
        table = np.genfromtxt(data_file, delimiter=",", names=True)
        arrays = {name: table[name] for name in table.dtype.names}
    else:
        raise ValueError(f"Unsupported data file: {data_file}")

    return arrays, data_file


def pick_translation_arrays(data, unit, pixel_to_cm=DEFAULT_PIXEL_TO_CM):
    if unit == "cm":
        if all(key in data for key in ("real_dx_cm", "est_dx_cm", "real_dy_cm", "est_dy_cm")):
            real_dx = data["real_dx_cm"]
            est_dx = data["est_dx_cm"]
            real_dy = data["real_dy_cm"]
            est_dy = data["est_dy_cm"]
            l2_distance = data.get("l2_distance_cm")
        else:
            real_dx = data["real_dx"] * pixel_to_cm
            est_dx = data["est_dx"] * pixel_to_cm
            real_dy = data["real_dy"] * pixel_to_cm
            est_dy = data["est_dy"] * pixel_to_cm
            l2_distance = data.get("l2_distance")
            if l2_distance is not None:
                l2_distance = l2_distance * pixel_to_cm

        return {
            "real_dx": real_dx,
            "est_dx": est_dx,
            "real_dy": real_dy,
            "est_dy": est_dy,
            "l2_distance": l2_distance,
            "unit_label": "cm",
            "disp_label": "Displacement (cm)",
            "dx_label": "DX (cm)",
            "dy_label": "DY (cm)",
        }

    return {
        "real_dx": data["real_dx"],
        "est_dx": data["est_dx"],
        "real_dy": data["real_dy"],
        "est_dy": data["est_dy"],
        "l2_distance": data.get("l2_distance"),
        "unit_label": "pixels",
        "disp_label": "Displacement (pixels)",
        "dx_label": "DX (pixels)",
        "dy_label": "DY (pixels)",
    }


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 18,
            "axes.labelsize": 22,
            "axes.titlesize": 24,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 17,
            "axes.linewidth": 1.1,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_trajectory(data, output_png, dpi=300, unit="cm", pixel_to_cm=DEFAULT_PIXEL_TO_CM, transparent=False):
    setup_style()
    output_png = Path(output_png)
    trans = pick_translation_arrays(data, unit, pixel_to_cm=pixel_to_cm)

    real_dx = trans["real_dx"]
    est_dx = trans["est_dx"]
    real_dy = trans["real_dy"]
    est_dy = trans["est_dy"]
    l2_distance = trans["l2_distance"]
    if l2_distance is None:
        l2_distance = np.sqrt((real_dx - est_dx) ** 2 + (real_dy - est_dy) ** 2)

    has_rotation = "real_rot_deg" in data and "est_rot_deg" in data
    num_plots = 4 if has_rotation else 3

    title_font = 24
    label_font = 22
    tick_font = 18
    legend_font = 17
    line_width = 2.8

    fig = plt.figure(figsize=(num_plots * 7.0, 7.6))

    ax = plt.subplot(1, num_plots, 1)
    ax.plot(real_dx, label="Real DX", color="blue", alpha=0.65, linewidth=line_width)
    ax.plot(est_dx, label="Model Est DX", color="red", linestyle="--", linewidth=line_width)
    ax.set_title("Horizontal Displacement (DX)", fontsize=title_font)
    ax.set_xlabel("Sample index", fontsize=label_font)
    ax.set_ylabel(trans["disp_label"], fontsize=label_font)
    ax.legend(fontsize=legend_font)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.tick_params(axis="both", labelsize=tick_font)

    ax = plt.subplot(1, num_plots, 2)
    ax.plot(real_dy, label="Real DY", color="green", alpha=0.65, linewidth=line_width)
    ax.plot(est_dy, label="Model Est DY", color="darkorange", linestyle="--", linewidth=line_width)
    ax.set_title("Vertical Displacement (DY)", fontsize=title_font)
    ax.set_xlabel("Sample index", fontsize=label_font)
    ax.set_ylabel(trans["disp_label"], fontsize=label_font)
    ax.legend(fontsize=legend_font)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.tick_params(axis="both", labelsize=tick_font)

    ax = plt.subplot(1, num_plots, 3)
    ax.plot(real_dx, real_dy, label="Real Path", color="purple", alpha=0.55, linewidth=line_width)
    ax.plot(est_dx, est_dy, label="Model Est Path", color="crimson", linestyle="--", linewidth=line_width)
    ax.scatter(0, 0, color="green", marker="o", s=120, label="Start", zorder=5)
    ax.scatter(real_dx[-1], real_dy[-1], color="blue", marker="x", s=120, alpha=0.6)
    ax.scatter(est_dx[-1], est_dy[-1], color="red", marker="x", s=120)
    ax.set_title(
        f"2D Trajectory Comparison\nMean L2 Distance: {np.mean(l2_distance):.4f} {trans['unit_label']}",
        fontsize=title_font,
    )
    ax.set_xlabel(trans["dx_label"], fontsize=label_font)
    ax.set_ylabel(trans["dy_label"], fontsize=label_font)
    ax.legend(fontsize=legend_font)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.axis("equal")
    ax.tick_params(axis="both", labelsize=tick_font)

    if has_rotation:
        real_rot = data["real_rot_deg"]
        est_rot = data["est_rot_deg"]
        if "rotation_cosine_similarity" in data:
            cos_sim = data["rotation_cosine_similarity"]
        else:
            real_rot_rad = np.radians(real_rot)
            est_rot_rad = np.radians(est_rot)
            real_vec = np.stack([np.cos(real_rot_rad), np.sin(real_rot_rad)], axis=-1)
            est_vec = np.stack([np.cos(est_rot_rad), np.sin(est_rot_rad)], axis=-1)
            cos_sim = np.sum(real_vec * est_vec, axis=-1)

        ax = plt.subplot(1, num_plots, 4)
        ax.plot(real_rot, label="Real Rotation", color="teal", alpha=0.65, linewidth=line_width)
        ax.plot(est_rot, label="Model Est Rot", color="magenta", linestyle="--", linewidth=line_width)
        ax.set_title(
            f"Rotation (Degrees)\nMean Cosine Similarity: {np.mean(cos_sim):.4f}",
            fontsize=title_font,
        )
        ax.set_xlabel("Sample index", fontsize=label_font)
        ax.set_ylabel("Degrees", fontsize=label_font)
        ax.legend(fontsize=legend_font)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.tick_params(axis="both", labelsize=tick_font)

    fig.tight_layout(w_pad=2.0)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi, bbox_inches="tight", transparent=transparent)

    output_pdf = output_png.with_suffix(".pdf")
    fig.savefig(output_pdf, bbox_inches="tight", transparent=transparent)
    plt.close(fig)

    return output_png, output_pdf


def main():
    args = parse_args()
    data, data_file = load_data(args.data_path)
    data_dir = data_file.parent
    output = args.output or (data_dir / "jitter_comparison_large.png")

    png_path, pdf_path = plot_trajectory(
        data,
        output,
        dpi=args.dpi,
        unit=args.unit,
        pixel_to_cm=args.pixel_to_cm,
        transparent=args.transparent,
    )
    print(f"Loaded trajectory data: {data_file}")
    print(f"Saved trajectory plot: {png_path}")
    print(f"Saved trajectory plot: {pdf_path}")


if __name__ == "__main__":
    main()
