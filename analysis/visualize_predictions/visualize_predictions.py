"""Prediction overlay figures for selected internal (AUL) and external (SMC) images.

Run from the repository root:
    python -m analysis.visualize_predictions.visualize_predictions

Style: annotation as fill, prediction as outline,
blue for liver and orange for mass. All predictions come from the data
efficiency experiment (seed 42, final checkpoint, fold 0), from the 588-image
pool model except the training pool sweep, which uses all four pool sizes.

Predicted mass outlines show the retained mask (after the study's noise-floor
filter), so an outlined mass is exactly what counts as a presence flag.
SMC has no segmentation annotations: hemangioma images show the caliper-twin
proxy mass as the fill, and HCC images (the introduction's vignette patient,
HCC_1146) show predictions only.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from analysis.predictions_dataset.build_predictions_dataset import dice_score, retained_mass_mask
from analysis.predictions_dataset.load_predictions_dataset import load_predictions_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).with_name("visualizations")
EXTERNAL_IMAGES_DIR = PROJECT_ROOT / "archives/06_external_validation/clean/prepared/images"

EXPERIMENT = "data_efficiency"
TRAINING_SET_SIZE = 588  # unless a panel names another pool
CHECKPOINT = "final"
FOLD = 0

# (output file, images, what the panel shows). Fold-0 outcomes; each panel
# stacks its images vertically above one shared legend. An image is an image_id
# (588-image pool model) or an (image_id, training_set_size) pair.
PANELS = [
    ("near_perfect_overlap_panel.pdf", ["liver_0699", "liver_0613"],
     "near-perfect overlap: malignant, benign"),
    ("overlap_iou_02_not_05_panel.pdf", ["liver_0657", "liver_0710"],
     "Overlap IoU>0.2 but not IoU>0.5: oversized mass, undersized mass that passes every centroid criterion"),
    ("barely_overlaps_panel.pdf", ["liver_0713"],
     "barely overlaps: malignant"),
    ("complete_miss_panel.pdf", ["liver_0643", "liver_0609"],
     "complete miss: no mass predicted (malignant), mass predicted elsewhere (benign)"),
    ("smc_hemangioma_proxy_panel.pdf", ["smc_Hem_410_6e10284c", "smc_Hem_387_0a0740ce"],
     "SMC hemangioma vs caliper-derived proxy: near-perfect overlap, complete miss"),
    ("smc_HCC_1146_panel.pdf", ["smc_HCC_1146_0e8bba85", "smc_HCC_1146_10b944a1", "smc_HCC_1146_a0d5a81f"],
     "introduction's vignette patient: flagged, unflagged, unflagged"),
    ("smc_HCC_1371_panel.pdf",
     ["smc_HCC_1371_8f5f6435", "smc_HCC_1371_9c1a6302", "smc_HCC_1371_fa0c79ef", "smc_HCC_1371_fb670e85"],
     "four-image HCC patient, 1.5 cm mass: flagged, flagged, unflagged, flagged"),
    ("training_pool_sweep_panel.pdf", [("liver_0656", size) for size in (588, 294, 147, 74)],
     "one malignant image, predicted by each training pool's model"),
]
# Grid columns for panels that are not a single vertical stack.
PANEL_COLUMNS = {"training_pool_sweep_panel.pdf": 2, "smc_HCC_1371_panel.pdf": 2}

# (display name, dataset field) for the AUL metrics box, in display order.
DETECTION_FLAGS = [
    ("Presence", "triage_detection_flag"),
    ("Overlap IoU>0.0", "overlap_detection_iou_00_flag"),
    ("Overlap IoU>0.2", "overlap_detection_iou_02_flag"),
    ("Overlap IoU>0.5", "overlap_detection_iou_05_flag"),
    ("Centroid deq 1.0", "centroid_detection_deq_100_flag"),
    ("Centroid deq 0.5", "centroid_detection_deq_050_flag"),
    ("Centroid deq 0.25", "centroid_detection_deq_025_flag"),
]

BLUE =np.array([42, 120, 214])
ORANGE = np.array([235, 104, 52])
BLUE_HEX = "#2a78d6"
ORANGE_HEX = "#eb6834"


def load_gray(path):
    return np.array(Image.open(path).convert("L"))


def outline(mask):
    return ndimage.binary_dilation(mask, iterations=2) ^ mask


def source_label(row):
    """Short source name for the header, e.g. 'Benign/41.jpg' or 'HCC_1146/0e8bba85.jpg'."""
    parts = Path(row.original_data_path).parts
    if row.image_id.startswith("smc_"):
        return f"SMC {parts[-2]}/{parts[-1][:8]}.jpg"
    return f"{parts[-3]}/{parts[-1]}"


def render_overlay(row, show_pool=False):
    """Return the overlay raster, header text, and legend labels for one image."""
    external = row.image_id.startswith("smc_")
    if external:
        image_path = EXTERNAL_IMAGES_DIR / f"{row.image_id}_0000.png"
    else:
        image_path = PROJECT_ROOT / Path(row.reference_path).parent.parent / "imagesTs" / f"{row.image_id}_0000.png"
    img = load_gray(image_path)
    pred = load_gray(PROJECT_ROOT / row.prediction_path)

    reference_liver = reference_mass = None
    if row.reference_path:
        label = load_gray(PROJECT_ROOT / row.reference_path)
        reference_liver, reference_mass = label >= 1, label == 2
    elif row.proxy_mass_reference_path:
        reference_mass = load_gray(PROJECT_ROOT / row.proxy_mass_reference_path) > 0

    rgb = np.stack([img, img, img], axis=-1).astype(np.float64)
    if reference_liver is not None:
        rgb[reference_liver] = rgb[reference_liver] * 0.85 + BLUE * 0.15
    if reference_mass is not None:
        rgb[reference_mass] = rgb[reference_mass] * 0.65 + ORANGE * 0.35

    # Prediction outlines (mass drawn last so orange wins over blue)
    pred_mass = retained_mass_mask(pred == 2)
    pred_liver = (pred >= 1) & ~pred_mass
    if pred_liver.any():
        rgb[outline(pred_liver) & ~pred_mass] = BLUE
    if pred_mass.any():
        rgb[outline(pred_mass)] = ORANGE

    lines = [source_label(row)]
    if show_pool:
        lines.append(f"Training pool: {row.training_set_size} images")
    lines += ["", "Detected?"]
    if external:
        lines.append(f"Presence: {yes_no(row.triage_detection_flag)}")
        if reference_mass is not None:
            lines += ["", "Segmentation (vs proxy)", f"Mass Dice: {dice_score(pred_mass, reference_mass):.3f}"]
    else:
        lines += [f"{name}: {yes_no(getattr(row, field))}" for name, field in DETECTION_FLAGS]
        lines += ["", "Segmentation", f"Liver Dice: {row.liver_dice:.3f}"]
        if row.mass_dice is not None:
            lines.append(f"Mass Dice: {row.mass_dice:.3f}")
    text = "\n".join(lines)

    # Legend columns: annotation fills, then prediction outlines.
    predictions = [
        mpatches.Patch(facecolor="none", edgecolor=ORANGE_HEX, linewidth=2, label="Mass prediction(s)"),
        mpatches.Patch(facecolor="none", edgecolor=BLUE_HEX, linewidth=2, label="Liver prediction"),
    ]
    if not external:
        handles = [
            mpatches.Patch(facecolor=ORANGE_HEX, label="Mass annotation"),
            mpatches.Patch(facecolor=BLUE_HEX, label="Liver annotation"),
            *predictions,
        ]
    elif reference_mass is not None:
        handles = [
            mpatches.Patch(facecolor=ORANGE_HEX, label="Mass proxy (caliper-derived)"),
            mpatches.Patch(facecolor="none", edgecolor="none", label=" "),  # no liver annotation
            *predictions,
        ]
    else:
        handles = predictions

    return rgb.astype(np.uint8), text, handles


def yes_no(flag):
    return "n/a" if flag is None else ("yes" if flag else "no")


def draw_image(ax, rgb_uint8, text, fontsize):
    h, w = rgb_uint8.shape[:2]
    ax.imshow(rgb_uint8, interpolation="none")
    ax.axis("off")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # flip so y=0 is top, matching image coords
    ax.text(
        0.012, 0.98, text,
        transform=ax.transAxes,
        fontsize=fontsize,
        va="top", ha="left",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=4),
    )


LEGEND_STYLE = dict(framealpha=0.85, facecolor="white", edgecolor="none", borderpad=0.6)


def make_panel(rows, out_path, columns=1):
    """Overlays in a grid (row-major), scaled to a common width, with one shared legend below."""
    show_pool = len({row.training_set_size for row in rows}) > 1
    rendered = [render_overlay(row, show_pool) for row in rows]
    width = max(rgb.shape[1] for rgb, _, _ in rendered)
    heights = [rgb.shape[0] * width / rgb.shape[1] for rgb, _, _ in rendered]
    row_heights = [max(heights[i:i + columns]) for i in range(0, len(heights), columns)]
    gap = 8  # px
    handles = rendered[0][2]
    legend_h = 50 if len(handles) == 2 else 75  # px; one or two legend rows

    dpi = 100
    fig_w = columns * width + (columns - 1) * gap
    fig_h = sum(row_heights) + (len(row_heights) - 1) * gap + legend_h
    fig = plt.figure(figsize=(fig_w / dpi, fig_h / dpi), dpi=dpi)
    fontsize = max(8, int(min(heights)) // 65)
    y = fig_h  # top edge of the current grid row, in px
    for i, ((rgb_uint8, text, _), h) in enumerate(zip(rendered, heights)):
        row, column = divmod(i, columns)
        if column == 0 and row > 0:
            y -= row_heights[row - 1] + gap
        x = column * (width + gap)
        ax = fig.add_axes([x / fig_w, (y - h) / fig_h, width / fig_w, h / fig_h])
        draw_image(ax, rgb_uint8, text, fontsize)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        fontsize=fontsize,
        **LEGEND_STYLE,
    )

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main():
    data = load_predictions_dataset()
    rows = {
        (row.image_id, row.training_set_size): row
        for row in data.rows
        if row.experiment_name == EXPERIMENT
        and row.checkpoint == CHECKPOINT
        and row.fold == FOLD
        and row.evaluation_split in ("test", "external_clean")
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Dataset snapshot {data.snapshot_id}; {EXPERIMENT} {CHECKPOINT} fold {FOLD} [training pool]")
    for name, images, shows in PANELS:
        keys = [image if isinstance(image, tuple) else (image, TRAINING_SET_SIZE) for image in images]
        make_panel([rows[key] for key in keys], OUTPUT_DIR / name, PANEL_COLUMNS.get(name, 1))
        print(f"  {name}: {shows} ({', '.join(f'{i} [{n}]' for i, n in keys)})")


if __name__ == "__main__":
    main()
