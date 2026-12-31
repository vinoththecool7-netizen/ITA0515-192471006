"""Experiment 13: Resize an image with nearest-neighbour and bicubic interpolation.

Run: python experiment_13_interpolation_comparison.py [input_image] [--headless]
Install dependencies: pip install opencv-python numpy matplotlib
If no input is specified, a synthetic colour image is generated.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


def sample_image():
    """Create a repeatable, non-square example with edges and colours."""
    image = np.full((240, 360, 3), (225, 225, 225), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (145, 100), (30, 100, 235), -1)
    cv2.circle(image, (255, 90), 50, (40, 190, 60), -1)
    cv2.line(image, (25, 210), (330, 165), (235, 70, 30), 8)
    cv2.putText(image, "OpenCV", (25, 150), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (30, 30, 30), 2, cv2.LINE_AA)
    return image


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def show_image(ax, image, title):
    """Display an OpenCV image correctly in Matplotlib."""
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    elif image.shape[2] == 4:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")


def comparison(args, panels, rows=1, cols=2):
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    for ax, (title, result) in zip(axes.flat, panels):
        show_image(ax, result, title)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output_dir / "comparison.png", dpi=150)
    if not args.headless:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Resize an image with nearest-neighbour and bicubic interpolation")
    parser.add_argument("image", nargs="?", help="Path to an input image")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--headless", action="store_true",
                        help="Save results without opening a figure window")
    parser.add_argument("--scale", type=float, default=2.0,
                        help="Positive scale factor; default: 2.0")
    args = parser.parse_args()

    if args.headless:
        plt.switch_backend("Agg")

    image = cv2.imread(args.image) if args.image else sample_image()
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not np.isfinite(args.scale) or args.scale <= 0:
        parser.error("Scale must be a finite positive number.")
    height, width = image.shape[:2]
    size = (max(1, round(width * args.scale)), max(1, round(height * args.scale)))
    nearest = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    bicubic = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    save_image(args.output_dir / "nearest.png", nearest)
    save_image(args.output_dir / "bicubic.png", bicubic)
    comparison(args, [("Original", image), ("Nearest-neighbour", nearest),
                      ("Bicubic", bicubic)], rows=1, cols=3)
    print(f"Input: {width}x{height}, output: {size[0]}x{size[1]}")
    print("Nearest-neighbour copies the closest pixel; when enlarged it keeps hard edges"
          " but often creates jagged, blocky steps.")
    print("Bicubic estimates pixels from 4x4 neighbours; when enlarged it usually produces"
          " smoother edges with less pixelation, but can introduce ringing or softness.")
    print("Neither method creates genuine new detail.")


if __name__ == "__main__":
    main()
