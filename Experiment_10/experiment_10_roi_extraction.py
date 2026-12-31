"""Experiment 10: Extract and save a rectangular region of interest.

Run: python experiment_10_roi_extraction.py [input_image] [--headless]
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
    parser = argparse.ArgumentParser(description="Extract and save a rectangular region of interest")
    parser.add_argument("image", nargs="?", help="Path to an input image")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--headless", action="store_true",
                        help="Save results without opening a figure window")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="ROI origin (x, y), width and height; default is central region")
    args = parser.parse_args()

    if args.headless:
        plt.switch_backend("Agg")

    image = cv2.imread(args.image) if args.image else sample_image()
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    height, width = image.shape[:2]
    x, y, w, h = args.roi if args.roi else (width // 4, height // 4,
                                            max(1, width // 2), max(1, height // 2))
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        parser.error("ROI must be a positive rectangle inside the image.")
    # NumPy slicing is [row range, column range], i.e. [y, x].
    roi = image[y:y+h, x:x+w].copy()
    save_image(args.output_dir / "roi.png", roi)
    marked = image.copy()
    cv2.rectangle(marked, (x, y), (x+w-1, y+h-1), (0, 0, 255), 2)
    save_image(args.output_dir / "selected_region.png", marked)
    comparison(args, [("Selected ROI", marked), ("Extracted region", roi)])
    print(f"Saved ROI at x={x}, y={y}, width={w}, height={h}.")


if __name__ == "__main__":
    main()
