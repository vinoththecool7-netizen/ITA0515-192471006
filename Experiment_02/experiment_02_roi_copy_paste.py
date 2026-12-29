"""Experiment 02: Copy and paste a rectangular region of interest.

Run: python experiment_02_roi_copy_paste.py [input_image] [--headless]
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


def main():
    parser = argparse.ArgumentParser(description="Copy and paste a rectangular region of interest")
    parser.add_argument("image", nargs="?", help="Path to a colour input image")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--headless", action="store_true",
                        help="Save results without opening a figure window")
    args = parser.parse_args()

    if args.headless:
        plt.switch_backend("Agg")

    image = cv2.imread(args.image) if args.image else sample_image()
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    h, w = image.shape[:2]
    if h < 4 or w < 4:
        parser.error("Image must be at least 4 x 4 pixels")

    # Rectangular ROI in the upper-left; coordinates are (column, row).
    roi_w, roi_h = w // 3, h // 3
    x1, y1 = w // 12, h // 12
    x2, y2 = w - roi_w - w // 12, h - roi_h - h // 12
    roi = image[y1:y1 + roi_h, x1:x1 + roi_w].copy()
    result = image.copy()
    result[y2:y2 + roi_h, x2:x2 + roi_w] = roi
    assert np.array_equal(result[y2:y2 + roi_h, x2:x2 + roi_w], roi)

    # Mark source and destination in the displayed copies only.
    source = image.copy()
    marked = result.copy()
    cv2.rectangle(source, (x1, y1),
                  (x1 + roi_w - 1, y1 + roi_h - 1), (0, 0, 255), 2)
    cv2.rectangle(marked, (x2, y2),
                  (x2 + roi_w - 1, y2 + roi_h - 1), (0, 150, 0), 2)
    save_image(args.output_dir / "roi.png", roi)
    save_image(args.output_dir / "pasted_image.png", result)
    panels = [("Source rectangle", source), ("Pasted ROI", marked)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (title, result) in zip(axes.flat, panels):
        # OpenCV stores colour as BGR; Matplotlib expects RGB.
        if result.ndim == 2:
            ax.imshow(result, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output_dir / "comparison.png", dpi=150)
    if not args.headless:
        plt.show()
    plt.close(fig)
    print(f"Copied ROI {roi_w} x {roi_h} from ({x1}, {y1}) to ({x2}, {y2}).")


if __name__ == "__main__":
    main()
