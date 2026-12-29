"""Experiment 07: Compare half-size and double-size images.

Run: python experiment_07_half_and_double_size.py [input_image] [--headless]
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
    parser = argparse.ArgumentParser(description="Compare half-size and double-size images")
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
    # Area interpolation is suited to shrinking; cubic to enlargement.
    half = cv2.resize(image, (max(1, w // 2), max(1, h // 2)),
                      interpolation=cv2.INTER_AREA)
    double = cv2.resize(image, (w * 2, h * 2),
                        interpolation=cv2.INTER_CUBIC)
    save_image(args.output_dir / "half_size.png", half)
    save_image(args.output_dir / "double_size.png", double)
    panels = [(f"Original: {w} x {h}", image),
              (f"Half: {half.shape[1]} x {half.shape[0]}", half),
              (f"Double: {double.shape[1]} x {double.shape[0]}", double)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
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
    print("Half-size loses some fine detail; double-size interpolates pixels")
    print("and does not recover additional real detail.")


if __name__ == "__main__":
    main()
