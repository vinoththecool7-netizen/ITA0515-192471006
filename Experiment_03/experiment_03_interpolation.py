"""Experiment 03: Compare nearest-neighbour, bilinear and bicubic resizing.

Run: python experiment_03_interpolation.py [input_image] [--headless]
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
    parser = argparse.ArgumentParser(description="Compare nearest-neighbour, bilinear and bicubic resizing")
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
    new_size = (w * 2, h * 2)  # cv2.resize expects (width, height).
    methods = [
        ("Nearest-neighbour", "nearest.png", cv2.INTER_NEAREST),
        ("Bilinear", "bilinear.png", cv2.INTER_LINEAR),
        ("Bicubic", "bicubic.png", cv2.INTER_CUBIC),
    ]
    panels = [("Original", image)]
    for title, filename, method in methods:
        resized = cv2.resize(image, new_size, interpolation=method)
        save_image(args.output_dir / filename, resized)
        panels.append((title, resized))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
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
    print("Nearest-neighbour is fast but can look blocky.")
    print("Bilinear smooths edges; bicubic often gives smoother enlargement.")
    print(f"Original: {w} x {h}. Resized: {new_size[0]} x {new_size[1]}.")


if __name__ == "__main__":
    main()
