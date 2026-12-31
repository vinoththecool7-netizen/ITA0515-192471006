"""Experiment 16: Perform rotation, resizing and grayscale conversion on an image.

Run: python experiment_16_image_processing_application.py [input_image] [--headless]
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
    parser = argparse.ArgumentParser(description="Perform rotation, resizing and grayscale conversion on an image")
    parser.add_argument("image", nargs="?", help="Path to an input image")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--headless", action="store_true",
                        help="Save results without opening a figure window")
    parser.add_argument("--angle", type=int, choices=[90, 180, 270], default=90,
                        help="Clockwise angle; default: 90")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="Positive resize factor; default: 0.5")
    args = parser.parse_args()

    if args.headless:
        plt.switch_backend("Agg")

    image = cv2.imread(args.image) if args.image else sample_image()
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not np.isfinite(args.scale) or args.scale <= 0:
        parser.error("Scale must be a finite positive number.")
    rotation_codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                      270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    rotated = cv2.rotate(image, rotation_codes[args.angle])
    h, w = rotated.shape[:2]
    size = (max(1, round(w * args.scale)), max(1, round(h * args.scale)))
    resized = cv2.resize(rotated, size,
                         interpolation=cv2.INTER_AREA if args.scale < 1 else cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # Save each stage of the transformation pipeline.
    save_image(args.output_dir / "rotated.png", rotated)
    save_image(args.output_dir / "resized.png", resized)
    save_image(args.output_dir / "grayscale.png", gray)
    comparison(args, [("Original", image), (f"Rotated {args.angle} degrees", rotated),
                      (f"Resized ({size[0]} x {size[1]})", resized), ("Grayscale", gray)],
               rows=2, cols=2)
    print(f"Rotation: {args.angle} degrees clockwise; resized to {size}; grayscale saved.")


if __name__ == "__main__":
    main()
