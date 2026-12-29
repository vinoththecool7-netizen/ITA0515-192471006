"""Experiment 01: Image rotation by 90, 180 and 270 degrees clockwise.

Run: python experiment_01_rotation.py [input_image] [--headless]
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
    parser = argparse.ArgumentParser(description="Image rotation by 90, 180 and 270 degrees clockwise")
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

    rotations = [
        ("90 degrees clockwise", "rotation_90.png",
         cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)),
        ("180 degrees clockwise", "rotation_180.png",
         cv2.rotate(image, cv2.ROTATE_180)),
        ("270 degrees clockwise", "rotation_270.png",
         cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]
    # Each result is saved separately, then displayed side by side.
    for _, filename, rotated in rotations:
        save_image(args.output_dir / filename, rotated)

    panels = [("Original", image)] + [
        (title, result) for title, _, result in rotations
    ]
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
    print("Saved rotations of 90, 180 and 270 degrees clockwise.")


if __name__ == "__main__":
    main()
