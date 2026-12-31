"""Experiment 12: Calculate and display RGB intensity histograms.

Run: python experiment_12_rgb_intensity_histograms.py [input_image] [--headless]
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
    parser = argparse.ArgumentParser(description="Calculate and display RGB intensity histograms")
    parser.add_argument("image", nargs="?", help="Path to an input image")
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

    # OpenCV indexes BGR channels as 0, 1, 2. Each histogram has 256 bins.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    show_image(axes[0], image, "Original")
    for label, index, color in [("Red", 2, "red"), ("Green", 1, "green"), ("Blue", 0, "blue")]:
        hist = cv2.calcHist([image], [index], None, [256], [0, 256]).ravel()
        assert int(hist.sum()) == image.shape[0] * image.shape[1]
        axes[1].plot(np.arange(256), hist, color=color, label=label)
    axes[1].set_title("RGB intensity histograms")
    axes[1].set_xlabel("Pixel intensity (0-255)")
    axes[1].set_ylabel("Pixel count")
    axes[1].set_xlim(0, 255)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "rgb_histograms.png", dpi=150)
    if not args.headless:
        plt.show()
    plt.close(fig)
    print("Saved RGB histogram plot.")


if __name__ == "__main__":
    main()
