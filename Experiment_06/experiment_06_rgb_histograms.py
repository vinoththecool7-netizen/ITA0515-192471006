"""Experiment 06: Separate RGB channels and plot their histograms.

Run: python experiment_06_rgb_histograms.py [input_image] [--headless]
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
    parser = argparse.ArgumentParser(description="Separate RGB channels and plot their histograms")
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

    # cv2.split returns B, G, R in that order.
    blue, green, red = cv2.split(image)
    channels = [("Red", red, "red"), ("Green", green, "green"),
                ("Blue", blue, "blue")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    zeros = np.zeros_like(blue)
    visualizations = [cv2.merge((zeros, zeros, red)),
                      cv2.merge((zeros, green, zeros)),
                      cv2.merge((blue, zeros, zeros))]
    for col, ((name, channel, plot_color), visualization) in enumerate(
            zip(channels, visualizations)):
        save_image(args.output_dir / f"{name.lower()}_channel.png", channel)
        axes[0, col].imshow(cv2.cvtColor(visualization, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"{name} channel")
        axes[0, col].axis("off")
        # Each histogram has one bin per intensity from 0 to 255.
        histogram = cv2.calcHist([channel], [0], None, [256], [0, 256])
        assert int(histogram.sum()) == channel.size
        ax = axes[1, col]
        ax.plot(histogram.ravel(), color=plot_color)
        ax.set_title(f"{name} histogram")
        ax.set_xlim(0, 255)
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Pixel count")

    fig.tight_layout()
    fig.savefig(args.output_dir / "rgb_histograms.png", dpi=150)
    if not args.headless:
        plt.show()
    plt.close(fig)
    print("Saved the three channel images and their histograms.")


if __name__ == "__main__":
    main()
