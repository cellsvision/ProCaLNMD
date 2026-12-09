import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from model import ProstateSegmenter, load_weights


@torch.no_grad()
def predict_patch(model, rgb, device="cpu"):
    """Return the carcinoma probability at each pixel of an RGB patch."""
    image = np.asarray(rgb, dtype=np.float32) / 255.0
    image -= (0.485, 0.456, 0.406)
    image /= (0.229, 0.224, 0.225)
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return model(tensor)[0, 1].cpu().numpy()


def probability_to_gray(probability):
    return np.rint(probability * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Save a carcinoma probability map for an RGB patch on CPU.")
    parser.add_argument("--weights", required=True, help="Trained checkpoint (.pth)")
    parser.add_argument("--image", required=True, help="Input RGB patch (.png)")
    parser.add_argument("--output", required=True, type=Path, help="Output probability map (.png)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must be a .png file")

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    height, width = image.shape[:2]
    if height % 16 or width % 16:
        parser.error(f"Height and width must be multiples of 16 (got {height} x {width})")
    model = ProstateSegmenter()
    load_weights(model, args.weights)
    probability = predict_patch(model.eval(), cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(probability_to_gray(probability)).save(args.output)


if __name__ == "__main__":
    main()
