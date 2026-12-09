import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import openslide
import torch
from PIL import Image

from infer import predict_patch, probability_to_gray
from model import ProstateSegmenter, load_weights


PATCH_SIZE = 2048
TARGET_MPP = 0.5


def axis_tiles(length, tile_size, output_size):
    span = min(length, tile_size)
    valid_pixels = max(1, round(PATCH_SIZE * span / tile_size))
    for start in range(0, length, tile_size):
        # Shift the edge tile inward.
        origin = min(start, length - span)
        first = round(origin * output_size / length)
        last = round((origin + span) * output_size / length)
        if last > first:
            yield origin, slice(first, last), valid_pixels


def segment_slide(slide, model, device, mpp, downsample, output):
    width, height = slide.dimensions
    # Select a pyramid level for the 0.5 µm/pixel model input.
    tile_w, tile_h = (max(1, round(PATCH_SIZE * TARGET_MPP / value)) for value in mpp)
    level = slide.get_best_level_for_downsample(min(tile_w, tile_h) / PATCH_SIZE)
    scale = slide.level_downsamples[level]
    read_size = (max(1, round(tile_w / scale)), max(1, round(tile_h / scale)))
    out_w, out_h = math.ceil(width / downsample), math.ceil(height / downsample)
    columns = list(axis_tiles(width, tile_w, out_w))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(output.parent)) as work:
        shape = (out_h, out_w)
        total = np.memmap(Path(work) / "sum.raw", dtype=np.float32, mode="w+", shape=shape)
        count = np.memmap(Path(work) / "count.raw", dtype=np.uint8, mode="w+", shape=shape)
        for y, rows, valid_h in axis_tiles(height, tile_h, out_h):
            for x, cols, valid_w in columns:
                region = slide.read_region((x, y), level, read_size)
                # Fill transparent pixels with white.
                rgb = Image.new("RGB", region.size, "white")
                rgb.paste(region, mask=region.getchannel("A"))
                patch = cv2.resize(np.asarray(rgb), (PATCH_SIZE, PATCH_SIZE))
                probability = predict_patch(model, patch, device)
                size = (cols.stop - cols.start, rows.stop - rows.start)
                total[rows, cols] += cv2.resize(probability[:valid_h, :valid_w], size)
                count[rows, cols] += 1

        # Reuse the count file for the averaged, 8-bit output.
        for y in range(0, out_h, 256):
            rows = slice(y, y + 256)
            count[rows] = probability_to_gray(total[rows] / count[rows])
        png = Path(work) / "probability.png"
        if not cv2.imwrite(str(png), count):
            raise OSError("Could not write output PNG")
        del total, count
        png.replace(output)


def main():
    parser = argparse.ArgumentParser(description="Save a whole-slide carcinoma probability map.")
    parser.add_argument("--slide", required=True, help="Input OpenSlide-readable WSI")
    parser.add_argument("--output", required=True, type=Path, help="Output probability map (.png)")
    parser.add_argument("--weights", required=True, help="Trained checkpoint (.pth)")
    parser.add_argument("--downsample", type=float, default=10, help="Output downsampling from level 0 (default: 10)")
    parser.add_argument("--mpp", type=float, help="Override level-0 microns per pixel for both axes")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must be a .png file")
    if not math.isfinite(args.downsample) or args.downsample < 1:
        parser.error("--downsample must be finite and >= 1")

    with openslide.OpenSlide(args.slide) as slide:
        if args.mpp is None:
            try:
                mpp = [float(slide.properties[key]) for key in
                       (openslide.PROPERTY_NAME_MPP_X, openslide.PROPERTY_NAME_MPP_Y)]
            except (KeyError, ValueError, TypeError):
                parser.error("Missing or invalid slide MPP. Pass the level-0 spacing with --mpp.")
        else:
            mpp = [args.mpp, args.mpp]
        if not all(math.isfinite(value) and value > 0 for value in mpp):
            parser.error("Level-0 MPP must be finite and positive (slide metadata or --mpp).")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ProstateSegmenter()
        load_weights(model, args.weights)
        segment_slide(slide, model.to(device).eval(), device, mpp, args.downsample, args.output)


if __name__ == "__main__":
    main()
