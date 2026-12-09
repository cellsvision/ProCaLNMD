import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

# Raise Pillow's pixel-count warning threshold for large ROI masks.
Image.MAX_IMAGE_PIXELS = 1 << 30


def names(path):
    entries = [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if any(Path(s).is_absolute() or ".." in Path(s).parts for s in entries):
        raise ValueError(f"Expected relative names in {path}")
    return entries


def read_mask(path):
    # Preserve palette indices in indexed PNGs.
    with Image.open(path) as image:
        mask = np.array(image)
    if mask.ndim != 2 or mask.dtype.kind not in "uib" or mask.min() < 0 or mask.max() > 2:
        raise ValueError(f"Expected single-channel mask with labels 0, 1, 2 in {path}")
    # Use uint8 so binary masks can also hold ignore label 2.
    return mask.astype(np.uint8, copy=False)


def labeled_pools(root, slides, details):
    foreground, background, mixed = {}, {}, {}
    for slide in slides:
        groups = {"fg": [], "no_fg": []}
        if details is None:
            mask_dir = root / "mask" / slide
            for path in sorted(mask_dir.rglob("*.png")):
                group = "fg" if (read_mask(path) == 1).any() else "no_fg"
                groups[group].append(path.relative_to(mask_dir))
        else:
            for group in groups:
                index = details / group / (slide + ".txt")
                if index.is_file():
                    groups[group] = names(index)

        for group, pool in (("fg", foreground), ("no_fg", background)):
            if groups[group]:
                pool[slide] = groups[group]
        mixed[slide] = groups["fg"] + groups["no_fg"]
        if not mixed[slide]:
            raise ValueError(f"No labeled patches indexed for slide {slide}")
    return foreground, background, mixed


def negative_pool(root, slides):
    pool = {}
    for slide in slides:
        directory = root / "img" / slide
        patches = [p.relative_to(directory) for p in sorted(directory.rglob("*.png"))]
        if patches:
            pool[slide] = patches
    missing = len(set(slides) - pool.keys())
    if missing:
        print(f"Negative slides with no PNGs in this data root: {missing}", flush=True)
    return pool


def augmentations(size, training):
    steps = []
    if training:
        steps.extend([
            A.RandomRotate90(), A.Flip(),
            A.OneOf([A.HueSaturationValue(hue_shift_limit=10),
                     A.RandomBrightnessContrast(), A.RGBShift()], p=1),
            A.OneOf([A.GaussNoise(), A.ISONoise(), A.MultiplicativeNoise()], p=1),
            A.OneOf([A.ChannelShuffle(), A.ToGray(), A.ToSepia()], p=1),
            A.CoarseDropout(min_holes=4, min_height=4, min_width=4, max_holes=30),
        ])
    return A.Compose(steps + [A.Resize(size, size)])


class PatchDataset(Dataset):
    def __init__(self, root, negative_root, pools, negative, samples, size, training):
        foreground, background, mixed = pools
        self.pools = (negative, background, mixed, foreground)
        self.slides = [tuple(pool) for pool in self.pools]
        for label, slides in zip(("negative", "no_fg", "mixed", "fg"), self.slides):
            if not slides:
                raise ValueError(f"Sampling requires a nonempty {label} pool in each split")
        self.weights = (0.15, 0.25, 0.20, 0.40) if training else (0.25, 0.25, 0.40, 0.10)
        self.root = root
        self.negative_root = negative_root
        self.samples = samples
        self.size = size
        self.training = training
        self.transform = augmentations(size, training)

    def __len__(self):
        return self.samples

    def __getitem__(self, _index):
        kind = random.choices(range(4), weights=self.weights)[0]
        root = self.negative_root if kind == 0 else self.root
        # Retry foreground sampling up to 100 times.
        for _ in range(101):
            slide = random.choice(self.slides[kind])
            patch = random.choice(self.pools[kind][slide])
            path = root / "img" / slide / patch
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Cannot read image {path}")
            mask = read_mask(root / "mask" / slide / patch)
            if image.shape[:2] != mask.shape:
                raise ValueError(f"Image and mask dimensions differ for {path}")
            if kind == 0:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                break
            height, width = mask.shape
            size = self.size
            if self.training and random.random() < 0.2:
                limit = min(height, width)
                size = random.randint(min(1024, limit), min(3072, limit))
            x = random.randint(0, max(0, width - size - 1))
            y = random.randint(0, max(0, height - size - 1))
            image = cv2.cvtColor(image[y:y + size, x:x + size], cv2.COLOR_BGR2RGB)
            mask = mask[y:y + size, x:x + size].copy()
            mask[(image > 220).all(axis=2) & (mask == 1)] = 2
            if kind != 3 or (mask == 1).sum() > 0.05 * size * size:
                break

        sample = self.transform(image=image, mask=mask)
        image = sample["image"].astype(np.float32)
        if image.max() > 1:
            image /= 255
        image -= (0.485, 0.456, 0.406)
        image /= (0.229, 0.224, 0.225)
        return np.ascontiguousarray(image.transpose(2, 0, 1)), sample["mask"].astype(np.int64)
