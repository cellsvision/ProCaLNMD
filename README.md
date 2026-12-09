# Prostate lymph-node metastasis segmentation

This repository contains only the PyTorch training and inference code for segmenting metastatic prostate carcinoma in lymph nodes using DeepLabV3+ with a RegNetY-040 encoder.

## 1. Install the dependencies

Use Python 3.7 or 3.8 with PyTorch 1.10.1 and torchvision 0.11.2. Install the project dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

## 2. Prepare the images and masks

Export annotated regions from your whole-slide images (WSIs) as RGB PNGs at **20× (~0.5 µm/pixel)**. Save one matching **8-bit grayscale PNG** mask per image at the same dimensions and coordinates. Use **0** for background, **1** for carcinoma, and **2** for ignored pixels.

Both the training and validation splits need labeled regions with carcinoma, labeled regions without carcinoma, and extra negative patches. Organize your image and mask pairs under matching `img/` and `mask/` paths as shown below. Use an all-zero mask only when every pixel in the patch is background.

```text
data/
  labeled/
    img/A/tumor.png
    img/A/background.png
    img/B/tumor.png
    img/B/background.png
    mask/A/tumor.png
    mask/A/background.png
    mask/B/tumor.png
    mask/B/background.png
  negative/
    img/C/patch.png
    img/D/patch.png
    mask/C/patch.png
    mask/D/patch.png
  train.txt
  val.txt
  train_negative.txt
  val_negative.txt
```

## 3. Write the slide lists

Split by patient. Use UTF-8 lists with one slide directory name per line and no header.

| File | Slides | Example entry |
| --- | --- | --- |
| `train.txt` | Labeled training slides | `A` |
| `val.txt` | Labeled validation slides | `B` |
| `train_negative.txt` | Extra negative training slides | `C` |
| `val_negative.txt` | Extra negative validation slides | `D` |

## 4. Configure and start training

```bash
cp config.example.json config.local.json
```

Edit `config.local.json`. The example paths match the layout above. For a different layout, set `labeled_root`, `negative_root`, and the four `*_slides` paths. Relative paths are resolved from the directory containing the config file.

| Setting | Example value | Usage |
| --- | --- | --- |
| `output_dir` | `runs/prostate` | New or empty directory for the run. |
| `crop_size`, `batch_size` | 2048, 6 | Square crop size in pixels (multiple of 16) and total patches per batch (at least 2). |
| `epochs`, `train_samples`, `val_samples` | 100, 1200, 120 | Epoch count and number of random patches sampled per epoch for training and validation. |
| `focal_alpha` | 0.75 | Focal loss alpha weight. |
| `workers` | 0 | Number of data-loading workers. |
| `imagenet` | `true` | timm downloads ImageNet-pretrained encoder weights on first use. Set to `false` for random initialization. |
| `initial_weights` | — | Optional model checkpoint. Overrides `imagenet` when set. |
| `details_dir` | — | Optional directory containing `fg/<slide>.txt` and/or `no_fg/<slide>.txt`. Each line is a patch path relative to its slide directory. Leave unset to index masks automatically. |

```bash
bash run_train.sh
```

To use a different configuration, run `bash run_train.sh experiment.json`.

## 5. Training outputs

| File in `output_dir` | Contents |
| --- | --- |
| `config.json` | Configuration used for the run. |
| `metrics.csv` | Per-epoch loss and per-class IoU. `train_monitor` samples training slides and `val` samples validation slides. |
| `best.pth` | Checkpoint with the highest `val_mean_iou`, the mean of background and carcinoma IoU on validation patches. |
| `last.pth` | Checkpoint from the latest epoch. |

For custom Python inference, `load_weights(model, path)` in `model.py` handles the `module.` prefix in saved checkpoints.

## 6. Run inference on one patch

Crop a **2048 × 2048** RGB patch from your WSI at **20× (0.5 µm/pixel)** and save it as a PNG. For both inference scripts, pass the checkpoint from your training run as `--weights`.

```bash
python infer.py --weights runs/prostate/best.pth --image patch.png --output patch_prob.png
```

Both inference scripts write an 8-bit grayscale PNG with pixel values equal to `round(255 × carcinoma probability)`.

## 7. Run inference on a whole slide

Install OpenSlide for WSI inference (Ubuntu, Python 3.8).

```bash
sudo apt-get install libopenslide-dev build-essential python3.8-dev
python -m pip install openslide-python==1.1.1
```

```bash
python infer_wsi.py --weights runs/prostate/best.pth --slide slide.svs --output slide_prob.png
```

The script reads 2048 × 2048 patches at 20× (0.5 µm/pixel) and averages probabilities where patches overlap. Output width and height are downsampled 10× by default (use `--downsample 1` for full size). If slide MPP metadata is missing, pass its level-0 (full-resolution) MPP in µm/pixel via `--mpp`.

## Training settings

Training uses RAdam with weight decay `1e-4`. Each 20-epoch learning rate cycle begins with five epochs of linear warmup from `1e-5` to `1e-4`, followed by cosine decay. GPU training uses mixed precision.

| Sampling pool | Training | Monitoring and validation |
| --- | ---: | ---: |
| Extra negative patches | 15% | 25% |
| Labeled regions without carcinoma | 25% | 25% |
| All labeled regions | 20% | 40% |
| Labeled regions containing carcinoma | 40% | 10% |

Each labeled training crop attempt has a 20% chance of using a random square size between 1024 and 3072 pixels (up to the shorter image side) before resizing to `crop_size`. When sampling from the carcinoma-containing pool, the loader retries up to 100 times for carcinoma coverage above 5% of the target crop area, then uses the last crop.

Training uses geometric and color augmentation. The loss combines 0.1 × focal Tversky + 0.9 × focal loss.

## Third-party notices

The decoder is adapted from segmentation_models.pytorch and retains its BSD notice. The RAdam optimizer is adapted from Liyuan Liu's implementation. License texts are included in `licenses/`.
