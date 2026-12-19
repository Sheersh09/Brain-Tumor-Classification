# Brain Tumor MRI Classification: reproducing a 2025 paper and auditing its benchmark

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-6_CNN_backbones-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8?logo=opencv&logoColor=white)
![Colab](https://img.shields.io/badge/Trained_on-Colab_T4_%28free%29-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

Classify a brain MRI slice as **glioma, meningioma, pituitary tumor or no tumor**. I reproduced a 2025 *Cancers* paper by fine-tuning six ImageNet CNNs, reached **98.1%** test accuracy (DenseNet121), and then checked whether that number holds up. **36.5% of the benchmark's test images turned out to be copies of training images**: the models score 98–100% on those copies and lower on the 833 clean images. Re-running the same code also reshuffled the model ranking, and Grad-CAM shows the models often don't look at the tumor. The project also checks calibration, and uses **Grad-CAM** to show where each model looks. Everything runs on a free Colab GPU.

<p align="center">
  <img src="docs/assets/hero.png" alt="Example MRI slices for the four classes" width="900">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Sheersh09/Brain-Tumor-Classification/blob/main/notebooks/train_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

**Highlights**
- **Reproduced the paper**: the five large CNNs reach 95.3–98.1% test accuracy (paper's best: 95.3% test / 98.7% "weighted average" for Xception).
- **Found train/test leakage in the benchmark**: **36.5%** of test images (478 / 1,311) are exact or near-exact copies of training images, including **90%** of the *no tumor* test set. On the deduplicated test set every model drops, by 0.8–2.0 points for the strong models and **15.6 points** for MobileNetV2.
- **Showed single-run rankings are noise**: three identical training runs gave three different "best" models. Accuracy moved by up to 2.3 points for the strong models.
- **Checked whether the models are right for the right reasons**: Grad-CAM shows correct predictions that ignore the tumor, and every model gets 100% on *no tumor*, even one that misses 70% of gliomas. That points to a dataset shortcut.
- **Documented reasoning**: every ambiguity in the paper and every design decision is written down ([assumptions](#paper-ambiguities-and-the-assumptions-taken), [docs/CONCEPTS.md](docs/CONCEPTS.md)).

> ⚠️ Research and learning project. **Not a medical device** and not for clinical use.

---

## How it works

```mermaid
flowchart LR
    A[Kaggle MRI dataset<br/>7,023 images] --> B[Leakage audit<br/>MD5 + perceptual hash]
    A --> C[Preprocess<br/>crop brain · resize 128² · 3 channels]
    C --> D[Fine-tune 6 CNNs<br/>ImageNet weights + new head]
    D --> E[Evaluate<br/>official vs deduplicated test set]
    B --> E
    E --> F[Calibration<br/>ECE · reliability]
    E --> G[Grad-CAM<br/>where the model looks]
```

1. **Leakage audit.** Every test image is hashed and compared with every training image: MD5 finds exact copies, a 256-bit perceptual hash finds near-copies (re-saved or brightened). Result: a list of the 833 test images with no copy in training.
2. **Preprocessing.** Blur → threshold → largest contour finds the brain, so the image is cropped to it and the black background is dropped. It's then resized to 128×128 and the gray channel copied into 3 channels, because ImageNet models expect RGB.
3. **Model.** A pretrained backbone (Xception, VGG16, ResNet50, InceptionV3, DenseNet121 or MobileNetV2) feeds the paper's head: Flatten → Dropout → Dense(128) → Dropout → Softmax(4). The whole network is fine-tuned for 5 epochs with Adam (lr 1e-4) and random brightness/contrast augmentation.
4. **Evaluation.** Each model is scored on the official test set *and* on the deduplicated one, with per-class precision/recall/F1, confusion matrices and ROC-AUC. The gap between the two scores shows how much of the accuracy comes from memorised duplicates.
5. **Trust checks.** Calibration (ECE) tests whether "95% confident" really means right 95% of the time. Grad-CAM highlights the regions that drove each prediction, which helps catch a model that's right for the wrong reason.

Why each step is done this way: [docs/CONCEPTS.md](docs/CONCEPTS.md).

---

## Results

Paper's setup: 128×128 input, 5 epochs, Adam lr 1e-4, full fine-tuning, trained on a free Colab T4. The numbers below come from the latest full run (all files in `results/` are from this run). Each model is scored on three subsets of the test set:

| Model | Official test<br/>(1,311 images) | **Deduplicated test**<br/>(833 images) | Leaked images only<br/>(478 images) | ROC-AUC | ECE | Avg. confidence<br/>when wrong |
|---|---|---|---|---|---|---|
| **DenseNet121** | **0.981** | **0.972** | 0.996 | 0.999 | 0.006 | 0.74 |
| Xception | 0.979 | 0.970 | 0.996 | 0.999 | 0.012 | 0.76 |
| VGG16 | 0.973 | 0.964 | 0.987 | 0.999 | 0.013 | 0.80 |
| InceptionV3 | 0.961 | 0.941 | 0.996 | 0.998 | 0.016 | 0.78 |
| ResNet50 | 0.953 | 0.935 | 0.983 | 0.997 | 0.029 | 0.79 |
| MobileNetV2 | 0.685 | 0.529 | 0.956 | 0.962 | 0.217 | 0.82 |

![Official vs deduplicated test accuracy](results/plots/model_comparison_bar.png)

Recall per class on the deduplicated test set:

| Model | Glioma | Meningioma | No tumor | Pituitary |
|---|---|---|---|---|
| DenseNet121 | 0.977 | 0.944 | 1.000 | 0.983 |
| Xception | 0.960 | 0.949 | 1.000 | 0.990 |
| VGG16 | 0.987 | 0.924 | 1.000 | 0.963 |
| InceptionV3 | 0.913 | 0.944 | 1.000 | 0.959 |
| ResNet50 | 0.933 | 0.868 | 1.000 | 0.973 |
| MobileNetV2 | 0.303 | 0.949 | 1.000 | 0.414 |

### What the numbers say

1. **Every model is worse on images it hasn't seen before.** The strong models lose 0.8–2.0 points on the deduplicated set, and MobileNetV2 loses 15.6. The orange bars are the honest ranking.
2. **The leaked images are nearly free points.** On the 478 duplicated test images, every large model scores 98–100%. MobileNetV2 scores 95.6% on them but only 52.9% on clean images, so it was largely memorising.
3. **"No tumor" is suspiciously easy.** Every model, including MobileNetV2, which misses 70% of gliomas, gets **100%** of the clean *no tumor* images right. (Only 41 of the 405 no-tumor test images are clean, so treat this with care.) Most of those images come from a different source and MRI sequence than the tumor images (see the hero image), so the models can likely tell them apart by *style* rather than pathology.
4. **Calibrated on average, overconfident when wrong.** ECE is low (≤ 0.029) for the five large models, but their mistakes still come with 74–80% average confidence. So raw softmax confidence can't be used on its own to flag cases for human review.

### Same code, three runs, three different winners

![Run-to-run variation](results/plots/run_to_run_variation.png)

| Model | Run 1 official | Run 2 official / clean | Run 3 official / clean |
|---|---|---|---|
| DenseNet121 | 0.973 | 0.958 / 0.945 | **0.981 / 0.972** |
| Xception | **0.982** | 0.963 / 0.941 | 0.979 / 0.970 |
| VGG16 | 0.974 | 0.967 / 0.950 | 0.973 / 0.964 |
| InceptionV3 | 0.964 | **0.983 / 0.974** | 0.961 / 0.941 |
| ResNet50 | 0.955 | 0.973 / 0.964 | 0.953 / 0.935 |
| MobileNetV2 | 0.841 | 0.771 / 0.677 | 0.685 / 0.529 |

The code and settings were identical in all three runs; only the random initialisation, data shuffling and GPU non-determinism changed. Yet each run crowned a different model: Xception, then InceptionV3, then DenseNet121. With 5 epochs and one run per model, **a 1–2 point gap between the large backbones isn't a real difference**. The defensible conclusion is "the five large backbones perform similarly (≈94–97% on clean images); MobileNetV2 is clearly worse and unstable". Proving a ranking would need several seeds per model and a comparison of the averages. Run 1 predates the deduplicated evaluation, so it has official scores only. (`results/tables/run_history.csv`)

---

## Key finding: train/test leakage in the benchmark

The 7,023-image release of the Kaggle dataset is merged from three public sources and split into folders without de-duplication. [`src/check_leakage.py`](src/check_leakage.py) compares every test image with every training image using MD5 hashes (exact copies) and 256-bit perceptual hashes (near copies, surviving re-compression and brightness changes):

| Class | Test images | With a copy in training | % |
|---|---|---|---|
| Glioma | 300 | 0 | 0.0% |
| Meningioma | 306 | 109 | 35.6% |
| **No tumor** | **405** | **364** | **89.9%** |
| Pituitary | 300 | 5 | 1.7% |
| **Total** | **1,311** | **478** (103 exact + 375 near) | **36.5%** |

![Leaked test images next to their training copies](results/leakage/leakage_examples.png)

**Why it matters:** a model can get a duplicated test image right by memorising it, without learning anything about tumors. The official test accuracy is therefore an upper bound on real-world performance.

**The threshold is conservative.** Many pairs just above it are neighbouring slices of the same patient. Those leak patient-specific appearance too, but only a patient-level split could remove them, and this dataset has no patient IDs. Details: [docs/CONCEPTS.md §9](docs/CONCEPTS.md#9-data-leakage--the-main-finding).

---

## Grad-CAM: is the model looking at the tumor?

![Grad-CAM for Xception](results/plots/xception_gradcam.png)

Xception, deduplicated test set. The top four rows are correct predictions; the bottom row shows mistakes (red titles). Bright = regions that pushed the model towards its prediction.

What it shows:
- **Some predictions use the lesion.** On the glioma examples and the pituitary cases, the heat sits on or right next to the abnormal region.
- **Others are right for unclear reasons.** On both correct meningioma examples, the heat is in the *centre of the brain* while the tumor sits at the edge. The answer was right, but the evidence wasn't the tumor.
- **"No tumor" predictions produce almost no heat.** Nothing in particular pushes the model towards that class; it seems to be recognised from the image as a whole. That fits the source-shortcut explanation above.
- **One "no tumor" test image contains a visible ring-shaped lesion** (row 3, second image), and the model says *no tumor* with 100% confidence. Either the dataset label is wrong, or the model ignores lesions on images that *look* like the no-tumor source. Both are worth knowing.
- **The mistakes often focus outside the brain**, e.g. the top of the skull in the first error.

**Caveat:** at 128×128 input, Xception's last feature map is only 4×4. Each heatmap is a 4×4 grid smoothed up to full size, so it shows a rough *region*, not an outline. Use it to sanity-check the model, not to locate tumors.

Calibration plots (`*_reliability.png`) and clean-set confusion matrices (`*_confusion_matrix_clean.png`) for every model are in `results/plots/`.

---

## Project structure

```
brain-tumor-classification/
├── src/
│   ├── config.py               # all paths and hyperparameters
│   ├── download_data.py        # fetch the dataset from Kaggle (not stored in git)
│   ├── check_leakage.py        # train/test duplicate audit -> results/leakage/
│   ├── data_preprocessing.py   # grayscale -> blur -> threshold -> brain crop -> resize
│   ├── check_preprocessing.py  # visual sanity check of the crop
│   ├── prepare_dataset.py      # preprocess everything once, cache as .npy
│   ├── dataset.py              # tf.data pipeline, augmentation, clean-test mask
│   ├── models.py               # backbone + paper's classification head
│   ├── train.py                # train + evaluate one backbone
│   ├── run_all_models.py       # all six backbones + comparison table/chart
│   ├── evaluate.py             # calibration, ROC-AUC, full vs deduplicated metrics
│   ├── gradcam.py              # Grad-CAM heatmaps
│   └── metrics_utils.py        # metrics, confusion matrices, ECE
├── notebooks/
│   └── train_colab.ipynb       # the whole pipeline on a free Colab GPU
├── results/
│   ├── leakage/                # duplicate audit outputs
│   ├── tables/                 # per-model reports, comparison CSV, predictions
│   └── plots/                  # confusion matrices, charts, Grad-CAM, reliability
├── docs/
│   └── CONCEPTS.md             # why every decision was made + interview questions
└── requirements.txt
```

Generated at runtime and not committed: `data/` (raw + processed images) and `saved_models/`.

---

## How to run

### Option A: Google Colab (recommended, no local GPU needed)

Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sheersh09/Brain-Tumor-Classification/blob/main/notebooks/train_colab.ipynb) (or open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab), select a **T4 GPU** runtime and run all cells. It downloads the data, runs the leakage audit, trains all six models, evaluates them, and gives you a `results.zip` to commit back. Takes about 30–45 minutes.

### Option B: local

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd src
python download_data.py            # paper's 7,023-image release -> data/raw/
python check_leakage.py            # -> results/leakage/
python check_preprocessing.py      # look at results/plots/preprocessing_sanity_check.png first
python prepare_dataset.py          # -> data/processed/*.npy
python train.py --backbone xception --debug   # 1-minute check that everything runs
python run_all_models.py --force   # train all six (GPU strongly recommended)
python evaluate.py                 # calibration + deduplicated metrics
python gradcam.py --backbone xception
```

Already have the images somewhere else? Set `BRAIN_MRI_RAW_DIR` to the folder that contains `Training/` and `Testing/` instead of downloading.

Expected counts — Training: glioma 1321, meningioma 1339, notumor 1595, pituitary 1457 (5,712). Testing: 300 / 306 / 405 / 300 (1,311). If you see 1,400 per training class, you have the newer release (`python download_data.py --v2`, and set `BRAIN_MRI_VERSION=v2`).

---

## Paper ambiguities and the assumptions taken

The paper's Methods section leaves several things open. Each is also commented at the line of code it affects.

1. **Binary mask or grayscale input?** The paper describes thresholding but says intensity carries the signal. **Assumption:** the threshold is used only to *find* the brain's bounding box; the original grayscale pixels are cropped and fed in (`use_binary_mask=True` gives the literal mask).
2. **Frozen or fine-tuned backbone?** Not stated. **Assumption:** fully fine-tuned. A frozen backbone is very unlikely to reach the reported ~97–99% training accuracy in 5 epochs.
3. **Augmenting the test set?** The text says augmentation was applied to both sets, which would make test accuracy random. **Assumption:** identical deterministic preprocessing on test; random brightness/contrast on train only.
4. **"Macro / weighted accuracy avg"** (Table 8). **Resolved:** reverse-engineered from Table 2 as the plain and size-weighted averages of *train and test* accuracy. Reproduced for comparison, but they mix in training accuracy, so test accuracy is reported as the main metric.
5. **Crop parameters** are not given. **Assumption:** the standard "crop brain contour" values (5×5 blur, threshold 45, 2 erode/dilate iterations).
6. **Dataset release.** The paper used the 7,023-image release (v1). Kaggle now serves a 7,200-image release with duplicates removed (v2). **Decision:** v1 for the reproduction. v2 is supported via `BRAIN_MRI_VERSION=v2`.

Because 1–3 are judgment calls, the aim is to reproduce the paper's *pattern* (Xception at the top, ResNet50 with a larger train/test gap, glioma/meningioma as the hardest classes) rather than its exact numbers.

---

## Limitations

- **Leakage:** official test scores are inflated (see above). Even the deduplicated set can't exclude same-patient slices without patient IDs.
- **Single-source evaluation:** no external test set from a different hospital or scanner, so robustness to new scanners is unknown.
- **Shortcut learning (observed, not just a risk):** every model scores 100% on clean *no tumor* images regardless of overall quality, and Grad-CAM finds no tumor-specific evidence for that class. Most *no tumor* images come from a different source than the tumor images, and you can see it: they're mostly bright FLAIR/T2-style scans, while the tumor classes are mostly dark contrast-enhanced T1 (compare the hero image). So the model can partly learn "which source" instead of "which pathology".
- **Preprocessing:** all backbones get `[0, 1]` inputs (the paper's choice) instead of each model's expected input range. This likely hurts MobileNetV2 most ([CONCEPTS §4](docs/CONCEPTS.md#4-the-six-backbones-and-what-makes-each-one-different)).
- **One run per model per configuration:** run-to-run variation (up to 2.3 points) is larger than most gaps between models.
- **No validation set,** following the paper. So no early stopping, and calibration can't be fixed without touching the test set.
- **Classification only:** it doesn't locate or measure the tumor.

## Next steps

Several seeds per model, reporting mean ± std. Patient-level splits on a dataset with patient IDs (Figshare / Cheng et al.). Segmentation of tumor location and size. Temperature-scaling calibration on a validation set. Per-backbone `preprocess_input`. An external test set.

---

## References

- Disci, Gurcan & Soylu (2025). *Advanced Brain Tumor Classification in MR Images Using Transfer Learning and Pre-Trained Deep CNN Models.* Cancers.
- Nickparvar, M. *Brain Tumor MRI Dataset.* Kaggle — https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- Guo et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
- Chollet (2017). *Xception: Deep Learning with Depthwise Separable Convolutions.* CVPR.
- He et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
