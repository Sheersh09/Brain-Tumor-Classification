<h1 align="center">Brain Tumor MRI Classification</h1>

<p align="center">
  <b>A CNN can reach 98% on this popular benchmark. This project asks whether that number means anything.</b>
</p>

<p align="center">
  <a href="https://github.com/Sheersh09/Brain-Tumor-Classification/actions/workflows/tests.yml"><img src="https://github.com/Sheersh09/Brain-Tumor-Classification/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow 2">
  <img src="https://img.shields.io/badge/Trained_on-Colab_T4-F9AB00?logo=googlecolab&logoColor=white" alt="Trained on Colab T4">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#key-findings">Findings</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="docs/CONCEPTS.md"><b>Study guide</b></a>
</p>

<p align="center">
  <img src="docs/assets/hero.png" alt="One MRI slice from each class: glioma, meningioma, no tumor, pituitary tumor" width="860">
</p>

**This was my CWS (coursework) project for the Computer Vision course.** The task was a paper reproduction: I rebuilt the experiments of a [2025 *Cancers* paper](https://doi.org/10.3390/cancers17010121) that fine-tunes six ImageNet CNNs to sort brain MRI slices into **glioma, meningioma, pituitary tumor** or **no tumor**. I then went beyond the reproduction and tested the benchmark and my own results for leaked data, shortcuts, random luck and bugs.

> **Not a medical device.** This is a learning project and must not be used for diagnosis.

## Key findings

| | Finding | Evidence |
|---|---|---|
| 🔍 | **The test set leaks.** 478 of 1,311 test images (36.5%) have a copy in the training set. | [`check_leakage.py`](src/check_leakage.py) |
| 🎭 | **You don't need to see the brain.** Checking whether the file is 512×512 separates tumor from no tumor with **93%** balanced accuracy. | [`shortcut_test.py`](src/shortcut_test.py) |
| 🐛 | **The "worst" model was fine.** MobileNetV2 scored 68–84% against the paper's 94.5%. The cause was stale BatchNorm averages: refreshing them takes the same weights from **76% to 97%**, with no retraining. | [`diagnose_mobilenet.py`](src/diagnose_mobilenet.py) |
| 🎲 | **There is no "best" model.** Three runs with the same settings gave three different winners. | [Results](#three-runs-three-winners) |
| ⚖️ | **The leak inflates every model.** Trained without the copied images, the five large CNNs lose **1.6–6.8 points** on the official test set. On images that never had a copy, their average doesn't change. | [Results](#the-leak-and-what-it-does) |

![Two charts: blind baselines that never see anatomy, and MobileNetV2 before and after refreshing BatchNorm](docs/assets/findings.png)

**Bottom line:** the models are good at this *dataset*. Whether they are good at recognising *tumors* can't be answered with it, because tumor and healthy images came from different places.

## Results

Paper's setup: 128×128 input, 5 epochs, Adam at 1e-4, full fine-tuning, trained on a free Colab T4. The last two columns show the same models trained **without** the leaked copies: the more honest number.

| Model | Paper, test | **Ours, paper's setup** | 95% CI | **Ours, copies removed**¹ | 95% CI |
|---|---|---|---|---|---|
| DenseNet121 | 92.9% | **98.1%** | 97.3–98.8 | **94.7%** | 93.4–95.9 |
| Xception | 95.3% | **97.9%** | 97.1–98.6 | **92.6%** | 91.2–94.0 |
| VGG16 | 95.0% | **97.3%** | 96.3–98.1 | **90.5%** | 88.9–92.0 |
| InceptionV3 | 94.5% | **96.1%** | 95.0–97.1 | **93.2%** | 91.8–94.5 |
| ResNet50 | 90.6% | **95.3%** | 94.1–96.4 | **93.7%** | 92.4–94.9 |
| MobileNetV2 | 94.5% | **68.5%**² | 66.0–71.0 | **92.9%** | 91.5–94.2 |

<sub>All columns use the official 1,311-image test set. ¹ Trained without the 812 images that have a copy in the test set, with each model's own input scaling and refreshed BatchNorm averages. One run per model. ² Stale BatchNorm averages. Refreshing them alone gives 96.8% ± 0.6 (3 runs, copies still in training).</sub>

The paper highlights 98.73% for Xception, but that figure averages training and test accuracy. The table uses its test accuracy.

<details>
<summary><b>Recall per class (paper's setup), on test images without a training copy</b></summary>

| Model | Glioma | Meningioma | No tumor (41 images) | Pituitary |
|---|---|---|---|---|
| DenseNet121 | 97.7% | 94.4% | 100% | 98.3% |
| Xception | 96.0% | 94.9% | 100% | 99.0% |
| VGG16 | 98.7% | 92.4% | 100% | 96.3% |
| InceptionV3 | 91.3% | 94.4% | 100% | 95.9% |
| ResNet50 | 93.3% | 86.8% | 100% | 97.3% |
| MobileNetV2, as trained | 30.3% | 94.9% | 100% | 41.4% |

</details>

### The leak and what it does

| Class | Test images | With a copy in training |
|---|---|---|
| Glioma | 300 | 0% |
| Meningioma | 306 | 36% |
| **No tumor** | 405 | **90%** |
| Pituitary | 300 | 2% |

![Test images above their matching training images](results/leakage/leakage_examples.png)

I retrained all six models without the 812 training images that have a copy in the test set. The five large ones:

![Accuracy in the paper's setup and with the copies removed](results/plots/improved_setup.png)

Every model drops on the official test set, by 4.0 points on average. On images that never had a copy, some go up and some down, and the average change is zero. These runs also include the input and BatchNorm fixes, so for a controlled test I changed *only* the copies on MobileNetV2, with and without the 812 training images that have a copy in the test set (3 seeds each, dots are single runs):

![Accuracy with and without the leaked copies in training](results/plots/leakage_effect.png)

Images that never had a copy are unaffected; the others drop sharply. One caveat: nearly all leaked meningiomas come from one image source, so removing them also leaves the model with few examples of that source.

### Three runs, three winners

![Test accuracy of each model in three runs with the same settings](results/plots/run_to_run_variation.png)

The seed was fixed, but GPU rounding and parallel augmentation still make each run different. The spread within a model (up to 2.3 points for the large ones) is as big as the gaps between models, so **I don't claim a ranking** for the five large CNNs.

### Where the model looks

<details>
<summary><b>Grad-CAM heatmaps for Xception</b> (open)</summary>

![Grad-CAM heatmaps for Xception](results/plots/xception_gradcam.png)

Some heatmaps overlap the lesion, but many miss it, even when the answer is right. One image labelled *no tumor* shows what looks like a ring-shaped lesion, so its label may be wrong. The model calls it *no tumor* with 100% confidence and its heat is elsewhere.

The heat is often in the middle of the image whatever the class, so these maps are weak evidence that the model looks at tumors. They are also coarse, just 4×4 cells enlarged. DenseNet121 trained without the copies shows [the same pattern](results/plots/densenet121_improved_gradcam.png).

</details>

## How it works

```mermaid
flowchart LR
    A[7,023 MRI slices] --> B[Crop brain,<br/>resize to 128×128]
    B --> C[Fine-tune<br/>6 ImageNet CNNs]
    C --> D[Test accuracy]
    A --> E[Leakage audit]
    A --> F[Shortcut test]
    D --> G{Can we<br/>trust it?}
    E --> G
    F --> G
    C --> H[Repeat runs,<br/>calibration, Grad-CAM] --> G
```

## Quick start

**On Colab, no local GPU needed.** Choose a T4 GPU runtime, then *Run all*. Results are saved to your Google Drive.

| Notebook | What it does | |
|---|---|---|
| `train_colab.ipynb` | Reproduces the paper's setup and all checks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sheersh09/Brain-Tumor-Classification/blob/main/notebooks/train_colab.ipynb) |
| `improved_colab.ipynb` | Trains without the leaked copies, with the fixes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sheersh09/Brain-Tumor-Classification/blob/main/notebooks/improved_colab.ipynb) |

**Locally:**

```bash
git clone --depth 1 https://github.com/Sheersh09/Brain-Tumor-Classification.git
cd Brain-Tumor-Classification
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd src
python download_data.py        # dataset from Kaggle -> data/raw/
python check_leakage.py        # find train/test copies
python prepare_dataset.py      # crop, resize, cache
python shortcut_test.py        # blind baselines, CPU
python significance.py         # confidence intervals from the saved predictions, CPU

python train.py --backbone densenet121                 # paper's setup (GPU recommended)
python train.py --backbone densenet121 --tag improved \
    --input-mode native --recalibrate-bn --drop-leaked-train   # with this project's fixes
```

Run the tests with `pip install -r requirements-dev.txt && pytest`.

<details>
<summary><b>Project structure</b></summary>

```
├── src/
│   ├── config.py                paths and hyperparameters
│   ├── download_data.py         fetch the dataset from Kaggle
│   ├── data_preprocessing.py    brain crop and resize
│   ├── check_preprocessing.py   visual check of the crop
│   ├── prepare_dataset.py       preprocess once and cache
│   ├── dataset.py               input pipeline, augmentation, leak filters
│   ├── models.py                six backbones, input scaling, BatchNorm recalibration
│   ├── train.py                 train and evaluate one model
│   ├── run_all_models.py        all six models, comparison chart
│   ├── evaluate.py              calibration, ROC-AUC, per-class recall
│   ├── gradcam.py               heatmaps
│   ├── metrics_utils.py         shared metrics
│   ├── check_leakage.py         train/test copy audit
│   ├── shortcut_test.py         baselines that can't see anatomy
│   ├── significance.py          confidence intervals, McNemar, class-mix adjustment
│   ├── diagnose_mobilenet.py    why MobileNetV2 failed
│   ├── leakage_ablation.py      retraining without the leaked copies
│   └── plot_findings.py         README charts
├── notebooks/                   Colab notebooks
├── docs/CONCEPTS.md             study guide
├── results/                     tables, plots, leakage audit
└── tests/                       run on every push
```

</details>

<details>
<summary><b>Choices made where the paper is unclear</b></summary>

1. **Mask or grayscale input?** The paper describes thresholding the image. I use the threshold only to find the brain, then crop the original grayscale image, since a black-and-white mask would lose the intensity information.
2. **Frozen or trainable backbone?** Not stated. I fine-tune everything; a frozen backbone is unlikely to reach the paper's training accuracy in 5 epochs.
3. **Augmenting the test set?** The paper says yes, which would make the score random. I augment training data only.
4. **"Weighted accuracy"?** The paper's values match an average of training and test accuracy, weighted by set size. I report test accuracy.
5. **Crop settings?** Not given. I use common values: 5×5 blur, threshold 45, two rounds of erosion and dilation.
6. **Dataset version?** The paper's 7,023 images are Kaggle version 1, which the download script pins. `--v2` gets the newer release.

</details>

## Limitations

- **Image source gives away the label.** This can't be fixed without tumor and healthy scans from the same scanners.
- **No patient IDs**, so slices from one patient may be in both training and test sets.
- **No external test set**, so performance at another hospital is unknown.
- **No validation set**, following the paper, so no early stopping or calibration fix.
- **One run per model with the copies removed.** The direction is the same for all five large models, but single numbers can shift by a point or two.
- **Classification only.** It doesn't locate or measure tumors.

**Next:** tumor segmentation with a U-Net on the Figshare dataset (Cheng et al.), which has patient IDs and tumor masks.

## Learn from this project

[**docs/CONCEPTS.md**](docs/CONCEPTS.md) is a study guide built on this project: how CNNs work, how the six architectures differ, every problem that came up and how it was handled, what is still open, and interview questions with answers.

## References

- Disci, R., Gurcan, F., & Soylu, A. (2025). [Advanced Brain Tumor Classification in MR Images Using Transfer Learning and Pre-Trained Deep CNN Models](https://doi.org/10.3390/cancers17010121). *Cancers*, 17(1), 121.
- Nickparvar, M. [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Kaggle.
- Selvaraju et al. [Grad-CAM](https://arxiv.org/abs/1610.02391) · Guo et al. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) · Wu & Johnson [Rethinking "Batch" in BatchNorm](https://arxiv.org/abs/2105.07576)

## License

Code is under the [MIT License](LICENSE). The dataset has its own terms on Kaggle.
