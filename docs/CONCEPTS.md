# Concepts behind this project

Every technical choice in the repo, with the reason behind it. Read this before an interview about the project. The questions at the end are the ones you should be able to answer without notes.

---

## 1. The task

Input: one 2D MRI slice. Output: one of four classes — `glioma`, `meningioma`, `pituitary`, `notumor`.

That's **image classification**: one label for the whole image. It says nothing about *where* the tumor is. Locating it would be **detection** (a bounding box) or **segmentation** (a pixel mask), which are different tasks with different models and labels. Section 11 comes back to this.

---

## 2. What a CNN does

A **convolution** slides a small filter (e.g. 3×3) across the image and computes a weighted sum at each position. Each filter becomes a pattern detector, and its output is a **feature map**: "how strongly does this pattern appear here?"

Stacking layers builds a hierarchy:
- early layers detect edges and intensity changes,
- middle layers detect textures and simple shapes,
- deep layers detect object-level structure (for MRI: masses, ventricles, the pituitary region).

Each layer sees a larger region of the original image than the one before. That region is its **receptive field**. **Pooling or strided convolutions** shrink the spatial size as depth grows: at 128×128 input, Xception's last feature map is 4×4×2048. That's 2,048 detectors, each laid over a coarse 4×4 grid.

**Why convolutions rather than a plain dense network?** A filter reuses the same weights at every position (*weight sharing*). That means far fewer parameters, and a pattern is recognised wherever it appears (*translation equivariance*). A tumor in the left hemisphere and one in the right should trigger the same detector.

---

## 3. Transfer learning (why we start from ImageNet)

Training a deep CNN from scratch needs millions of labelled images, and we have 5,712. **Transfer learning** starts from a network already trained on ImageNet (1.2M everyday photos) and adapts it.

Why do features learned from cats and cars help with brain MRI? The early and middle layers learn *generic* visual primitives (edges, blobs, textures) that are useful for almost any image. Only the deepest layers are specific to ImageNet's classes.

Two ways to adapt:
| | Frozen backbone | Full fine-tuning (this repo) |
|---|---|---|
| What trains | only the new head | backbone + head |
| Data needed | less | more |
| Risk | underfitting if the domain differs a lot | overfitting, or wrecking the pretrained weights |
| Typical LR | 1e-3 | **small, 1e-4**, so pretrained weights move gently |

MRI is far from ImageNet (grayscale, medical texture), so fine-tuning everything usually wins. The paper's 5-epoch / ~99% training accuracy also implies the backbone was trainable (README ambiguity #2).

**Grayscale → 3 channels:** ImageNet models expect RGB input. We copy the single gray channel three times. No colour information is invented; it just matches the expected input shape.

---

## 4. The six backbones and what makes each one different

| Model | Key idea | Why it was a big deal |
|---|---|---|
| **VGG16** (2014) | Just stacks of 3×3 convs | Showed depth matters; simple but heavy (~138M params with its original head) |
| **InceptionV3** (2015) | Parallel 1×1, 3×3, 5×5 branches per block | Looks at several scales at once; 1×1 convs cut compute |
| **ResNet50** (2015) | **Skip connections**: output = F(x) + x | Fixed the *vanishing gradient* problem; made 50–150+ layers trainable |
| **Xception** (2017) | **Depthwise separable convolutions** | Splits "spatial filtering" and "channel mixing" into two cheap steps; Inception taken to the extreme |
| **MobileNetV2** (2018) | Depthwise separable + inverted residuals | Built for phones: very few FLOPs |
| **DenseNet121** (2017) | Each layer receives *all* earlier layers' outputs | Feature reuse, strong gradients, few parameters |

**Depthwise separable convolution** (the core of Xception and MobileNet): a normal 3×3 conv with 256 in and 256 out channels has 3·3·256·256 ≈ 590k weights. A separable conv does a 3×3 filter *per channel* (3·3·256 = 2.3k), then a 1×1 conv to mix channels (256·256 = 65k). That's ~9× fewer weights for similar expressive power.

**Skip connections:** in a very deep network, the gradient signal shrinks as it's multiplied back through many layers. With `F(x) + x`, the gradient always has a direct path back through the `+ x`, so early layers keep learning.

### Reading our results through these ideas
- **Three identical runs crowned three different models:** Xception (run 1), InceptionV3 (run 2) and DenseNet121 (run 3). The large backbones' accuracy moved by up to 2.3 points between runs, more than the gaps between them. Each run randomly initialises the new head, shuffles the data differently, and uses GPU kernels that aren't bit-for-bit deterministic. With only 5 epochs, those small differences don't average out. The defensible conclusion is "the five large backbones perform similarly (≈94–97% on clean images); MobileNetV2 is clearly worse", not "model X is best". Proving a ranking needs several seeds per model and a comparison of the means (± standard deviation).
- **MobileNetV2 was clearly worst and the most unstable** (84.1% → 77.1% → 68.5% official across runs; 52.9% clean in run 3). It also dropped the most on clean images, because a weak model leans harder on memorised duplicates. One likely contributor: every model here gets pixels scaled to `[0, 1]` (the paper's preprocessing). But Keras' pretrained models each expect a specific input range: Xception, InceptionV3 and MobileNetV2 expect `[-1, 1]`; ResNet50 and VGG16 expect ImageNet-mean-subtracted BGR; DenseNet expects mean/std-normalised input. A mismatch shifts every activation away from what the pretrained weights were tuned for, and larger models absorb that during fine-tuning more easily than a tiny one. MobileNetV2 also faces tough conditions at 128×128 with batch size 20 and only 5 epochs. Testing this hypothesis means re-running with each model's own `preprocess_input`, which is a good next experiment.

---

## 5. The classification head

```
backbone (4×4×C feature map) → Flatten → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.2) → Dense(4, softmax)
```
- **Flatten** turns the 4×4×C map into one long vector (32,768 values for Xception). **Global Average Pooling** (averaging each map to one number) is the more common modern choice: it has fewer parameters and less overfitting. The paper used Flatten, so the reproduction does too.
- **Dropout** randomly zeroes units during training, so the network can't rely on any single feature. This regularises against overfitting. It is turned off at inference.
- **ReLU** = max(0, x): a simple non-linearity. Without non-linearities, stacked layers would collapse into one linear function.
- **Softmax** turns 4 raw scores into probabilities that sum to 1.
- **Loss = sparse categorical cross-entropy** = −log(probability assigned to the true class). It punishes confident wrong answers heavily. "Sparse" means labels are integers (0–3), not one-hot vectors.

---

## 6. Preprocessing and augmentation

1. **Brain crop** (blur → threshold → largest contour → bounding box). This removes black background, so the network's limited 128×128 pixels go to brain tissue. It also removes one source of shortcuts: image borders and padding that differ between data sources.
2. **Resize to 128×128.** This trades detail for speed. Small tumors lose pixels; 224 or 256 would likely help.
3. **Normalise to [0, 1]** (÷255). Neural nets train poorly when input values are large and uneven.
4. **Augmentation (train only):** random brightness/contrast ±20%. It simulates scanner differences so the model doesn't latch onto one exact intensity profile. **Never augment the test set randomly**: test accuracy must be deterministic and comparable (README ambiguity #3).

**Why cache preprocessing to `.npy`?** The crop is CPU work. Doing it once instead of every epoch keeps the GPU busy instead of waiting on OpenCV.

---

## 7. Training details

- **Adam** optimiser: gradient descent with per-weight adaptive step sizes. It's a good default and needs little tuning.
- **Learning rate 1e-4:** small on purpose, so fine-tuning doesn't destroy pretrained features.
- **BatchNorm** normalises activations using the current batch's statistics during training, and stored running averages at inference. That's why models must be evaluated in inference mode. Keras handles this when you call `evaluate`/`predict`.
- **Seeds** (`SEED = 42`) make runs repeatable. GPU kernels can still add small run-to-run noise, which is why one run's 0.3% difference between models isn't meaningful.
- Train accuracy is measured on a **non-augmented** copy of the training set. Otherwise it would mix in augmentation noise and wouldn't be comparable to test accuracy.

---

## 8. Evaluation: why accuracy isn't enough

- **Confusion matrix:** rows = true class, columns = predicted class. It shows *which* mistakes happen (e.g. glioma predicted as meningioma), not just how many.
- **Precision** = of the images predicted "glioma", how many really are glioma. **Recall (sensitivity)** = of the real gliomas, how many we caught. In medicine, recall on tumor classes usually matters most: a missed tumor costs more than a false alarm.
- **F1** = harmonic mean of precision and recall.
- **Macro average** = plain average over classes (each class counts equally). **Weighted average** = weighted by class size.
- **ROC-AUC:** the probability that a random positive example is ranked above a random negative one. 1.0 = perfect ranking, 0.5 = random. It is independent of the decision threshold.

**About the paper's "macro / weighted accuracy avg":** the README (ambiguity #4) shows these are averages of *training and test* accuracy. Training accuracy measures memorisation, not generalisation, so mixing it into a headline number inflates it. This repo reproduces the paper's figures for comparison, but **test accuracy is the number that matters.**

---

## 9. Data leakage — the main finding

**Leakage:** information from the test set reaches the model during training, so test scores overstate real-world performance.

`src/check_leakage.py` compares every test image with every training image:
- **Exact duplicates:** identical file bytes (MD5 hash).
- **Near duplicates:** visually identical after brightness changes or re-compression, found with a **perceptual hash (dHash)**. The image is shrunk to a 17×16 grid and each pixel is compared with its right-hand neighbour, giving 256 bits. Re-saving or brightening barely changes the bits. On this dataset, the closest training match for most test images differs in 25–60 bits. A separate cluster sits at 0–10 bits, and manual inspection showed those pairs are the same picture. The threshold (10) sits at the low edge of the gap between the two clusters.

Result on the paper's release: **478 of 1,311 test images (36.5%) have a copy in the training set.** For the `notumor` class it's **364 of 405 (90%)**. A model can get those right by recognising an image it has already seen.

The fix: `train.py` and `evaluate.py` report accuracy on the **833 clean test images** alongside the official score. The gap is how much the headline number depends on memorisation.

**This check is deliberately conservative.** Visually, many images between 11 and 20 bits apart are *neighbouring slices of the same patient*. Those aren't duplicates, but they still leak patient-specific appearance. The proper fix is a **patient-level split**, which needs patient IDs this dataset doesn't provide. That is the main reason real medical-imaging work uses datasets with patient metadata (e.g. Figshare/Cheng et al., BraTS).

---

## 10. Calibration — can you trust the confidence?

A model that says "95% sure" should be right about 95% of the time. Modern deep networks are usually **overconfident** (Guo et al., 2017), because cross-entropy keeps pushing probabilities towards 1 even after the answer is already correct.

**Expected Calibration Error (ECE):** group predictions into confidence bins, compare each bin's average confidence with its actual accuracy, and take a weighted average of the gaps. 0 = perfectly calibrated. The **reliability diagram** (`*_reliability.png`) plots it: bars below the diagonal mean overconfident.

`evaluate.py` also reports **mean confidence when wrong**. If wrong answers come out at 97% confidence, the probabilities can't be used to flag uncertain cases for review.

**The fix (not applied here, on purpose):** *temperature scaling* divides the logits by a learned T > 1 before the softmax. T has to be fitted on a **validation set**. The paper's setup only has train and test, and fitting anything on the test set is another form of leakage.

---

## 11. Grad-CAM — where did the model look?

1. Run the image forward and keep the last conv layer's feature maps (e.g. 4×4×2048).
2. Compute the gradient of the predicted class score with respect to each map.
3. Average each map's gradient over space to get one importance weight per map.
4. Heatmap = ReLU(Σ weight × map), upsampled to 128×128 and overlaid on the image.

**Why it matters:** a model can be accurate for the wrong reasons (skull shape, borders, scanner artefacts). If the heat sits on the lesion, that's evidence of real learning. If it sits on the background, the accuracy can't be trusted.

**Limits:** the map is coarse (4×4 upsampled), so it shows a *region*, not a precise outline. It explains the classifier's decision; it is **not** a segmentation of the tumor.

---

## 12. What a production version would change

| This reproduction | Production-grade |
|---|---|
| Image-level train/test split from the dataset folders | **Patient-level** train / validation / test split |
| No validation set | Validation set for early stopping, thresholds, temperature scaling |
| One test set from the same sources | Plus an **external** test set from a different hospital or scanner |
| Classification only | Segmentation (U-Net) for location and size, then classification |
| Raw softmax confidence | Calibrated confidence + "uncertain → human review" |
| Same preprocessing for every backbone | Each backbone's own `preprocess_input` |

---

## 13. Questions you should be able to answer

1. Why transfer learning instead of training from scratch? Why does ImageNet help with MRI?
2. Frozen backbone vs fine-tuning: when would you choose each? Why is the learning rate small?
3. What problem do ResNet's skip connections solve? What makes Xception cheaper than a normal CNN?
4. Why copy the grayscale channel three times?
5. Why augment only the training set?
6. Your model got 98% test accuracy. Why shouldn't anyone trust that number yet? (Leakage, single source, no patient split, one run per model.)
7b. Xception was best in one run and fourth in the next, with the same settings. Why, and what would you do to compare models fairly?
7. How did you find the duplicates? Why a perceptual hash rather than MD5 alone? How did you choose the threshold?
8. What's the difference between precision and recall? Which matters more for tumor screening, and why?
9. What does ECE measure? How would you fix an overconfident model, and what data would you fit the fix on?
10. How does Grad-CAM work, and what can't it tell you?
11. Why is the paper's "weighted accuracy avg" misleading?
12. Classification vs detection vs segmentation: which would a radiologist find most useful, and why?
