# Concepts: CNNs, what went wrong in this project, and what it teaches

This is the study guide for the project. After reading it you should be able to explain how the CNNs work, what makes each one different, which problems came up, how each was handled, and what is still unsolved.

**Short on time?** Read [Part 0](#part-0--the-project-in-60-seconds), [Part 3](#part-3--problems-we-hit-and-how-we-tackled-them) and [Part 6](#part-6--interview-preparation).

| Part | What's in it |
|---|---|
| [0](#part-0--the-project-in-60-seconds) | The project in 60 seconds |
| [1](#part-1--cnn-fundamentals) | CNN fundamentals: convolution, receptive field, pooling, BatchNorm, training |
| [2](#part-2--the-six-architectures-and-how-they-differ) | The six architectures and how they differ |
| [3](#part-3--problems-we-hit-and-how-we-tackled-them) | **Problems we hit and how we tackled them** |
| [4](#part-4--evaluating-a-classifier-properly) | Evaluating a classifier properly |
| [5](#part-5--what-is-still-unsolved) | What is still unsolved |
| [6](#part-6--interview-preparation) | Interview questions with model answers |
| [7](#part-7--glossary) | Glossary |

---

## Part 0 — The project in 60 seconds

> I reproduced a 2025 paper that fine-tunes six ImageNet CNNs to classify brain MRI slices into glioma, meningioma, pituitary tumor or no tumor. Five of my six models matched or beat the paper, with a best of 98.1%. Then I asked whether that number can be trusted. I found that 36% of the test images have a copy in the training set, and that you can separate tumor from no-tumor images with 93% balanced accuracy just by checking the **file's size**, without looking at the brain at all. The sixth model, MobileNetV2, failed badly, and I traced that to stale BatchNorm statistics: fixing them took the same weights from 76% to 97%. When I retrained without the leaked copies, all five large models lost accuracy on the official test set, 4 points on average, but not on images that never had a copy. My conclusion is that the benchmark is easy for the wrong reasons, and a high score on it says little about clinical use.

That is the honest pitch: the skill on show is **testing a result**, not getting a high number.

**The task.** Input: one 2D MRI slice. Output: one of four labels. This is *classification* (what is in the image?). *Detection* draws a box around the tumor and *segmentation* marks its exact pixels. Both need labels this dataset doesn't have.

---

## Part 1 — CNN fundamentals

### 1.1 Convolution

A **filter** (also called a kernel) is a small grid of learned weights, usually 3×3. It slides across the image, and at each position computes a weighted sum of the pixels under it. The output grid is a **feature map**: "how strongly does my pattern appear here?" A layer has many filters, so it produces many maps, called **channels**.

Two formulas worth knowing by heart:

```
output size  = floor((input + 2·padding − kernel) / stride) + 1
parameters   = (kernel_h · kernel_w · channels_in + 1) · channels_out
```

*Example:* a 3×3 convolution from 64 to 128 channels has (3·3·64 + 1)·128 = **73,856** parameters, whatever the image size.

**Why not a plain dense network?** Connecting a 128×128×3 image to just 128 neurons already takes 6.3 million weights, and the network would have to relearn each pattern at each location. Convolution builds in two useful assumptions:
- **Local connectivity:** nearby pixels belong together.
- **Weight sharing:** a pattern is worth detecting anywhere, so one filter is reused everywhere. Shift the input and the feature map shifts with it (*translation equivariance*). Pooling then adds some *invariance*, meaning small shifts stop mattering.

### 1.2 Hierarchy and receptive field

Early layers respond to edges, middle layers to textures and simple shapes, deep layers to object parts. This works because of the **receptive field**: the area of the original image that one unit can "see". One 3×3 layer sees 3×3 pixels, two stacked see 5×5, three see 7×7. Strides and pooling make it grow much faster.

### 1.3 Pooling and downsampling

Max pooling or a stride of 2 halves the height and width. That saves compute and grows the receptive field, but throws away position detail. At our 128×128 input, five halvings leave a **4×4** final map (2×2 for InceptionV3). That is why our Grad-CAM heatmaps are so blurry, and why small tumors are hard at this resolution.

### 1.4 Activation, softmax and loss

- **ReLU**, `max(0, x)`, makes the network non-linear. Without it, any stack of layers collapses into a single linear layer. Its gradient is 1 for positive inputs, so it doesn't shrink gradients the way sigmoid does.
- **Logits** are the raw class scores before softmax. **Softmax** turns them into probabilities that sum to 1.
- **Cross-entropy loss** is `−log(probability given to the true class)`. Being confidently wrong is punished heavily: giving the true class 0.01 costs 4.6, giving it 0.9 costs 0.1. *Sparse* categorical cross-entropy is the same loss with labels stored as integers.

### 1.5 Batch normalisation (the layer that broke MobileNetV2)

BatchNorm rescales each channel to zero mean and unit variance, then applies a learned scale and shift. It makes deep networks train faster and more stably. The important part is that **it behaves differently in training and at inference**:

| | Mean and variance come from |
|---|---|
| **Training** | the current batch |
| **Inference** | a **moving average** collected during training |

```
moving_mean = momentum · moving_mean + (1 − momentum) · batch_mean
```

If the moving average hasn't caught up with your data, the model looks excellent while training and poor at inference, *with exactly the same weights*. That is [Problem 1](#problem-1--mobilenetv2-looked-weak-but-was-mis-evaluated).

### 1.6 Regularisation

Overfitting means doing well on training data and worse on new data. The tools used here: **dropout** (randomly silence units during training so none becomes indispensable; off at inference), **augmentation** (random brightness and contrast, ±20%), and **few epochs**. Not used here: weight decay and early stopping. Early stopping needs a validation set, which the paper doesn't have.

### 1.7 Transfer learning

Training millions of weights from scratch on 5,712 images would overfit. So we start from weights trained on ImageNet (1.2 million photos). The early filters for edges and textures are useful for MRI too, and only the later layers need to change much.

| | Feature extraction | Fine-tuning (used here) |
|---|---|---|
| Backbone | frozen | trainable |
| Good when | very little data, similar domain | more data, or a different domain such as MRI |
| Learning rate | normal (1e-3) | **small (1e-4)**, or the pretrained features get wrecked |

MRI is grayscale and ImageNet models expect three channels, so the gray channel is copied three times.

### 1.8 The classification head

```
backbone → Flatten → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.2) → Dense(4, softmax)
```

This is the paper's head. **Flatten** is expensive: for ResNet50 it yields 4·4·2048 = 32,768 values, so the first Dense layer alone has 4.2 million weights. **Global average pooling** averages each map to one number (2,048 values here), needs 16× fewer weights in that layer and usually overfits less. It is the modern default.

---

## Part 2 — The six architectures and how they differ

The six are easiest to remember as answers to a chain of problems:

```mermaid
flowchart LR
    V["<b>VGG16</b> 2014<br/>go deeper with 3×3"] -->|too heavy,<br/>one scale only| I["<b>InceptionV3</b> 2015<br/>several scales in parallel"]
    V -->|deeper nets<br/>stop training| R["<b>ResNet50</b> 2015<br/>add skip connections"]
    I -->|push the split<br/>to the extreme| X["<b>Xception</b> 2017<br/>depthwise separable"]
    R -->|connect<br/>everything| D["<b>DenseNet121</b> 2017<br/>reuse all features"]
    X -->|make it fit<br/>on a phone| M["<b>MobileNetV2</b> 2018<br/>inverted residuals"]
    R --> M
```

| | VGG16 | InceptionV3 | ResNet50 | Xception | DenseNet121 | MobileNetV2 |
|---|---|---|---|---|---|---|
| **Key idea** | stacked 3×3 | parallel branches | skip by **adding** | depthwise separable | skip by **concatenating** | inverted residual |
| **Backbone parameters** | 14.7M | 21.8M | 23.6M | 20.9M | 7.0M | **2.3M** |
| **ImageNet top-1** | 71.3% | 77.9% | 74.9% | **79.0%** | 75.0% | 71.3% |
| **BatchNorm layers** | **0** | 94 | 53 | 40 | 121 | 52 |
| **BatchNorm momentum** (Keras) | – | 0.99 | 0.99 | 0.99 | 0.99 | **0.999** |
| **Final map at 128×128** | 4×4×512 | 2×2×2048 | 4×4×2048 | 4×4×2048 | 4×4×1024 | 4×4×1280 |
| **Expected input** | 0–255, mean-subtracted, BGR | [−1, 1] | same as VGG16 | [−1, 1] | ImageNet mean/std | [−1, 1] |
| **Our test accuracy** (run 3) | 97.3% | 96.1% | 95.3% | 97.9% | **98.1%** | 68.5% → [see why](#problem-1--mobilenetv2-looked-weak-but-was-mis-evaluated) |

*Parameters, layer counts, momentum and map sizes were read from the actual Keras models used here, without their ImageNet heads. Top-1 values are from the Keras Applications page.*

### VGG16: depth from simple blocks
**Problem it solved:** earlier networks used large filters. **Idea:** two stacked 3×3 layers see the same 5×5 area as one 5×5 filter, but with fewer weights (2·3² = 18 against 25, per channel pair) and an extra ReLU in between.
**Weakness:** no skip connections, so going much deeper stops helping. The original network has 138M parameters, about 90% of them in its dense head.
**In this project:** the only backbone **without BatchNorm**, so it cannot suffer from Problem 1. It was also the most stable across our three runs (0.7 points).

### InceptionV3: several scales at once
**Problem it solved:** a tumor can be tiny or huge, so which filter size is right? **Idea:** use several in parallel and concatenate the results. **1×1 convolutions** first shrink the number of channels to keep this affordable, and large filters are **factorised** (7×7 becomes 1×7 then 7×1).
**Weakness:** complicated, hand-designed modules. It shrinks our small input to only 2×2, the coarsest map of the six.

### ResNet50: skip connections
**Problem it solved:** *degradation*. Past a certain depth, plain networks had higher **training** error, so this wasn't overfitting; they were simply hard to optimise. **Idea:** let a block learn a correction to its input:

```
output = F(x) + x
```

If a block isn't needed it can learn F(x) ≈ 0 and pass x through. In the backward pass the `+ x` gives gradients a direct path to early layers.
**Bottleneck block:** 1×1 (256→64), 3×3 (64→64), 1×1 (64→256). That is about 70k weights, against 1.2M for two full 3×3 layers at 256 channels.

### Xception: depthwise separable convolution
**Idea:** a normal convolution does two jobs at once, finding spatial patterns and mixing channels. Split them:

| Step | Weights, 3×3, 256→256 channels |
|---|---|
| Normal convolution | 3·3·256·256 = **589,824** |
| Depthwise: one 3×3 filter per channel | 3·3·256 = 2,304 |
| Pointwise: 1×1 to mix channels | 256·256 = 65,536 |
| **Depthwise + pointwise** | **67,840, about 8.7× fewer** |

The name means "extreme Inception": one branch per channel. It also uses residual connections. Its size is close to InceptionV3's, so its better ImageNet score comes from using the parameters more efficiently.

### DenseNet121: reuse everything
**Idea:** within a block, each layer receives the feature maps of **all** earlier layers, joined by **concatenation**. Each layer only adds a few new maps (the *growth rate*, 32), and *transition layers* shrink things between blocks.
**ResNet or DenseNet?** ResNet **adds**, so old and new information are merged. DenseNet **concatenates**, so old features stay available unchanged. That feature reuse is how it gets by with 7M parameters.
**Weakness:** keeping all those maps uses a lot of memory during training.

### MobileNetV2: built for phones
**Idea 1, inverted residual:** ResNet blocks go wide → narrow → wide. MobileNetV2 goes **narrow → wide → narrow**: expand the channels 6×, apply a cheap depthwise convolution, and project back down.
**Idea 2, linear bottleneck:** no ReLU after the final projection, because ReLU on a narrow layer destroys information it can't recover.
**Weakness:** low capacity, and it is sensitive to setup details, as we found out.

### What came after
- **EfficientNet (2019):** scales depth, width and resolution together with one formula.
- **Vision Transformer (2020):** cuts the image into patches and uses attention instead of convolution. It has fewer built-in assumptions about images, so it needs more data or strong pretraining.
- **ConvNeXt (2022):** a ResNet modernised with ideas from transformers. It showed CNNs were still competitive.

**When would I pick what?** Small medical dataset: a pretrained DenseNet121, EfficientNet or ConvNeXt-Tiny. Phone or edge device: MobileNet. Need the tumor's outline: a U-Net with one of these as its encoder.

---

## Part 3 — Problems we hit and how we tackled them

| # | Problem | Status |
|---|---|---|
| [1](#problem-1--mobilenetv2-looked-weak-but-was-mis-evaluated) | MobileNetV2 scored 68% where the paper got 94.5% | ✅ Diagnosed and fixed |
| [2](#problem-2--the-test-set-leaks-from-the-training-set) | 36% of test images have a copy in training | ✅ Found, measured, and a fix added |
| [3](#problem-3--it-took-three-attempts-to-measure-what-the-leakage-does) | Our first two estimates of the leakage's effect were wrong | ✅ Settled by experiment |
| [4](#problem-4--the-dataset-can-be-solved-without-looking-at-the-brain) | Tumor vs no tumor is readable from the file size | ⚠️ Proven, not fixable with this dataset |
| [5](#problem-5--the-best-model-changed-every-run) | The best model changed on every run | ⚠️ Measured, needs more seeds |
| [6](#problem-6--grad-cam-had-a-bug-that-looked-like-a-finding) | Blank heatmaps came from our own code | ✅ Fixed, figure redrawn |
| [7](#problem-7--smaller-problems) | Preprocessing, repository size, lost Colab files | ✅ Fixed |

### Problem 1 — MobileNetV2 looked weak but was mis-evaluated

**Symptom.** Five models reached 95–98%. MobileNetV2 scored 84%, 77% and 68% in three runs. We first wrote it off as "a small, weak model". But the paper got 94.5% with it, so something was wrong in *our* setup.

**The clue.** During training it reported about 97% accuracy. Scored afterwards on those same training images, it got 69%. Overfitting can't explain that, because overfitted models do *well* on training images. What differs between the two moments is the mode: training or inference.

**Two hypotheses, tested separately** ([`diagnose_mobilenet.py`](../src/diagnose_mobilenet.py), 3 seeds each):

| Input range | BatchNorm averages | Test accuracy |
|---|---|---|
| [0, 1], as in the paper | as trained | 76.1% ± 8.6 |
| [−1, 1], what its pretrained weights expect | as trained | 80.4% ± 5.5 |
| [0, 1] | **refreshed** | **96.8% ± 0.6** |
| [−1, 1] | **refreshed** | **97.0% ± 0.4** |

- **Wrong input range?** We suspected this first. It is not the main cause: fixing it still leaves the model far behind, and once BatchNorm is right it makes no measurable difference.
- **Stale BatchNorm averages?** Yes. Refreshing them takes *the same trained weights* from 76% to 97%.

**Root cause.** Keras' MobileNetV2 updates its moving averages with momentum **0.999**. The other BatchNorm models here use 0.99 and VGG16 has no BatchNorm at all. We train for 5 epochs × 286 batches = 1,430 steps, so the share of old ImageNet statistics left at the end is:

```
MobileNetV2 :  0.999^1430 ≈ 24%
the others  :  0.99^1430  ≈ 0.00006%
```

A quarter of the statistics used at inference still described ImageNet photos.

**Fix.** `recalibrate_batchnorm()` in [`models.py`](../src/models.py) passes training images through the network and averages the statistics afresh. No learned weight changes and no test image is used. This is known as **PreciseBN**. Lowering the momentum to 0.9–0.99 before training should also work, though we didn't test it.

**A detail that mattered.** Our first attempt used a fixed momentum of 0.9 for 30 batches and reached only 79% in the one run we tried. About 4% of the stale values survive that. An exact average, whose first batch replaces the old values completely, fixed it.

**Lesson:** a big gap between *training-time* accuracy and *inference* accuracy **on the same images** points at BatchNorm or dropout behaviour, not at the model's capacity.

### Problem 2 — The test set leaks from the training set

**Symptom.** No visible symptom, and that is the danger: the scores simply looked great. We checked because the dataset is merged from several public collections.

**How we found it.** [`check_leakage.py`](../src/check_leakage.py) compares every test image with every training image in two ways:
- **MD5** of the file finds exact copies: 103.
- **dHash** finds near copies: 375 more. It shrinks the image to 17×16 and records whether each pixel is brighter than its right-hand neighbour, giving 256 bits. Re-saving or brightening a picture changes every byte of the file, but hardly any of these bits.

We call two images copies if at most 10 of 256 bits differ, a threshold chosen by looking at pairs at increasing distances. A lower limit misses copies; a higher one starts flagging neighbouring slices.

**Result.** 478 of 1,311 test images (36.5%) have a copy in training, but very unevenly: 90% of *no tumor*, 36% of meningioma, 2% of pituitary, 0% of glioma.

**Fixes.**
1. *Filter the test set:* score only the 833 clean images. Simple, but only 41 clean *no tumor* images remain.
2. *Filter the training set* (better): `train.py --drop-leaked-train` removes the 812 training images that have a copy in the test set. No test image then has a copy in training, so all 1,311 can be scored.

**Still open.** Neighbouring slices from the same patient aren't copies, but they leak that patient's anatomy. Only a **patient-level split** fixes that, and this dataset has no patient IDs.

### Problem 3 — It took three attempts to measure what the leakage does

This is the best lesson in statistics in the project, because the first two answers were wrong.

**Attempt 1: compare the raw scores.** MobileNetV2 scored 15.6 points lower on the clean test images than on the full test set, so we wrote that it was "largely memorising". *Wrong.* 364 of the 478 leaked images are *no tumor*, a class every model gets almost perfectly right. Dropping them removes easy questions, so the score falls **even if the copies helped nobody**. The class mix is a **confounder** (a close relative of Simpson's paradox).

**Attempt 2: adjust for the class mix.** Take each class's accuracy on clean images and weight it by the *official* class mix ([`significance.py`](../src/significance.py)):

| Model | Official | Clean, raw | Clean, same class mix | Raw gap | Adjusted gap |
|---|---|---|---|---|---|
| DenseNet121 | 98.1% | 97.2% | 97.8% | 0.9 | 0.3 |
| Xception | 97.9% | 97.0% | 97.7% | 0.9 | 0.3 |
| VGG16 | 97.3% | 96.4% | 97.1% | 0.9 | 0.2 |
| InceptionV3 | 96.1% | 94.1% | 95.8% | 2.0 | 0.3 |
| ResNet50 | 95.3% | 93.5% | 94.8% | 1.8 | 0.5 |
| MobileNetV2 | 68.5% | 52.9% | 69.5% | 15.6 | −1.0 |

Now the leakage looks harmless: half a point at most. *Also wrong*, because of a second, hidden confounder. Nearly all leaked meningiomas (108 of 109) come from a different image source than the clean ones, and that source turns out to be **harder**. The adjustment assumed that leaked and clean meningiomas are equally difficult.

**Attempt 3: run the experiment.** Train the same model with and without the 812 training images that have a copy in the test set, and score it on the *same* test images ([`leakage_ablation.py`](../src/leakage_ablation.py), MobileNetV2 with the BatchNorm fix, 3 seeds):

| Test images | Trained with the copies | Copies removed |
|---|---|---|
| **All 1,311 (official score)** | 96.8% ± 0.6 | **92.8% ± 0.6** |
| **109 meningiomas that had a copy** | 98.8% ± 1.4 | **63.9% ± 7.1** |
| 364 *no tumor* that had a copy | 100.0% ± 0.0 | 94.9% ± 1.6 |
| 833 that never had a copy | 95.1% ± 0.8 | 95.7% ± 1.4 |

![Accuracy with and without the leaked copies in training](../results/plots/leakage_effect.png)

**So the leakage inflates this model's official score by about 3.9 points.** Accuracy on images that never had a copy is unchanged within the noise, which is exactly what you'd expect if the copies were doing the work.

**What are those tumors mistaken for?** Without their copies, 26% of these meningiomas are called ***no tumor***, the most dangerous mistake possible. That fits [Problem 4](#problem-4--the-dataset-can-be-solved-without-looking-at-the-brain): these tumor images come from outside the usual 512×512 source, as nearly all *no tumor* images do.

**Caveat.** 109 of the 140 training meningiomas from outside the 512×512 source are leaked copies. Removing them also leaves the model with few examples of that source. So the drop mixes "no copy to remember" with "source barely seen". Either way, the official score hides the weakness.

**Does it hold for the other models?** Yes. All six were retrained once without the copies (this time together with the input-scaling and BatchNorm fixes):

| Model | Official, with copies | Official, copies removed | Change | Change on images that never had a copy |
|---|---|---|---|---|
| DenseNet121 | 98.1% | 94.7% | **−3.4** | +0.2 |
| Xception | 97.9% | 92.6% | **−5.3** | −1.2 |
| VGG16 | 97.3% | 90.5% | **−6.8** | −2.9 |
| InceptionV3 | 96.1% | 93.2% | **−2.9** | +2.5 |
| ResNet50 | 95.3% | 93.7% | **−1.6** | +1.4 |
| **Average** | **97.0%** | **92.9%** | **−4.0** | **0.0** |

![Accuracy in the paper's setup and with the copies removed](../results/plots/improved_setup.png)

MobileNetV2 is left out of the average because the BatchNorm fix raised it from 68.5% to 92.9%, which hides the effect of the copies. These runs change several things at once, one run each, so they *support* the controlled MobileNetV2 test above rather than replace it.

**Lesson:** adjusting for the confounders you *know about* doesn't remove the ones you don't. If you can change one thing and re-run, do that.

### Problem 4 — The dataset can be solved without looking at the brain

**Suspicion.** Every model got 100% on clean *no tumor* images, even the broken MobileNetV2.

**Test.** Build models that *cannot* see anatomy and check how well they do ([`shortcut_test.py`](../src/shortcut_test.py)):

| "Blind" model | Task | Result on the official test set | Guessing |
|---|---|---|---|
| Is the original file 512×512? | tumor / no tumor | **92.9%** balanced accuracy | 50% |
| 32-bin brightness histogram | 4 classes | **62.4%** accuracy | 31% |

Nearly all tumor images are 512×512 and only 1% of *no tumor* images are, because they were collected from different places. Our CNNs don't see the file size directly, since everything is resized to 128×128. But resizing from different sizes leaves different sharpness and compression traces, and the MRI type and brightness differ too. The network is free to learn *"which collection is this from?"* instead of *"is there a tumor?"*

This is **shortcut learning**. The model isn't malfunctioning: it found the easiest rule that lowers the loss. A test set from the same sources can never reveal it.

**Can we fix it?** Not with this data. Matching brightness and compression would hide some cues, but tumor status and source are almost the same variable here. The real fix is tumor and healthy scans from the **same scanners**, plus an external test set.

### Problem 5 — The best model changed every run

Three runs with the paper's settings gave three winners: Xception, then InceptionV3, then DenseNet121. The five large models moved by 0.7–2.3 points.

**Why, if the seed is fixed at 42?** A seed fixes the starting weights and the shuffle order. It does not fix (a) GPU operations that add numbers in a varying order, giving tiny rounding differences that grow over training, (b) the random augmentation, which runs in parallel threads so images receive different random values each time, or (c) different library versions on Colab.

**Two kinds of uncertainty.** People often mix these up:

| Question | Tool | Answer here |
|---|---|---|
| Would this *trained model* do as well on other test images? | bootstrap confidence interval | DenseNet121: 97.3–98.8% |
| Do two *trained models* differ on these images? | McNemar's test | DenseNet121 beats InceptionV3, p = 0.005 |
| Is one *architecture* better than another? | **many training runs** | Unknown: InceptionV3 beat DenseNet121 in run 2 |

The second row looks convincing and the third contradicts it. A p-value from one training run says nothing about the next training run.

**What we can honestly claim:** the five large backbones perform about the same. Ranking them needs at least 5 seeds each, reported as mean ± standard deviation.

### Problem 6 — Grad-CAM had a bug that looked like a finding

Our heatmaps for *no tumor* were completely blank, and we first read that as evidence of shortcut learning.

**The cause was our code.** We took the gradient of the softmax **probability**. When the model is 100% sure, softmax is flat, its gradient is zero, and the heatmap vanishes. Between 6% and 90% of the *no tumor* predictions, depending on the model, had a probability of *exactly* 1.0 in 32-bit precision.

**Fix.** Use the **logit** (the score before softmax), as the original Grad-CAM paper does. [`tests/test_model.py`](../tests/test_model.py) now has a test with a fully confident model that fails if the bug returns.

**After the fix.** The redrawn maps are no longer blank, which confirms the diagnosis. They also show that the heat is often in the middle of the image whatever the class, frequently missing the tumor. With only 4×4 cells, that says little about what the model really uses.

**Lesson:** when a tool gives a surprising picture, suspect the tool first. Shortcut learning is still well supported, by Problem 4 and not by those blank maps.

### Problem 7 — Smaller problems

| Problem | What we did |
|---|---|
| The paper says images are thresholded, but a black-and-white mask would destroy the intensity information it says matters | Use the threshold only to *find* the brain, then crop the original grayscale image |
| The paper augments the test set too, which makes the score random | Augment the training data only |
| The paper's headline 98.73% "weighted accuracy" averages **training** and test accuracy | Report test accuracy. The paper's own is 95.27% |
| Kaggle's current download is a different version from the paper's | Pin version 1 in the download script and check the image counts |
| 300 MB of images were committed to git | Removed them and added a download script. They remain in the old history |
| A Colab reset deleted a finished run's results | The notebook saves to Google Drive automatically |
| Heatmaps showed odd colour patches | Cubic resizing produced small negative values that wrapped around in uint8; they are now clipped |

---

## Part 4 — Evaluating a classifier properly

**Confusion matrix:** rows are true classes, columns are predictions. Read it first, because it shows *which* mistakes happen.

| Metric | Question it answers | In this project |
|---|---|---|
| **Accuracy** | How often is it right? | Misleading when the class mix changes ([Problem 3](#problem-3--it-took-three-attempts-to-measure-what-the-leakage-does)) |
| **Recall** (sensitivity) | Of the real gliomas, how many did we find? | Matters most: a missed tumor is the worst error |
| **Precision** | Of those we called glioma, how many were? | Low precision means false alarms |
| **Specificity** | Of the healthy, how many did we clear? | |
| **F1** | Balance of precision and recall (harmonic mean) | *Macro* F1 counts every class equally |
| **ROC-AUC** | How well are positives ranked above negatives, over all thresholds? | ~0.99 even for models that make mistakes, so it isn't enough alone |

**Calibration** asks whether "90% sure" is right 90% of the time. **ECE** (expected calibration error) groups predictions by confidence and averages the gap between confidence and accuracy. Our five large models have a low ECE (≤ 0.029), but part of that is because they are nearly always right. On their **mistakes** they are still 74–80% confident on average, so confidence alone can't decide which scans need a human. The standard fix is **temperature scaling**: divide the logits by a number T fitted on a *validation* set. Fitting it on the test set would be leakage again.

**Grad-CAM** shows which regions raised the predicted class's score:
1. Take the last convolutional layer's feature maps.
2. Compute the gradient of the class logit with respect to each map.
3. Average each gradient over space. That is the map's importance.
4. Add up the maps weighted by importance and keep the positive part (ReLU).

It is a sanity check, not proof. With a 4×4 map it can only point at a rough region, and a heatmap in the right place doesn't prove the model used the right features.

---

## Part 5 — What is still unsolved

Being able to list these is as valuable as the results.

| Open problem | Why it matters | What it would take |
|---|---|---|
| **Source and label are tangled** (Problem 4) | The model may recognise the collection, not the tumor | Tumor and healthy scans from the same scanners |
| **No patient-level split** | Slices of one patient may sit in both sets | A dataset with patient IDs, e.g. Figshare (Cheng et al., 233 patients) |
| **No external test set** | We can't say how it does at another hospital | Test on a separate source, with no retraining |
| **No validation set** (paper's setup) | No early stopping, tuning or calibration without touching the test set | Split one off from training, by patient |
| **Few runs per model** | The ranking is not established | At least 5 seeds each, mean ± std |
| **Label noise** | One *no tumor* image shows what looks like a ring-shaped lesion | Review by a radiologist |
| **Low resolution, 2D only** | 128×128 loses small tumors; radiologists use whole 3D volumes in several sequences | 224+ input, or 3D models on BraTS |
| **One run per model with the copies removed** | The direction is clear, the exact numbers aren't | Several seeds each |

**Would I deploy this? No.** It has only seen data whose source gives away the answer, it has no external validation, and it is confident when wrong. It would need all of the above, plus clinical and regulatory review.

---

## Part 6 — Interview preparation

Try answering aloud before opening each one.

### About the project

<details><summary><b>1. You got 98%. Is the model good?</b></summary>

It's good *on this benchmark*, and I don't trust the benchmark. 36% of the test images have a copy in training, and without those copies my best model gets 94.7%, not 98.1%. More seriously, checking whether the file is 512×512 separates tumor from no tumor with 93% balanced accuracy, so the model can score well by recognising the image source. I'd want a patient-level split and an external test set before claiming anything about real scans.
</details>

<details><summary><b>2. What was the hardest bug?</b></summary>

MobileNetV2 scored 68–84% where the paper got 94.5%. It showed 97% accuracy while training but 69% on the same training images at inference, so I suspected layers that behave differently in the two modes. Keras' MobileNetV2 uses a BatchNorm momentum of 0.999, and after our 1,430 steps about 24% of the moving averages still came from ImageNet. Recomputing them on training images took the same weights from 76% to 97%, averaged over 3 seeds. My first guess, the input range, turned out to be wrong when I tested it.
</details>

<details><summary><b>3. How did you find the duplicates, and why not just compare files?</b></summary>

MD5 finds exact file copies, 103 of them. Re-saving a JPEG changes every byte, so MD5 misses those. A perceptual hash records whether each pixel in a tiny version of the image is brighter than its neighbour, which survives re-saving and brightness changes. That found 375 more. I set the threshold by looking at pairs at increasing distances.
</details>

<details><summary><b>4. How much did the leakage inflate the accuracy?</b></summary>

About 4 points. I got there on the third attempt. Comparing leaked with clean images overstated it, because most leaked images are from the easiest class. Correcting for class mix then understated it, because the leaked tumors come from a harder image source. So I retrained without the copies, over 3 seeds: accuracy on the leaked meningiomas fell from 98.8% to 63.9%, while accuracy on clean images stayed the same. That controlled test was on MobileNetV2 and cost 3.9 points. The five large models then lost 4.0 points on average when I retrained them without the copies.
</details>

<details><summary><b>5. Which model is best?</b></summary>

I can't rank the five large ones. Three runs gave three winners, and the spread between runs is as big as the gaps between models. I'd need several seeds each. If I had to pick one, DenseNet121: similar accuracy with a third of the backbone parameters of ResNet50.
</details>

<details><summary><b>6. What would you do differently?</b></summary>

Look at the data before training anything: image sizes, sources, duplicates. A one-line rule would have shown the shortcut on day one. I'd also create a patient-level validation set first and give each backbone the input range it was pretrained on.
</details>

### About CNNs

<details><summary><b>7. Why convolutions instead of dense layers for images?</b></summary>

Weight sharing and local connectivity. One small filter is reused everywhere, so there are far fewer parameters, and a pattern learned in one place is recognised in another.
</details>

<details><summary><b>8. What problem do skip connections solve?</b></summary>

Degradation: very deep plain networks get worse *training* error because they are hard to optimise. With F(x) + x, a block only has to learn a correction, and the gradient has a direct path back through the addition.
</details>

<details><summary><b>9. ResNet vs DenseNet?</b></summary>

ResNet adds the shortcut, DenseNet concatenates it. Concatenation keeps earlier features intact so layers can be narrow, giving fewer parameters but more memory use in training.
</details>

<details><summary><b>10. Why is Xception cheaper than a normal CNN per layer?</b></summary>

It splits a convolution into a per-channel spatial filter and a 1×1 channel mix. For 3×3 and 256 channels that is 68k weights instead of 590k, about 8.7× fewer.
</details>

<details><summary><b>11. What does a 1×1 convolution do?</b></summary>

It mixes channels at each pixel without looking at neighbours. It's used to shrink or expand the number of channels cheaply: Inception's reductions, ResNet's bottleneck, the pointwise step in Xception and MobileNet.
</details>

<details><summary><b>12. How does BatchNorm differ between training and inference?</b></summary>

In training it uses the current batch's mean and variance. At inference it uses moving averages gathered in training. If those are stale or the batches were tiny, inference accuracy drops although the weights are fine.
</details>

<details><summary><b>13. Why a small learning rate for fine-tuning?</b></summary>

The pretrained weights are already useful. Large early gradients from the randomly initialised head could destroy them. Other options: train the head first with the backbone frozen, or use smaller learning rates for earlier layers.
</details>

### About evaluation

<details><summary><b>14. Precision or recall for tumor screening?</b></summary>

Recall. Missing a tumor is worse than a false alarm that a doctor clears. But precision can't be ignored, since too many false alarms make people stop paying attention. I'd fix a minimum recall and then maximise precision.
</details>

<details><summary><b>15. Your p-value says model A beats model B. Are you done?</b></summary>

No. McNemar's test compares two *trained models* on one test set. It doesn't cover training randomness. In my project DenseNet121 beat InceptionV3 with p = 0.005, and in the run before that InceptionV3 had won.
</details>

<details><summary><b>16. How would you make the model say "I don't know"?</b></summary>

Calibrate with temperature scaling on a validation set, then send low-confidence scans to a human and report accuracy against the share of cases handled. Confidence doesn't catch unfamiliar inputs reliably, so I'd add an out-of-distribution check too.
</details>

<details><summary><b>17. Classification, detection or segmentation?</b></summary>

Segmentation is the most useful clinically: it gives location, shape and size, which help planning and follow-up. It needs pixel masks, which this dataset doesn't have. A U-Net on the Figshare dataset would be my next step.
</details>

### Numbers worth remembering

7,023 images (5,712 train, 1,311 test) · 478 leaked test images (36.5%) · best accuracy 98.1% with the leaked copies, 94.7% without · about 4 points of inflation from the leak · 93% balanced accuracy from file size alone · 3 runs, 3 winners · MobileNetV2: 76% → 97% by refreshing BatchNorm

---

## Part 7 — Glossary

| Term | Meaning |
|---|---|
| **Backbone / head** | The pretrained feature extractor / the new layers that make the decision |
| **Confounder** | Something that differs between two groups and distorts the comparison |
| **Data leakage** | Test information reaching the model during training |
| **Domain shift** | New data differs from the training data, e.g. another scanner |
| **Fine-tuning** | Continuing to train pretrained weights on a new task |
| **Glioma / meningioma / pituitary tumor** | Tumors arising from glial cells / the brain's lining / the pituitary gland |
| **Logit** | Raw class score before softmax |
| **Perceptual hash** | A fingerprint of how an image looks, not of its bytes |
| **Shortcut learning** | Using a cue that works on the dataset but isn't the real reason |

## References

- Disci, Gurcan & Soylu (2025), [the paper reproduced here](https://doi.org/10.3390/cancers17010121)
- Simonyan & Zisserman (2014), [VGG](https://arxiv.org/abs/1409.1556) · Szegedy et al. (2015), [Inception-v3](https://arxiv.org/abs/1512.00567) · He et al. (2015), [ResNet](https://arxiv.org/abs/1512.03385)
- Chollet (2016), [Xception](https://arxiv.org/abs/1610.02357) · Huang et al. (2016), [DenseNet](https://arxiv.org/abs/1608.06993) · Sandler et al. (2018), [MobileNetV2](https://arxiv.org/abs/1801.04381)
- Ioffe & Szegedy (2015), [Batch Normalization](https://arxiv.org/abs/1502.03167) · Wu & Johnson (2021), [Rethinking "Batch" in BatchNorm](https://arxiv.org/abs/2105.07576), which describes PreciseBN
- Selvaraju et al. (2016), [Grad-CAM](https://arxiv.org/abs/1610.02391) · Guo et al. (2017), [Calibration](https://arxiv.org/abs/1706.04599) · Geirhos et al. (2020), [Shortcut learning](https://arxiv.org/abs/2004.07780)
