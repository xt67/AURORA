---
title: 'When chest radiograph synthesis fails: a controlled study of augmentation for tuberculosis classification'
author:
  - Rayan Rahman
  - Marathwada Mitra Mandal Institute of Technology
date: '5 December 2026'
bibliography: references.bib
reference-section-title: References
---

## Abstract

Does adding generated chest radiographs improve tuberculosis (TB) classification beyond simply repeating real training images? AURORA examined this question using radiographs from Shenzhen and Montgomery County. An automated similarity screen excluded 210 of 800 radiographs. The remaining 590 formed a single image-level split of 413 training, 89 validation and 88 test images. We held the 203 normal training images fixed and varied the number of real TB-labelled training images (52, 105 or 210). At each budget, three seeds were used to compare real-only training, duplication, mild image transformations and augmentation with outputs from a deep convolutional generative adversarial network (DCGAN). Duplication and generation added equal counts. Each classifier received 1,000 updates. All nine generators produced repetitive textures in their saved grids. Relative to duplication, adding generated images changed mean test sensitivity by −0.7, +8.1 and −6.7 percentage points at the three budgets. At the middle budget, mean specificity fell from 77.5% with duplication to 71.3% with generation. The sensitivity gain at that budget coexisted with visible synthesis failure. Across budgets, these outputs offered no consistent advantage over repeating real images.

**Keywords** — tuberculosis, chest radiography, synthetic data augmentation, generative adversarial networks, image classification, negative results

## 1. Introduction

This study asks whether synthetic chest radiographs add useful training information when TB-labelled images are scarce, compared with repeating real images or applying mild conventional transformations. The distinction matters because adding more nominal training examples also changes the frequency with which the positive class is sampled. An apparent improvement over real-only training could therefore reflect oversampling rather than information supplied by the generator.

AURORA evaluates that question through a four-condition comparison with matched classifier update budgets. The source collections are Shenzhen and Montgomery, described by @jaeger2014. “TB-labelled” refers to the collection's radiographic label; it is not an independently established diagnosis for this study. Restricting the positive training subset creates experimental scarcity, not an estimate of population disease prevalence. The work uses established architectures and reports an experimental comparison rather than introducing a new generative model.

## 2. Related work

DCGAN provides a convolutional baseline for adversarial image learning [@radford2015]. AURORA uses this approach as a starting point, rather than as a method already shown to be best for the selected data. Work on adapted latent diffusion models has also investigated chest radiograph generation for pathological analysis [@moris2024]. Differences in model, dataset and training conditions prevent direct comparison with the present fixed-budget comparison.

Pink and Sykes varied the synthetic-to-real ratio and compared a WGAN-GP and a latent diffusion model using a DenseNet-121 classifier trained for 4,000 steps. Their count-matched duplication control performed best despite the diffusion model's better image-quality scores [@pink2026]. AURORA uses their count control to address a narrower question. It fixes the ratio of added images to real TB-labelled images at one and varies the number of distinct TB-labelled training images. The same normal images and test cases serve at all three budgets. This design makes it possible to examine whether a change in sensitivity persists as more real positive examples become available. A systematic review found considerable variation in how studies assess image quality and downstream utility [@folguera2026]. Here the saved generator grids provide an independent check on the interpretation of the classifier scores.

## 3. Materials and methods

### 3.1 Dataset selection and split

The original inventory contained 800 images: 406 normal and 394 TB-labelled. Every image involved in any of 206 frozen candidate pairs was excluded, leaving 590 images (289 normal and 301 TB-labelled). This rule removed 210 unique images without relabelling or deleting originals. Similarity-based exclusion does not confirm that an image is a duplicate. The frozen index records perceptual-hash distances of 2 (one pair), 4 (29 pairs) and 6 (176 pairs), alongside normalized cross-correlation, structural similarity and registration scores. Sixty-four pairs crossed source labels. Every listed pair triggered exclusion of both images regardless of score or label. No reviewer adjudicated the pairs. A retrospective reconstruction reproduced every candidate pair and its recorded distance. It decoded each original PNG as grayscale, resized it to 32 × 32 pixels by area interpolation and took a two-dimensional discrete cosine transform. Thresholding the upper-left 8 × 8 coefficients at their median yielded a 64-bit hash. Comparing all 319,600 unordered pairs and retaining Hamming distances of six or less recovered the frozen list. This establishes reproducibility on these files. The historical implementation and the rationale for its thresholds remain undocumented.

Exclusion affected 30.06% of Shenzhen and 7.97% of Montgomery images, potentially changing cohort composition. The retained cohorts contained 214 normal/249 TB-labelled Shenzhen images and 75 normal/52 TB-labelled Montgomery images. Within sorted cohort/label strata, a seeded shuffle and largest-remainder allocation to 70/15/15 targets produced 413/89/88 training/validation/test images. The test set contained 43 normal and 45 TB-labelled images. Patient identifiers were unavailable; image disjointness does not establish patient disjointness.

All 203 normal training images were retained at every budget. One positive-image ordering, seeded 42, defined nested prefixes of 52, 105 and 210 TB training images. Validation and test images remained real, fixed and outside generator training. The seeds 42, 123 and 999 governed model initialization and run sampling; they did not generate new splits.

### 3.2 Four comparison conditions

Condition A used the selected real images only. Condition B added repeated real TB images, sampled uniformly with replacement. Condition C applied conventional transforms only when a sampled training image had the TB label; normal images received deterministic preprocessing. Condition D added DCGAN images assigned the nominal TB training label. B and D each added as many images as there were selected TB sources (52, 105 or 210). Sampling with replacement allowed individual real images to appear different numbers of times. A/C dataset counts were 255/308/413; B/D counts were 307/413/623. Synthetic samples were not filtered by appearance or diagnostic scores.

Images were converted to grayscale and resized to 128×128 pixels. Classifier inputs repeated grayscale across three channels and used ImageNet normalization; generator inputs used one channel in [-1,1]. High-bit-depth inputs were rejected without an explicit conversion. C applied affine rotation up to 5 degrees and translation up to 5%, followed by brightness/contrast jitter 0.1. Horizontal flips were disabled. These are experimental choices, not clinically validated transformations.

### 3.3 Generator training

One 128-pixel BCE DCGAN was trained for each budget/seed combination, giving nine fits. The latent dimension was 100; generator/discriminator widths were 64. Adam learning rates were 0.0002 with betas 0.5/0.999. Training used 200 epochs, batch size 16, no dropped remainder batch, one discriminator update per generator update and full precision. Real discriminator targets were smoothed to 0.9, with fake targets zero and generator targets one. Gradient norms were clipped at 1.0. During generator updates, discriminator parameters were frozen and its batch-normalization layers used evaluation mode; discriminator updates used training mode. Epoch losses were arithmetic means of batch losses. The final epoch was retained without quality-based checkpoint selection.

The image reader checked each selected source against its recorded hash and decoded those same bytes. The GAN received a tensor-only dataset containing the selected real TB images, with no image root, paths or evaluation loader. Generated images were exported as 8-bit PNGs using recorded sampling seeds. This is an application-level access control, not an operating-system sandbox or a patient-privacy guarantee.

### 3.4 Matched classifier training and evaluation

Each classifier used an ImageNet-pretrained ResNet-18 [@he2016] with a two-class output. Adam [@kingma2014] used learning rate 0.0001, weight decay 0.0001, batch size 16 and unweighted cross entropy. All conditions drew uniformly with replacement for exactly 1000 optimizer updates. Validation loss was measured every 100 updates. The checkpoint with minimum validation loss was retained, with the first checkpoint winning equal-loss ties. The decision threshold maximized validation F1, with the highest threshold breaking ties. That threshold was frozen for testing.

The initial publication attempt failed on the first training batch because the default AMP loss scale of 65536 produced a non-finite gradient. A training-only diagnostic reproduced the same loss at scale 1 with finite gradients. The documented v2.1 correction used initial scale 1 for every condition; it retained the default growth interval of 2000 and rejected non-finite gradients instead of silently skipping updates. The failed attempt and diagnostic remain archived. No test evaluation preceded this correction. All 36 corrected fits and checkpoint selections finished before test images were read.

### 3.5 Outcomes and diagnostic analysis

TB recall was the primary outcome. Supporting outcomes were AUPRC, F1, specificity, AUROC, confusion matrices, Brier score and ten-bin expected calibration error. We report seed means and sample standard deviations and paired D-minus-A/D-minus-B contrasts. Per-model intervals used 1000 percentile bootstrap replicates of image groups within cohort/label strata. Groups represent image identities, not patients. Three-seed bootstrap intervals for paired mean differences are descriptive and unstable; no hypothesis-test significance is claimed.

Generator diagnostics measured nearest-training-image and pairwise-synthetic RMSE after grayscale resizing to 64×64, plus exact duplicate image counts. The reference set was the selected TB training set for each generator. No validation/test reference was used. These pixel measures are exploratory memorization/diversity screens, not clinical fidelity or privacy tests. Optional FID/KID were not included in the frozen primary diagnostic plan.

## 4. Results

All 36 corrected classifier fits and nine 200-epoch GAN fits completed on an NVIDIA GeForce RTX 4050 Laptop GPU. The total recorded fit time was 2.37 hours; this includes dataset loading and, for D, generation and diagnostics, but excludes analysis and initial interpreter startup. Peak PyTorch allocated GPU memory across fits was 250.4 MiB. This allocator measurement does not represent the entire GPU footprint. The failed initial attempt is reported separately and is not pooled with the corrected grid.

Table: Table 1. Test outcomes by training arm. A = real only, B = duplication, C = conventional transforms and D = generated images. Values are means ± sample standard deviations across three seeds. The same 88 real test images were used in every condition.

| Arm | TB budget | Recall | AUPRC | F1 | Specificity | AUROC |
|---|---|---|---|---|---|---|
| A | 25% | 0.844 ± 0.059 | 0.936 ± 0.016 | 0.827 ± 0.016 | 0.791 ± 0.116 | 0.925 ± 0.015 |
| B | 25% | 0.822 ± 0.067 | 0.913 ± 0.018 | 0.801 ± 0.032 | 0.760 ± 0.059 | 0.882 ± 0.029 |
| C | 25% | 0.822 ± 0.067 | 0.872 ± 0.078 | 0.804 ± 0.008 | 0.767 ± 0.107 | 0.854 ± 0.062 |
| D | 25% | 0.815 ± 0.046 | 0.925 ± 0.011 | 0.812 ± 0.042 | 0.791 ± 0.182 | 0.906 ± 0.012 |
| A | 50% | 0.800 ± 0.022 | 0.924 ± 0.019 | 0.815 ± 0.025 | 0.829 ± 0.054 | 0.903 ± 0.029 |
| B | 50% | 0.793 ± 0.078 | 0.919 ± 0.008 | 0.789 ± 0.010 | 0.775 ± 0.117 | 0.896 ± 0.014 |
| C | 50% | 0.815 ± 0.013 | 0.891 ± 0.026 | 0.802 ± 0.043 | 0.767 ± 0.123 | 0.864 ± 0.042 |
| D | 50% | 0.874 ± 0.056 | 0.919 ± 0.004 | 0.814 ± 0.014 | 0.713 ± 0.094 | 0.899 ± 0.007 |
| A | 100% | 0.867 ± 0.038 | 0.926 ± 0.020 | 0.824 ± 0.016 | 0.752 ± 0.048 | 0.912 ± 0.017 |
| B | 100% | 0.874 ± 0.034 | 0.931 ± 0.020 | 0.825 ± 0.029 | 0.744 ± 0.062 | 0.912 ± 0.020 |
| C | 100% | 0.837 ± 0.064 | 0.860 ± 0.004 | 0.792 ± 0.022 | 0.705 ± 0.168 | 0.844 ± 0.024 |
| D | 100% | 0.807 ± 0.056 | 0.898 ± 0.016 | 0.798 ± 0.043 | 0.775 ± 0.067 | 0.876 ± 0.015 |

![Figure 1. Test recall and AUROC across the nested real TB budgets. Error bars show sample standard deviation across three seeds, not confidence intervals.](images/classification.png)

For direct comparison of generated-output augmentation with its count control, mean recalls were 25%: D 0.815, B 0.822; 50%: D 0.874, B 0.793; 100%: D 0.807, B 0.874. Table 2 reports the paired recall contrasts. At the 50% budget, D's mean recall was 0.874 versus 0.800 for A, while specificity was 0.713 versus 0.829. D had lower mean recall than A at the 25% and 100% budgets. The full per-seed outcomes, conditional image-bootstrap intervals, cohort denominators and calibration measurements are included in the accompanying results JSON.

Table: Table 2. Paired mean recall differences and descriptive three-seed bootstrap intervals. Values are proportions, so 0.01 is one percentage point.

| TB budget | D minus A recall | D minus B recall |
|---|---|---|
| 25% | -0.030 [-0.111, 0.022] | -0.007 [-0.022, 0.022] |
| 50% | 0.074 [0.044, 0.111] | 0.081 [0.067, 0.111] |
| 100% | -0.059 [-0.133, 0.044] | -0.067 [-0.156, 0.000] |

At the 25% budget, D's cohort recall summaries were Shenzhen 0.856 ± 0.056; Montgomery 0.625 ± 0.125. Montgomery has only eight TB-labelled test images, so one error changes recall by 12.5 percentage points. Cohort differences therefore need cautious interpretation.

Table: Table 3. Exploratory generator diagnostics. RMSE entries are means across three generators; duplicate counts are summed within the three synthetic sets for each budget, not across seeds.

| TB budget | Nearest training RMSE | Synthetic pairwise RMSE | Exact synthetic duplicates |
|---|---|---|---|
| 25% | 0.3315 | 0.0095 | 0 |
| 50% | 0.3302 | 0.0125 | 0 |
| 100% | 0.3281 | 0.0094 | 0 |

![Figure 2. The first four exported synthetic images from seed 42 at each budget, in saved order, without visual filtering. These are generated research images, not real patient images or clinically validated TB examples.](images/synthetic_examples.png)

Non-clinical visual inspection of the saved fixed-noise grids from all nine fits showed repetitive noise-like textures rather than convincing chest anatomy. Figure 2 illustrates this failure using predetermined exported examples. Finite losses and the absence of exact copied pixels did not establish successful radiograph synthesis. Condition D must therefore be interpreted as augmentation with this implementation's generated outputs, not with validated TB radiographs.

## 5. Discussion

The main distinction is between adding synthetic images and adding the same number of repeated real TB images. D-minus-B contrasts address this more directly than D-minus-A contrasts, because B and D have the same nominal class counts. Fixed update budgets also prevent a larger dataset from automatically receiving more optimizer steps. These controls do not make synthetic samples independent observations or prove that their assigned label is anatomically valid.

Here, synthesis failure is central to the interpretation. Any classification difference in D cannot be attributed to preserved TB findings in generated radiographs. Noise-like positive examples may alter classifier behavior or its validation-selected threshold, but the present comparison does not identify the mechanism. The 50% recall increase accompanied lower specificity, and the other budgets did not show a consistent recall advantage. Repairing the generator and evaluating realistic outputs would require a separately documented study; these results should not be used to tune repeated experiments against the same exposed test set.

The results should be read as outcomes of one screened dataset, one split and one fixed implementation. No configuration was selected for its test performance. A difference in recall must be considered alongside specificity, AUPRC, calibration and seed variation: a classifier can increase positive predictions without improving discrimination. Validation-F1 threshold selection is an experimental operating rule, not a clinical deployment threshold.

Several limitations constrain interpretation. The automated selection rule excluded different proportions across cohorts and may remove valid images while retaining transformed duplicates. The reconstructed screen recovers the historical pairs, but its sensitivity to true duplicates is unknown. Source labels were not independently clinically reviewed, and unavailable patient identifiers prevent assurance of patient-independent evaluation. Low-resolution square resizing may discard findings or distort anatomy. With 45 TB-labelled and 43 normal test images, a single changed prediction moves a model's recall by 2.2 percentage points or specificity by 2.3 points. Reusing those images across three seeds measures variation in fitting on this split. It leaves uncertainty about performance on new patients and hospitals. The small Montgomery holdout makes subgroup estimates particularly uncertain.

The generator diagnostics describe pixel proximity and diversity, not disease realism. Absence of exact copied pixels would not rule out memorization, and diverse outputs would not prove diagnostic fidelity. No clinical-reader study, external patient-level test cohort, privacy attack, diffusion comparison or architecture search was performed. These are limits of this completed comparison rather than measurements supplied by related papers.

## 6. Conclusion

All nine DCGAN fits produced repetitive patterns with no convincing chest anatomy in the inspected grids. At the middle training budget, the classifier detected more TB-labelled images after generated examples were added, but it also classified more normal images as positive. At the smallest and largest budgets, duplication achieved higher mean sensitivity. For this implementation, a favorable result at one operating point provided insufficient evidence that the generated images contained useful TB features.

## Availability and declarations

**Code and results.** The [archived study revision](https://github.com/xt67/AURORA/tree/6b24a7a/paper/publication_v2) contains the results for all 36 classifier fits, the generator diagnostics, the saved grids from all nine fits and the artifact verification summary. The [execution code](https://github.com/xt67/AURORA/tree/c915a7b) records preprocessing and training settings. Source-level manifests, checkpoints and individual predictions are held locally. A [reconstruction script](https://github.com/xt67/AURORA/blob/master/scripts/reconstruct_publication_screen.py) recovers the candidate pairs and the study split from separately obtained source PNGs. It checks the input hashes and the identities and distances of all flagged pairs.

**Data sources and ethics.** The National Library of Medicine, National Institutes of Health, Bethesda, Maryland, USA, provides these de-identified collections in collaboration with the Montgomery County Department of Health and Human Services, Maryland, USA, and Shenzhen No. 3 People's Hospital, Guangdong Medical College, Shenzhen, China [@jaeger2014; @screening2014; @candemir2014]. The [collection notices](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/index.html) direct researchers to obtain images from the providers and request that investigators keep the source data within their research group. The repository distributes aggregate measurements and generated examples. The providers report ethics exemptions at the originating institutions and NIH exemption 5357 for dataset use and public release. This secondary analysis involved no recruitment, intervention or patient contact. No separate institutional ethics determination is claimed for AURORA.

**Authorship and correspondence.** Rayan Rahman is the sole author. [rayanrahman088@gmail.com](mailto:rayanrahman088@gmail.com) · [ORCID 0009-0009-5888-3604](https://orcid.org/0009-0009-5888-3604).

**Funding and competing interests.** This work received no funding. The author declares no competing interests.

**AI assistance.** Codex and prompts from the PaperOrchestra software assisted with outlining and drafting. Codex also assisted with implementation, analysis and manuscript revision. The reported values derive from the archived experiments.
