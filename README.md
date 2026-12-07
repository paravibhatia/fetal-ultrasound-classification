# Beyond Accuracy: Fetal Ultrasound Plane Classification

**Deep Learning | Medical Image Classification | Model Calibration | Explainable AI**

A research project investigating the reliability of deep learning models for fetal ultrasound plane classification, with a focus on classification accuracy, uncertainty estimation, calibration, scanner generalisation, and the impact of pretrained models.

Rather than evaluating models solely on accuracy, this project explores whether their predictions remain reliable when faced with unfamiliar ultrasound scanners, ambiguous anatomical views, and changes in imaging conditions.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Project Architecture](#project-architecture)
- [Classification Tasks](#classification-tasks)
- [Models Evaluated](#models-evaluated)
- [Image Preprocessing](#image-preprocessing)
- [Data Augmentation](#data-augmentation)
- [Uncertainty Estimation and Calibration](#uncertainty-estimation-and-calibration)
- [Cross-Scanner Generalisation](#cross-scanner-generalisation)
- [Explainable AI](#explainable-ai)
- [Results](#results)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [Repository](#repository)
- [Acknowledgements](#acknowledgements)

## Overview

Fetal ultrasound examinations generate numerous images that need to be examined and classified into standard anatomical planes. Manually sorting these images can be time-consuming and requires trained medical professionals.

This project investigates the use of convolutional neural networks (CNNs) and vision-language foundation models to automate fetal ultrasound plane classification.

The study uses the publicly available **FETAL_PLANES_DB** dataset and evaluates multiple deep learning architectures under a patient-level data-splitting protocol.

The central objective is to understand not only how accurately a model classifies ultrasound images, but also:

- How confidently it makes predictions.
- Whether its confidence scores reflect actual correctness.
- How well it generalises to previously unseen ultrasound scanners.
- Whether its predictions focus on relevant anatomical regions.
- How ImageNet pretraining compares with training from scratch and domain-specific foundation models.

## Problem Statement

Deep learning models can achieve high classification accuracy on medical imaging datasets, but high accuracy does not necessarily indicate that their predictions are reliable.

Models may become overconfident when encountering unfamiliar imaging conditions or scanners. They may also learn correlations between image appearance and labels rather than meaningful anatomical features.

This project addresses these concerns through a systematic comparison of CNN architectures, calibration techniques, uncertainty estimation methods, cross-scanner evaluation, and explainability approaches.

## Dataset

The project uses **FETAL_PLANES_DB**, a publicly available fetal ultrasound dataset.

**Dataset source:** [FETAL_PLANES_DB on Zenodo](https://zenodo.org/records/3904280)

| Dataset characteristic | Details |
|---|---|
| Total images | 12,400 |
| Patients | 1,792 |
| Image type | Grayscale ultrasound images |
| Ultrasound scanners | Six machines represented in the original dataset |
| Clinical setting | BCNatal, Barcelona |
| Main classification classes | 6 |
| Brain sub-plane classes | 3 |

### Main Classification Labels

The six primary categories are:

1. Fetal Abdomen
2. Fetal Brain
3. Fetal Femur
4. Fetal Thorax
5. Maternal Cervix
6. Other

Fetal brain images are further divided into three anatomical sub-planes:

- Trans-thalamic
- Trans-cerebellar
- Trans-ventricular

### Data Splitting

The official patient-level split was retained to prevent images from the same patient from appearing across training and testing sets.

For the six-class task:

| Split | Images |
|---|---:|
| Training | 6,214 |
| Validation | 915 |
| Testing | 5,271 |

For the three-class brain sub-plane task:

| Split | Images |
|---|---:|
| Training | 1,340 |
| Validation | 203 |
| Testing | 1,406 |

The validation patients were separated before augmentation was applied.

## Project Architecture

The classification system follows a two-stage approach.

**Stage 1: Six-Class Classification**

An ultrasound image is classified into one of the six primary anatomical categories.

**Stage 2: Brain Sub-Plane Classification**

If Stage 1 identifies the image as Fetal Brain, it is passed to a second classifier that distinguishes between trans-thalamic, trans-cerebellar, and trans-ventricular planes.

```text
             Ultrasound Image
                    |
                    v
             Image Preprocessing
                    |
                    v
           Stage 1: CNN Classifier
                    |
          +---------+----------+
          |         |          |
          v         v          v
       Abdomen    Femur     Thorax
          |
          +------ Other Classes
                    |
              If Fetal Brain
                    |
                    v
           Stage 2: Brain Classifier
                    |
          +---------+----------+
          |         |          |
          v         v          v
    Trans-Thalamic  Trans-   Trans-
                    Cerebellar Ventricular
```

The two-stage design separates broad anatomical classification from the more challenging task of identifying specific brain sub-planes.

## Models Evaluated

Three ImageNet-pretrained CNN architectures were evaluated:

| Model | Description |
|---|---|
| ResNet-50 | Uses residual connections to support deeper network training |
| DenseNet-121 | Uses dense connections to encourage feature reuse |
| EfficientNet-B0 | Uses compound scaling for computational efficiency |

All three models were fine-tuned using the fetal ultrasound dataset.

Additional comparisons included:

**1. ScratchCNN**

A compact VGG-style CNN trained from random initialisation without pretrained weights. It was used to investigate the contribution of ImageNet pretraining.

**2. FetalCLIP**

A fetal-ultrasound vision-language foundation model pretrained on paired ultrasound images and clinical text. It was evaluated using zero-shot classification, linear probing, and fine-tuning.

## Image Preprocessing

The preprocessing pipeline was designed to standardise ultrasound images while retaining relevant anatomical information.

The major steps included:

- Loading images in grayscale.
- Resizing images to 224 × 224 pixels while preserving aspect ratio through letterboxing.
- Detecting the ultrasound scan sector using image filtering and morphological operations.
- Removing irrelevant background regions outside the detected scan sector.
- Replicating the grayscale channel into three channels to match pretrained CNN input requirements.
- Normalising images using ImageNet mean and standard deviation.

## Data Augmentation

Three augmentation configurations were compared:

**1. No Augmentation**

The original preprocessed training images were used without additional transformations.

**2. Generic Augmentation**

Included geometric transformations such as horizontal flipping, rotation, scaling, and translation, along with brightness and contrast adjustments.

**3. Ultrasound-Aware Augmentation**

Included geometric transformations and intensity variations designed to simulate ultrasound imaging conditions, such as:

- Speckle noise simulation.
- Depth-dependent gain variation.
- Gamma adjustment.
- Resolution degradation.

This comparison helped investigate whether augmentation strategies designed specifically for ultrasound images improve model performance and reliability.

## Uncertainty Estimation and Calibration

An important part of this research was investigating how reliable the models' confidence scores were.

### Monte Carlo Dropout

Monte Carlo dropout was used to estimate predictive uncertainty by performing multiple stochastic forward passes and examining the variation in predictions.

Predictive entropy was used to rank predictions by uncertainty.

This enabled selective prediction, where the model can abstain from making predictions on its least confident samples.

For the selected six-class model, withholding the least confident 20% of predictions increased accuracy on the remaining 80% to **98.36%**.

### Temperature Scaling

Post-hoc temperature scaling was applied to calibrate model confidence.

A scalar temperature parameter was fitted using the validation set to adjust the predicted probability distribution without changing the predicted class.

Calibration performance was evaluated using Expected Calibration Error (ECE).

The experiments demonstrated that the models were generally overconfident before calibration, particularly on the more difficult brain sub-plane classification task.

## Cross-Scanner Generalisation

Medical imaging models can perform differently across ultrasound machines because of variations in image quality, acquisition settings, and scanner characteristics.

To investigate this, a leave-machine-out evaluation was conducted.

Each scanner was excluded entirely from training and validation in turn, and the resulting model was evaluated on images from that unseen scanner.

The experiment revealed uneven generalisation:

| Held-out scanner | Accuracy drop |
|---|---:|
| Aloka | 8.23 percentage points |
| Voluson E6 | 2.91 percentage points |
| Voluson S10 | -0.09 percentage points |
| Unspecified | 0.00 percentage points |

The results highlight the importance of evaluating medical imaging models on data from scanners that were not represented during training.

The Aloka result requires careful interpretation because scanner identity and class composition are correlated in this dataset, particularly for the Other category.

## Explainable AI

To investigate which image regions influenced model predictions, four attribution methods were evaluated.

| Method | Purpose |
|---|---|
| Grad-CAM | Highlights image regions influencing a CNN prediction |
| Grad-CAM++ | Provides refined class-discriminative localisation |
| Occlusion Sensitivity | Measures prediction changes when image regions are hidden |
| Integrated Gradients | Attributes prediction contributions to individual input pixels |

These methods provided complementary perspectives on model attention.

The analysis broadly indicated that predictions were grounded in anatomical scan regions, while some misclassified examples showed weaker localisation within the relevant scan area.

## Results

### Stage 1: Six-Class Classification

The selected configuration was **ResNet-50 without augmentation**.

| Metric | Result |
|---|---:|
| Test Accuracy | **94.21%** |
| Macro-F1 | 93.68% |
| Balanced Accuracy | 94.73% |
| Raw ECE | 0.0447 |
| Calibrated ECE | 0.0095 |

Withholding the least confident 20% of predictions using Monte Carlo dropout entropy increased accuracy on the retained predictions to **98.36%**.

### Stage 2: Brain Sub-Plane Classification

The selected configuration was **DenseNet-121 with ultrasound-aware augmentation**.

| Metric | Result |
|---|---:|
| Test Accuracy | **84.42%** |
| Macro-F1 | 83.66% |
| Balanced Accuracy | 83.71% |
| Raw ECE | 0.1101 |
| Calibrated ECE | 0.0549 |

The brain sub-plane task was more challenging because it required distinguishing between anatomically similar ultrasound views.

### Comparison with FetalCLIP

The domain-specific FetalCLIP model was evaluated at different adaptation levels.

| Configuration | Stage 1 Accuracy | Stage 2 Accuracy |
|---|---:|---:|
| Selected CNN | 94.21% | 84.42% |
| FetalCLIP Zero-Shot | 94.37%* | 69.63% |
| FetalCLIP Linear Probe | 92.45% | 79.45% |
| FetalCLIP Fine-Tuned | 95.31% | 83.64% |
| FetalCLIP Fine-Tuned + TTA | 95.47% | 84.14% |
| FetalCLIP + TTA + MC + TS | **95.52%** | 84.14% |

*TThe Stage 1 zero-shot result covers five classes because the Other class has no corresponding natural-language description. It is therefore not a directly equivalent six-class comparison.*

TTA refers to Test-Time Augmentation, MC to Monte Carlo Dropout, and TS to Temperature Scaling.

## Key Findings

The experiments produced several important findings:

1. **Accuracy is not enough:** High classification accuracy does not necessarily mean that a model's confidence is reliable.

2. **Calibration matters:** Temperature scaling substantially reduced overconfidence, particularly for the more difficult brain sub-plane task.

3. **Scanner generalisation is uneven:** Models trained on images from multiple scanners can still struggle when a scanner is entirely excluded from training.

4. **Pretraining provides an advantage:** The ImageNet-pretrained CNNs outperformed the compact CNN trained from scratch in both classification tasks.

5. **Foundation models show promising transfer:** FetalCLIP performed competitively even without task-specific training on the easier classification task, while fine-tuning improved its performance.

6. **Explainability provides additional insight:** Multiple attribution methods helped examine whether predictions were influenced by relevant anatomical regions.

## Limitations

The results should be interpreted within the scope of the experimental setup.

- The dataset is based on images collected at a single clinical centre.
- The Wikipedia-style breadth of clinical populations is not represented; external hospital validation was not performed.
- The leave-machine-out experiment was conducted using one architecture and the Stage 1 task.
- Scanner identity and class composition are confounded in parts of the dataset.
- All configurations were evaluated using a single training run, so run-to-run variation was not established.
- The evaluation results do not establish clinical readiness or replace expert interpretation.

## Future Scope

Potential directions for further research include:

- Evaluating the models on external datasets from different hospitals.
- Extending leave-machine-out testing across architectures and brain sub-plane classification.
- Repeating experiments across multiple random seeds.
- Improving uncertainty estimation under scanner and dataset shifts.
- Investigating lightweight models for efficient inference.
- Exploring additional domain-specific foundation models.
- Expanding explainability analysis across larger sets of correctly and incorrectly classified images.

## Repository

**GitHub Repository:**  
https://github.com/paravibhatia/fetal-ultrasound-classification

**Dataset:**  
https://zenodo.org/records/3904280

---

## Acknowledgements

This project was carried out as a collaborative research effort at SVKM's NMIMS School of Technology Management & Engineering, Indore.

**Contributors:**
- Paravi Bhatia
- Manvi Garg
- Aashi Mishra

**Supervisor:** Jayesh Gangrade

---

**Disclaimer:** This project is intended for academic and research purposes only. It is not a clinically validated diagnostic system and should not be used to make medical decisions.
