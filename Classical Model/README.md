# Classical Machine Learning for Hindustani Vocal Ornament Segmentation

## Project Versions

The project was developed through five major versions:

- **v1 – HMM and GBM:** Establishes the initial classical ML approach using Gaussian Mixture Model–based HMMs and Gradient Boosting Machines for ornament recognition and temporal segmentation.
- **v2 – Stacked Model:** Explores combining multiple model outputs through a stacking-based architecture to improve the frame-level predictions and subsequent segmentation.
- **v3 – Plateau Features:** Experiments with pitch-plateau and related contour features to improve the detection of ornament regions.
- **v4 – Adding Chroma Features:** Introduces chroma-based spectral features alongside the existing pitch and acoustic features to improve ornament discrimination.
- **v5 – Final Model:** Combines pYIN pitch tracking, fine-chroma and temporal contour features, a gradient-boosted frame classifier, explicit-duration HSMM decoding, and a segment-level verifier with candidate refinement.

---

# v5 – Final Model

## 1. Project Overview

This project implements a classical machine-learning pipeline for detecting and segmenting six types of Hindustani vocal ornaments in the Raga Ornamentation Dataset (ROD).

The model performs seven-class frame-level classification:

| Label | Ornament |
|---|---|
| `none` | Background / no ornament |
| `K` | Kan |
| `H` | Nyas svar |
| `Me` | Meend |
| `G` | Gamak |
| `Mu` | Murki |
| `An` | Andolan |

The objective is not only to identify the ornament present at each time frame, but also to convert these predictions into meaningful segments with an ornament class, start time, and end time.

The final pipeline uses no neural networks. It combines hand-engineered audio features, Histogram Gradient Boosting, explicit-duration HSMM decoding, and a segment-level verification stage.

## 2. Dataset and Experimental Setup

The model uses the ROD dataset, containing 204 annotated audio recordings.

The recordings are divided at the recording level into:

- Training: 134 recordings
- Validation: 27 recordings
- Testing: 43 recordings

The audio is processed at 22.05 kHz, with a hop length of 441 samples, giving 50 feature frames per second.

The development recordings (training and validation) are used for cross-validation, model fitting, and parameter tuning. The test recordings are held out for final evaluation.

## 3. Overall Pipeline

The final model follows this sequence:

```text
Input Audio and Annotations
          |
          v
Audio Preprocessing and Label Mapping
          |
          v
pYIN Pitch Tracking + Mel Spectrogram + RMS
          |
          v
Data Validation and Silence Trimming
          |
          v
Pitch Contour and Temporal Feature Extraction
          |
          v
Fine-Chroma Feature Extraction
          |
          v
Histogram Gradient Boosting Classifier
          |
          v
Out-of-Fold Frame Probabilities
          |
          v
Explicit-Duration HSMM Decoding
          |
          v
Candidate Segment Generation
          |
          v
Segment-Level Feature Extraction
          |
          v
Segment-Level Verifier
          |
          v
Thresholding, Merging and Boundary Refinement
          |
          v
Final Ornament Segments
          |
          v
Evaluation Across Nine Conditions
```

## 4. Cell-by-Cell Explanation

The following explains the purpose of every cell in the final notebook, in notebook order.

### Cell 1 – Notebook Introduction (Markdown)

Introduces the task, identifies the main components of the final classical ML pipeline, and defines the frame-level and segment-level evaluation conventions.

### Cell 2 – Setup (Markdown)

Marks the beginning of the setup section, where the required Python libraries and model configuration are prepared.

### Cell 3 – Import Libraries and Define Configuration (Code)

Imports the required libraries for numerical processing, audio analysis, machine learning, plotting, and HSMM decoding, and defines global parameters such as the random seed, audio sampling rate, pYIN settings, validation fraction, number of cross-validation folds, and number of model bags.

### Cell 4 – Load ROD Data and Extract Initial Audio Features (Code)

Locates the ROD dataset, reads and maps the annotation labels into the seven target classes, extracts pYIN pitch, voicing probability, mel-spectrogram, and RMS features from each recording, caches the extracted features, and constructs frame-level labels aligned with the audio.

### Cell 5 – Validate Dataset and Summarise Splits (Code)

Checks that recordings do not overlap across the training, validation, and test splits, verifies consistency between segment annotations and frame labels, and displays the recording counts, durations, and ornament distributions for each split.

### Cell 6 – Trim Silent Audio Regions (Code)

Uses RMS-based loudness information to identify and remove unnecessary silent edges while preserving annotated ornament regions and maintaining the alignment between audio features, labels, and segment timestamps.

### Cell 7 – Create the Dataset Representation (Code)

Defines the `SegData` class and organises the processed recordings into a structured dataset object containing the training, validation, and test tracks, recording identifiers, frame rate, and feature dimensions.

### Cell 8 – Metrics (Markdown)

Introduces the evaluation section, which contains the functions used to measure frame-level classification and segment-level detection performance.

### Cell 9 – Segment Matching and Evaluation Functions (Code)

Implements functions for converting consecutive frame labels into segments, calculating temporal Intersection over Union (IoU), matching predicted segments with ground-truth segments, and computing segment-level precision, recall, F1-score, and other evaluation statistics.

### Cell 10 – Segment-Level Scores and Confidence Intervals (Code)

Calculates micro and macro segment-level F1-scores, per-class performance, and recording-level bootstrap confidence intervals, while also checking that ground-truth segments achieve perfect scores when evaluated against themselves.

### Cell 11 – Frame-Level Evaluation and Collar Metrics (Code)

Implements frame-level evaluation functions and a temporal-collar metric that allows predictions within a specified time tolerance of the ground truth to receive credit, providing a more boundary-tolerant measure of frame classification performance.

### Cell 12 – Features (Markdown)

Introduces the feature-engineering section, where pitch-contour, temporal-context, spectral, and chroma-based features are constructed.

### Cell 13 – Pitch Contour and Base Feature Extraction (Code)

Processes the pYIN pitch track by handling unvoiced gaps and smoothing the contour, then extracts pitch-related statistics such as pitch range, slope, oscillation, and other contour characteristics at multiple temporal scales, along with mel-spectral shape features.

### Cell 14 – Additional Temporal and Context Features (Code)

Constructs additional features describing local pitch behaviour, longer-term pitch movement, alternative pitch representations, trajectory patterns, and information from neighbouring time frames to provide the classifier with temporal context.

### Cell 15 – Fine-Chroma Feature Extraction (Code)

Computes a 120-bin chroma representation from the audio spectrum, normalises the chroma values, caches the resulting features, and derives pitch-centred chroma features that describe the spectral distribution relative to the current estimated fundamental frequency.

### Cell 16 – Models (Markdown)

Introduces the model-building section, which contains the temporal decoding model, frame classifier, and segment-level verification pipeline.

### Cell 17 – Explicit-Duration HSMM Implementation (Code)

Implements the Hidden Semi-Markov Model by estimating class-transition probabilities and class-specific duration distributions from development data, then decoding frame-level evidence into temporally coherent ornament sequences while accounting for the expected duration of each class.

### Cell 18 – Frame-Level Histogram Gradient Boosting Classifier (Code)

Implements recording-level cross-validation, trains Histogram Gradient Boosting classifiers using the extracted features, handles class imbalance through controlled sampling and optional weighting, and generates out-of-fold and test-set class probabilities using the configured model seeds.

### Cell 19 – HSMM Parameter Tuning and Decoding (Code)

Converts classifier probabilities into emission scores, tunes the HSMM emission and duration weights along with class-specific biases using development data, and evaluates the resulting temporally decoded predictions on the held-out test recordings.

### Cell 20 – Candidate Generation and Segment-Level Verification (Code)

Generates possible ornament segments from multiple sources, extracts segment-level pitch, temporal, contextual, and geometric features, trains a verifier using cross-validated predictions, and applies class-specific thresholds, non-maximum suppression, candidate merging, and boundary refinement to produce the final segment predictions.

### Cell 21 – Results (Markdown)

Introduces the results section, where the model is evaluated under different singer and raga conditions.

### Cell 22 – Define Singer and Raga Evaluation Groups (Code)

Identifies the singer and raga associated with each recording and constructs nine experimental train-test conditions, including the official split, within-singer evaluation, cross-singer evaluation, and cross-raga evaluation.

### Cell 23 – Run Experiments and Generate Evaluation Tables (Code)

Runs the complete frame-classification, HSMM, and segment-verification pipeline for each of the nine experimental conditions, calculates frame-level and segment-level F1-scores with confidence intervals and per-class results, and saves the final evaluation tables as CSV files.

### Cell 24 – Truth vs Prediction (Markdown)

Introduces the qualitative visualisation section, which compares the ground-truth annotations with the predictions generated by the frame classifier and the final segment-level verifier.

### Cell 25 – Plot Ground Truth and Predicted Segments (Code)

Selects representative recording intervals and plots their pitch contours, ground-truth ornament labels, frame-classifier predictions, and final verifier predictions to visually inspect the segmentation quality and boundary errors.

---

## 5. Model Architecture

The final model has three main learning and decoding stages.

### Stage 1 – Frame-Level Classification

The extracted audio features are supplied to a Histogram Gradient Boosting classifier, which predicts the probability of each of the seven classes at every time frame.

Five-fold cross-validation is performed at the recording level to obtain out-of-fold predictions for the development recordings. Predictions from three model seeds are averaged to reduce variability.

### Stage 2 – Temporal Decoding using HSMM

The frame classifier produces independent frame-level probabilities, which can result in rapidly changing predictions and fragmented ornament regions.

The explicit-duration HSMM addresses this by incorporating:

- Class-transition probabilities.
- Initial class probabilities.
- Class-specific duration distributions.
- Frame-level emission probabilities.

This produces temporally more consistent class sequences and converts frame predictions into candidate ornament segments.

### Stage 3 – Segment-Level Verification

The HSMM output is used to generate candidate segments, along with candidates from other prediction sources and posterior regions.

A separate segment-level verifier evaluates each candidate using features describing its pitch behaviour, duration, local context, and geometry.

The verifier is followed by:

- Class-specific threshold selection.
- Non-maximum suppression to remove redundant overlapping predictions.
- Candidate merging to recover events split into nearby fragments.
- Boundary refinement to improve the predicted onset and offset.

The output is a set of final ornament segments with their predicted classes and timestamps.

## 6. Model Selection and Evaluation

The development recordings are used for cross-validation and parameter tuning, while the test recordings are kept separate for final evaluation.

The notebook evaluates nine conditions:

1. Both singers using the official split.
2. Intra-singer evaluation for Singer 1.
3. Intra-singer evaluation for Singer 2.
4. Training on Singer 1 and testing on Singer 2.
5. Training on Singer 2 and testing on Singer 1.
6. Singer 1: Bageshree to Bhoopali.
7. Singer 1: Bhoopali to Bageshree.
8. Singer 2: Bhairav to Bhoopali.
9. Singer 2: Bhoopali to Bhairav.

For each condition, the notebook reports:

- Frame-level micro F1.
- Frame-level micro F1 with a ±200 ms collar.
- Segment-level micro F1.
- Segment-level macro F1.
- Segment-level confidence intervals.
- Per-class segment F1-scores.

The results are saved in `final_results.csv` and `final_results_per_class.csv`.

## 7. Output

The final system produces:

- Frame-level class probabilities.
- Temporally decoded HSMM predictions.
- Candidate ornament segments.
- Verified and refined final ornament segments.
- Frame-level and segment-level evaluation metrics.
- Per-class performance tables.
- Qualitative plots comparing ground truth and predictions.

The main prediction output represents each detected ornament as a class label together with its start and end timestamps.

## 8. Limitations

- The performance of the model is affected by the imbalance in the ornament classes, particularly for less frequent ornaments.
- Short and rapidly changing ornaments can be difficult to distinguish and segment accurately.
- The quality of the final segmentation depends on both candidate generation and the segment verifier.
- Cross-singer and cross-raga conditions are more challenging because pitch behaviour and ornament characteristics can vary across recordings.
- Boundary errors can occur even when the frame-level class prediction is correct.

## 9. Summary

The final v5 implementation combines pitch-based, spectral, and temporal features with a Histogram Gradient Boosting classifier, explicit-duration HSMM decoding, and a segment-level verifier. Rather than relying only on frame-wise predictions, the pipeline explicitly models temporal structure and evaluates complete candidate segments before producing the final ornament boundaries.

The notebook also evaluates generalisation across different singers and ragas through nine experimental conditions, providing both quantitative