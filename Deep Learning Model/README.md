# smai-project: Deep Learning Model
### Yogesh Krishna(2024102035), Diddigi Srivatsa(2025122009)

We present our study for the Statistical Methods in AI course project, which applies the Frequency Dynamic Convolutional Recurrent Neural Network (FDY-CRNN) framework developed by Nam et al. (2022) for sound event detection (SED) on Raga Ornament Detection task. We compare the FDY-CRNN model with the Encoder-Decoder Temporal Convolutional Network (ED-TCN) baseline established by Kumar et al. (2025).

## Task and evaluation

Every frame of a recording of the ROD dataset gets one of 7 classes: none, K (kanswar), H (holding note), Me (meend), G (gamak), Mu (murki) or An (andolan). The models are trained and tested on the 9 experiments of Table II of the ROD paper (both singers together, each singer alone, singer to singer, raga to raga). Scores are the micro F1 of the ED-TCN baseline's frame metric (with the ±200 ms collar, and without a collar), on trimmed and on whole recordings, so that they are comparable with the baseline.

## Deep learning models

- **FDY-CRNN** (final model): log-mel spectrogram, seven convolution blocks with frequency-dynamic convolutions, two Bi-GRU layers and 7 class scores per time step; settings searched with Optuna, and an ablation against the same CRNN without dynamic convolutions.
- **Attention Residual U-Net**: 10-s tiles of the CQT with the RMVPE pitch contour as a second channel, residual blocks with attention gates, elastic deformation as augmentation.
- **CultureMERT** (MERTech): the pretrained CultureMERT-TA-95M encoder fine-tuned on the 24 kHz waveform with MERTech's multi-task heads.
- **ED-TCN** (baseline of the ROD authors): its scores and trained model are used for the comparison.

All of them use the same splits, the same ground truth and the same metric, and write one score per experiment.

## Notebooks, in the order in which they are run

1. **`smai-data-prep.ipynb`**: makes the cache (`ROD_tracks.pkl`) that the model notebooks read: labels, 216-bin CQT and RMVPE pitch contour of every ROD recording. Runs locally on a GPU; needs the ROD dataset, the RMVPE weights (`rmvpe.pt`) and the base label cache. OHV (Part B) was tried and not used, and Part C (splitting at silences) is not used either, so that the results stay comparable with the ED-TCN model of the ROD authors.
2. **`smai-fdycrnn-tuning-final-with-results.ipynb`**: FDY-CRNN, the final model: Optuna search, test, all 9 experiments, ablation and Grad-CAM.
3. **`smai-unet-experiments-all-with-results.ipynb`**: Attention Residual U-Net trained and tested on all 9 experiments with the best configuration of its Optuna search.
4. **`smai-culturemert-with-results.ipynb`**: MERTech with the CultureMERT-TA-95M encoder, fine-tuned on the 24 kHz waveform: small search, long run, all 9 experiments.

Each model notebook goes from the cache to the results, can resume after a Kaggle session cut-off, and keeps its saved outputs. Inputs: the cache (on Kaggle attach it as a dataset, locally set `PITCH_CACHE`), and the audio where a notebook needs it (dataset `rod-audio-tape`, or `FDY_AUDIO_DIR` / `UNET_AUDIO_DIR` / `ROD_AUDIO_DIR`). The comparison with the ED-TCN of the ROD authors needs their `best_model.keras` (dataset `rod-paper-model`, or the `*_PAPER_MODEL` variable) and is skipped if it is missing.

## FDY-CRNN notebook's sections:

- **1. GPU runtime check**: checks that a GPU is available.
- **2. Load the labels**: reads which part of every recording is an ornament, and which of the 7 classes it is (none, K, H, Me, G, Mu, An).
- **2b. The experiment splits**: decides which recordings are used for training, validation and testing in each of the 9 experiments.
- **2c. Which experiment to tune on**: chooses the experiment on which the settings are searched.
- **3. The audio of the recordings**: finds and loads the audio files.
- **4. Remove silence**: cuts out leading and ending silence portions from each recording.
- **5. Input: the log-mel spectrogram**: Creates a log-mel spectrogram, shifted so that every singer's base note (Sa) sits at the same height.
- **5. Cutting every recording into 10-second segments**: splits long recordings into equal pieces the network can take, moving a cut so that an ornament is not chopped in half.
- **6. Loss: the asymmetrical focal loss**: the loss function the network tries to lower while training; it pays extra attention to hard and rare frames.
- **7. Evaluation metrics**: how we score a model, frame by frame, with precision, recall and F1.
- **7b. The metric of `train_TCN.ipynb`**: the same scoring (with the 200 ms tolerance) as the ED-TCN notebook, so that the two models can be compared fairly.
- **8. Model**: the network itself: convolution layers whose filters change with frequency, then a recurrent (Bi-GRU) layer, then 7 scores per time step.
- **9. Data augmentation: elastic deformations**: an optional trick that randomly stretches and squeezes the training examples so the model sees more variety.
- **9b. The augmentation of `train_TCN.ipynb`**: the baseline's own trick: an extra copy of the segments with the Mu ornament, with some frequency bands blanked out.
- **10. Overlap-tile strategy**: how a recording of any length is predicted in overlapping pieces and stitched back together.
- **11. Decoding: watershed and argmax**: two ways to convert class confidences into final ornament labels (pick the most likely class, or form clean segments).
- **11b. Metrics logged every epoch**: the scores that are printed after every training round to follow progress.
- **12. Training of one trial**: the training loop: feed batches, compute the loss, update the weights, keep the best round on validation.
- **13. Search space, timing, and the study**: the settings that Optuna tries (40 combinations) and how long that takes.
- **14. Results: every trial, the top 3, and the choice**: all trials compared on validation data, and the setting we pick.
- **15. Final: the chosen configuration on the test recordings**: the picked model is scored once on the test recordings, alone and as an ensemble of the 5 best.
- **15b. The same model on the whole test recordings**: the same test, but without cutting away the silence.
- **15c. The paper's model next to ours and the ground truth**: plots of ED-TCN, FDY-CRNN and the true labels on a few test recordings.
- **16. All 9 experiments**: the chosen setting run on all 9 experiments, giving one score per experiment.
- **16b. Ablation**: the same network without the frequency-dependent filters, to see what they add.
- **16c. Grad-CAM**: heat maps that show which parts of the spectrogram each model looks at.
- **Notes**: the choices and settings (post-processing, training, input, environment variables).
