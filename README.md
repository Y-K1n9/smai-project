# smai-project
### Yogesh Krishna(2024102035), Diddigi Srivatsa(2025122009)

Course project for Statistical Methods in AI on **Raga Ornament Detection**: every frame of a Hindustani vocal recording (ROD dataset) is labelled as no ornament or one of six ornaments (K, H, Me, G, Mu, An). We apply the FDY-CRNN framework of Nam et al. (2022) and compare it with the ED-TCN baseline of Kumar et al. (2025), and we also built a classical machine learning pipeline using HistGBM + HSMM.

## Directory Structure

- **`Deep Learning Model/`**: the deep learning side. Data preparation, FDY-CRNN (our final deep model), Attention Residual U-Net and CultureMERT notebooks, with their saved results. Start with the README in that folder.
- **`Classical Model/`**: the classical machine learning side (pitch and chroma features, gradient boosting, HSMM decoding, segment verifier). The notebooks of every version and the final model are here. Start with the README in that folder.
- **`Raga_Ornament_Detection_using_FDY_CRNN.pdf`**: the report of the deep learning study.
- **`Classical Raga Ornamentation Detection.pdf`**: the report of the classical model.
- **`2024102035_2025122009_SMAI_Course_Project_Presentation.pptx`**: the course project presentation (both approaches).

## File structure

```
smai-project/
├── README.md
├── Raga_Ornament_Detection_using_FDY_CRNN.pdf
├── Classical Raga Ornamentation Detection.pdf
├── 2024102035_2025122009_SMAI_Course_Project_Presentation.pptx
├── Deep Learning Model/
│   ├── README.md
│   ├── smai-data-prep.ipynb
│   ├── smai-fdycrnn-tuning-final-with-results.ipynb
│   ├── smai-unet-experiments-all-with-results.ipynb
│   └── smai-culturemert-with-results.ipynb
└── Classical Model/
    ├── README.md
    └── classical notebooks (v1 to v4 and classical_final.ipynb)
```
