# Uncertainty-Aware Multimodal Gas Detection

## Project Overview

This project presents an uncertainty-aware multimodal deep-learning system for gas-condition classification. It combines measurements from seven MQ gas sensors with thermal images to improve classification performance and investigate reliable predictions under uncertain input conditions.

The system uses two separate deep-learning models:
- **Sensor MLP:** Processes measurements from seven MQ gas sensors.
- **Thermal CNN:** Extracts features from 128 × 128 RGB thermal images.

Monte Carlo Dropout is used to estimate predictive uncertainty. These uncertainty estimates are investigated through different fusion strategies, including predictive entropy, mutual information, and predictive variance.

## Dataset

The dataset is based on the multimodal gas detection
study by Narkhede et al. (2021).

The original dataset contains 6,400 paired samples
from seven gas sensors and a thermal camera.

The source paper states that the dataset is available
upon request from the corresponding authors.

Dataset files are not included in this repository.
The required data should be placed in the
`MultimodalGasData` folder before running the notebook.

The dataset contains 6,400 paired samples belonging to four classes:

- NoGas
- Perfume
- Smoke
- Mixture

Each class contains 1,600 samples.

The dataset is divided into three subsets:

| Dataset | Number of Samples |
|---|---:|
| Training | 4,096 |
| Validation | 1,024 |
| Testing | 1,280 |

The sensor modality contains seven MQ sensors: MQ2, MQ3, MQ5, MQ6, MQ7, MQ8, and MQ135.

## Methodology

The project investigates the following approaches:

1. Sensor-only classification.
2. Thermal-image-only classification.
3. Equal-weight multimodal fusion.
4. Uncertainty-aware multimodal fusion.
5. Monte Carlo Dropout for predictive uncertainty estimation.
6. Probability calibration using ECE, Brier Score, and NLL.
7. Robustness evaluation under noisy, faulty, and missing input conditions.

## Experimental Results

The main clean-test results are presented below:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Sensor Only | 89.45% | 0.8943 |
| Thermal Only | 90.00% | 0.8985 |
| Equal Average Fusion | 93.83% | 0.9375 |
| Entropy-Aware Fusion | 93.75% | 0.9368 |

In the uncertainty-fusion ablation study, predictive-variance fusion achieved the highest accuracy of **93.91%** and a macro-F1 score of **0.9383**.

Entropy-aware fusion also improved probability calibration on the clean test set, reducing ECE from 0.0625 to 0.0167 and NLL from 0.1841 to 0.1395 compared with equal-average fusion.

## Interactive Demo

The project includes a Gradio-based interactive demonstration.

The demonstration allows users to investigate:
- Classification under normal input conditions.
- Sensor noise and zeroed sensor measurements.
- Thermal-image occlusion.
- Missing-modality conditions.
- Predictive uncertainty and multimodal fusion behavior.

https://github.com/user-attachments/assets/59347fe1-8acb-4596-80b7-3ba5c5a3487a

**Note:** The demonstration uses prepared test samples and simulated input faults. It does not receive live measurements from physical gas sensors.

## How to Run
pip install -r requirements.txt

The main implementation is provided as a Jupyter Notebook.

1. Download or clone this repository.
2. Open `YZM5110_Practical_Project.ipynb` in Google Colab.
3. Connect Google Drive.
4. Place the dataset in the required `MultimodalGasData` folder.
5. Install the required dependencies.
6. Execute the notebook cells in order.

## Limitations

- The system performs four-class experimental classification rather than precise chemical identification.
- Evaluation is based on one chronological data split and one random seed.
- External-dataset validation has not been performed.
- Fault conditions are simulated.
- Real-time physical sensor validation has not been conducted.

Therefore, this project should be considered an academic research prototype rather than a certified gas-detection or safety-warning system.

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Gradio
- Google Colab

## References and Attribution

Narkhede, P., Walambe, R., Mandaokar, S.,
Chandel, P., Kotecha, K., and Ghinea, G. (2021).

Gas Detection and Identification Using Multimodal
Artificial Intelligence Based Sensor Fusion.

Applied System Innovation, 4(1), 3.

https://doi.org/10.3390/asi4010003

This project examines the multimodal gas
classification approach from a different
perspective, focusing on uncertainty estimation,
fusion strategies, calibration, and robustness
evaluation.

## Author

**Muhammet Özcan**  
Bursa Technical University  
YZM5110 – Practical Project
