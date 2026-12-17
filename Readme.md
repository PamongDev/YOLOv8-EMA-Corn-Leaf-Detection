# Corn Leaf Infection Detection using YOLOv8 and Efficient Multi-Scale Attention (EMA)

A deep learning research project exploring the integration of **Efficient Multi-Scale Attention (EMA)** into the YOLOv8 architecture for corn leaf infection detection.

This repository provides the model implementation, experimental notebooks, trained checkpoints, evaluation results, and visualizations. It is intended not only to document the research experiments but also to serve as a starting point for further development and experimentation with attention-enhanced object detection models.

## Overview

Corn leaf infections can negatively affect crop health and agricultural productivity. Early detection is important to support monitoring and appropriate disease management.

This project investigates whether integrating Efficient Multi-Scale Attention (EMA) into the Neck component of YOLOv8 can improve feature representation and detection performance.

Three model configurations are implemented and evaluated:

| Model | Description |
|---|---|
| YOLOv8 Non-EMA | Baseline YOLOv8 architecture without EMA modules. |
| YOLOv8 EMA Top-Down | YOLOv8 with EMA modules integrated into the Top-Down pathway of the Neck. |
| YOLOv8 EMA | YOLOv8 with EMA modules integrated into both Top-Down and Bottom-Up pathways of the Neck. |

The experiments use the same general detection task and are designed to compare the effects of different EMA integration strategies.

## Repository Structure

```text
.
├── lib/
│   └── models/
│       ├── assigner.py
│       ├── backbone.py
│       ├── common.py
│       ├── decode.py
│       ├── ema.py
│       ├── head.py
│       ├── loss.py
│       ├── neck.py
│       ├── neck_ema.py
│       ├── predictor.py
│       ├── scales.py
│       ├── setup.py
│       ├── setups.py
│       ├── tal_utils.py
│       ├── yolov8.py
│       ├── yolov8_ema.py
│       └── __init__.py
│
├── notebooks/
│   ├── 01_gathering data.ipynb
│   └── 02_Tunning Model.ipynb
│
├── report/
│   └── Report Detection leaves Corn Disease.xlsx
│
└── result/
    ├── YOLOv8-EMA/
    ├── YOLOv8-EMA-TopDown/
    └── YOLOv8-non EMA/
```

Each directory serves a different purpose:

- **`lib/models/`** — Custom YOLOv8 architecture implementation, including the backbone, neck, detection head, loss functions, prediction utilities, and EMA modules.
- **`notebooks/`** — Jupyter notebooks for dataset preparation, model configuration, training, and experimentation.
- **`report/`** — Supporting experimental report.
- **`result/`** — Trained model checkpoints, training histories, evaluation metrics, prediction samples, and visualization results for each configuration.

## Dataset

The dataset used in this project is available on Kaggle:

**Corn Leaf Infection Dataset**

https://www.kaggle.com/datasets/qramkrishna/corn-leaf-infection-dataset

You can download the dataset directly from Kaggle and prepare it using the data-gathering notebook.

### Dataset Information

The research dataset consists of:

| Category | Number of Images |
|---|---:|
| Healthy (background-only) | 2,000 |
| Infected (with bounding-box annotations) | 2,225 |
| **Total** | **4,225** |

The detection task uses one target class:

- `infected`

Healthy images are treated as background-only samples, while infected images contain bounding-box annotations.

### Dataset Split

The dataset is divided into three subsets:

| Subset | Images |
|---|---:|
| Training | 2,957 |
| Validation | 845 |
| Testing | 423 |
| **Total** | **4,225** |

**Note:** The dataset must be prepared in the format expected by the training notebook and model implementation. Please check the notebook for the required directory structure, annotation format, and preprocessing steps.

The original dataset is not included in this repository. Users should download it from Kaggle and follow the dataset preparation instructions.

## Model Architecture

### 1. YOLOv8 Non-EMA

The baseline model uses the original YOLOv8 architecture implemented in this repository.

It serves as the reference configuration for evaluating the impact of EMA integration.

### 2. YOLOv8 with EMA Top-Down

This configuration integrates two EMA modules into the Top-Down pathway of the Neck.

The modules are placed after selected C2f feature-processing stages to enhance feature representation following multi-scale feature fusion.

### 3. YOLOv8 with EMA Top-Down and Bottom-Up

This configuration extends the previous approach by integrating four EMA modules across the Top-Down and Bottom-Up pathways.

The objective is to investigate how attention mechanisms applied at multiple feature-fusion stages affect detection performance.

### Efficient Multi-Scale Attention (EMA)

EMA is an attention mechanism designed to enhance feature representation through multi-scale information interaction.

The custom implementation is available in:

```text
lib/models/ema.py
```

The Neck integration implementations can be found in:

```text
lib/models/neck_ema.py
```

The complete model configurations are implemented in:

```text
lib/models/yolov8.py
lib/models/yolov8_ema.py
```

## Experimental Setup

The following settings were used in the reported experiments:

| Parameter | Configuration |
|---|---|
| Input Image Size | 640 × 640 |
| Batch Size | 32 |
| Optimizer | AdamW |
| Initial Learning Rate | 0.001 |
| Weight Decay | 0.0005 |
| Learning Rate Scheduler | Cosine Annealing |
| Minimum Learning Rate | 0.00001 |
| Maximum Epochs | 50 |
| Early Stopping Patience | 20 |
| EMA Group Parameter (G) | 8 |

All three configurations are intended to be compared under consistent experimental conditions.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/PamongDev/YOUR-REPOSITORY-NAME.git
cd YOUR-REPOSITORY-NAME
```

Replace `YOUR-REPOSITORY-NAME` with the actual GitHub repository name.

### 2. Prepare the Environment

Create and activate a Python virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

Install the dependencies required by the project.

**Important:** The exact dependency versions should follow the imports and environment used in the notebooks. A `requirements.txt` file can be added to make environment setup reproducible.

### 3. Download the Dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/qramkrishna/corn-leaf-infection-dataset

Extract the dataset and follow the preparation steps in:

```text
notebooks/01_gathering data.ipynb
```

Make sure the dataset paths and annotation files match the configuration expected by the notebook.

### 4. Explore and Train the Models

Open the notebooks using Jupyter Notebook, JupyterLab, or Google Colab.

Recommended execution order:

1. `01_gathering data.ipynb` — Dataset gathering, preparation, and inspection.
2. `02_Tunning Model.ipynb` — Model configuration, training, tuning, and experimentation.

The model implementation is located in `lib/models/`.

**Note:** The notebooks are the primary entry points for reproducing the experiments. Follow the execution cells and configuration settings provided in them.

## Using the Trained Models

Pretrained checkpoints are available in the `result/` directory.

| Model | Checkpoint |
|---|---|
| YOLOv8 Non-EMA | `result/YOLOv8-non EMA/best.pt` |
| YOLOv8 EMA Top-Down | `result/YOLOv8-EMA-TopDown/best.pt` |
| YOLOv8 EMA | `result/YOLOv8-EMA/best.pt` |

These checkpoints represent the best saved weights from their respective experiments.

To perform inference or load a checkpoint, use the corresponding model and prediction workflow implemented in the notebooks and `lib/models/predictor.py`.

The exact loading procedure depends on the model configuration and checkpoint structure. Refer to the notebook implementation to ensure the correct architecture is initialized before loading the weights.

## Experimental Results

Each model directory contains its own training and testing results.

```text
result/
├── YOLOv8-EMA/
├── YOLOv8-EMA-TopDown/
└── YOLOv8-non EMA/
```

The result directories include:

| File | Description |
|---|---|
| `best.pt` | Best saved model checkpoint. |
| `history.json` | Training history and recorded metrics. |
| `history.xlsx` | Training history in spreadsheet format. |
| `loss_curves.png` | Training and validation loss visualization. |
| `map_curve.png` | Mean Average Precision progression. |
| `lr_curve.png` | Learning rate progression. |
| `epoch_time_curve.png` | Training time per epoch. |
| `test/metrics.json` | Evaluation metrics on the test set. |
| `test/single_image_prediction.png` | Example detection visualization. |
| `test/test_per_class_ap50.png` | Per-class AP50 visualization. |
| `test/predictions/` | Additional prediction examples. |

These files allow users to inspect training behavior, evaluate model performance, and compare the different architecture configurations.

## Further Development

This repository can also be used as a foundation for additional experiments and model improvements.

Possible development directions include:

- **Attention Mechanisms:** Experiment with different attention modules or modify EMA integration positions.
- **Architecture Optimization:** Explore alternative Backbone, Neck, and Head configurations.
- **Hyperparameter Tuning:** Investigate different learning rates, batch sizes, optimizers, and training schedules.
- **Data Augmentation:** Evaluate additional augmentation techniques to improve model generalization.
- **Model Evaluation:** Compare precision, recall, mAP@50, and mAP@50-95 across different configurations.
- **Inference Optimization:** Explore model export and deployment workflows for practical agricultural applications.

You can start by modifying the corresponding implementation in `lib/models/`, then use the notebooks to conduct new experiments.

## Evaluation Metrics

The experiments use common object detection evaluation metrics:

- **Precision:** Measures the proportion of predicted positive detections that are correct.
- **Recall:** Measures the proportion of actual positive objects successfully detected.
- **mAP@50:** Mean Average Precision at an IoU threshold of 0.50.
- **mAP@50-95:** Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95.

For fair comparisons, evaluate all model configurations using the same test dataset and evaluation settings.

## Reproducibility Notes

For reproducible experiments, consider maintaining the following:

- Consistent dataset splits across all model configurations.
- Identical preprocessing and input image sizes.
- Consistent training and evaluation settings.
- Recorded Python and library versions.
- Saved model configurations and random seeds.
- Clear documentation of any architectural modifications.

The provided checkpoints and result files represent the experiments recorded in this repository. New experiments may produce different results depending on the environment, dependencies, and training configuration.

## Acknowledgments

- The authors of the YOLOv8 architecture and its underlying research.
- The developers and researchers behind Efficient Multi-Scale Attention (EMA).
- The contributors of the Corn Leaf Infection Dataset on Kaggle.

## Author

**PamongDev**

GitHub: https://github.com/PamongDev

---

*This repository is intended for research, educational, and experimental purposes. Please refer to the original dataset source and applicable licenses before redistributing dataset materials or using them in other projects.*