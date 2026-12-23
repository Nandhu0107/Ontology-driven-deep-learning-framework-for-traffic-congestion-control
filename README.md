# Image-Based Traffic Analysis and Decision-Support Framework

An academic computer-vision project that analyzes an uploaded traffic image and presents a model prediction, image-derived explanations, and a rule-based priority recommendation. The Flask application accepts a single image per analysis; it does not require a live camera, IoT sensor, video stream, or real-time traffic feed.

The project was presented at **IEEE CLICK 2026** (Paper ID: **CLICK2167**).

## Project Scope

The current web-app workflow is image-driven:

1. A user uploads a JPG, JPEG, PNG, BMP, or WEBP image.
2. The application resizes and normalizes the image.
3. The analysis code derives visual descriptors from the image, including brightness, contrast, saturation, edge density, colour dominance, pixel-intensity ratios, and texture strength.
4. The saved neural model processes the image and its image-derived feature representation.
5. Grad-CAM and SHAP-based routines generate visual and feature-level explanations.
6. A rule-based decision layer returns a predicted state, confidence, priority, suggested action, and reason.

This is a **decision-support prototype**. It does not automatically control physical traffic signals or verify emergency response outcomes.

## Features

- Single-image upload through a Flask web interface
- Image preprocessing with OpenCV
- Saved TensorFlow/Keras model inference
- Image-derived feature extraction
- Grad-CAM heatmap and overlay generation
- SHAP-based analysis of image-derived features
- Rule-based priority and recommendation output
- Separate routes for running the analysis and system scripts

## Architecture: Active Image-Upload Path

```text
Traffic image uploaded by user
             |
             v
      Flask upload route
             |
             v
  Resize and normalize image
             |
             v
 Derive visual feature tensor
             |
             v
 Saved Keras model inference
             |
       +-----+------+
       |            |
       v            v
   Prediction   Grad-CAM / SHAP
       |            |
       +-----+------+
             |
             v
 Rule-based decision summary
             |
             v
 Prediction, confidence, priority,
 recommended action and explanation
```

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python |
| Computer vision | OpenCV, NumPy |
| Deep learning | TensorFlow, Keras / tf-keras |
| Explainability | Grad-CAM, SHAP |
| Web application | Flask, ASGI adapter |
| Data and evaluation utilities | pandas, scikit-learn, Matplotlib |

## Repository Guide

| File or directory | Purpose |
|---|---|
| `app.py`, `run_app.py` | Flask application and launcher |
| `ExAi.py` | Uploaded-image preprocessing, image-derived features, Grad-CAM, SHAP, and explanations |
| `main_system.py` | Model loading, prediction helpers, and decision rules; also contains an older structured-input test path |
| `multimodal_traffic_model.keras`, `model.h5` | Saved model artifacts used by the analysis code |
| `image_classes.npy` | Saved class-name mapping |
| `templates/`, `static/` | Web interface; uploads and analysis images are generated locally at runtime |
| `CLICK2167.pptx` | Conference presentation |
| `Main_Project.py`, `lstm_data.py`, `bi-lstm_model.py`, `bi_lstm.py`, `multimodel.py` | Earlier experimental structured/time-window pipeline scripts |

## Important Scope and Dataset Notes

- The active Flask upload path derives its auxiliary feature tensor from the uploaded image itself. No separate structured traffic record is entered by the user in this workflow.
- The repository also retains earlier experimental scripts for Metro Interstate Traffic Volume CSV preprocessing and time-window modelling. Those scripts are not part of the current single-image Flask upload path and should not be interpreted as evidence of a live or deployed time-series service.
- The legacy `Main_Project.py` script creates an `emergency_flag` using random sampling. That synthetic flag is not a verified emergency-event label and must not be used as ground-truth evidence for emergency detection.
- The current saved class mapping and dataset folders should be checked before reporting class-level performance. A model score alone does not establish real-world traffic or emergency-response effectiveness.
- The recommendation text is rule-based output for demonstration and decision support; it is not an instruction to operate real traffic infrastructure.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Nandhu0107/Ontology-driven-deep-learning-framework-for-traffic-congestion-control.git
cd Ontology-driven-deep-learning-framework-for-traffic-congestion-control
```

### 2. Create an environment

The repository includes `environment.yml`. Create the environment with Conda:

```bash
conda env create -f environment.yml
conda activate main_project
```

If you prefer pip, create a Python environment and install the packages required by the scripts. TensorFlow, Keras, and `tf-keras` versions must be compatible with the saved model artifacts.

### 3. Run the web application

```bash
python run_app.py
```

Open the local address printed by the application (the default Flask development address is `http://127.0.0.1:5000`). Upload a supported image and review the prediction, confidence, priority recommendation, Grad-CAM outputs, and text explanations.

## Model Evaluation

The repository contains evaluation scripts and previously recorded experimental metrics. These figures should be treated as project-specific results, not independent validation. In particular, the legacy structured/time-window pipeline and synthetic emergency labels have limitations. For a reliable evaluation, use a documented image-only test split, verify labels, prevent duplicate or near-duplicate images across splits, and report per-class precision, recall, F1-score, confusion matrix, and confidence calibration. Do not infer operational safety from classification accuracy alone.

## Future Work

- Align the training pipeline, saved class mapping, and documented image-only task
- Validate labels and remove synthetic labels from any evaluation dataset
- Establish a leakage-checked train/validation/test split
- Add reproducible evaluation and model-card documentation
- Improve input validation, error handling, and deployment configuration
- Evaluate decision rules with domain-reviewed scenarios before any operational use

## Author

**Nandhagopal Rajasekaran**  
MCA Graduate | Aspiring AI Developer

- GitHub: [@Nandhu0107](https://github.com/Nandhu0107)

---

*Academic prototype for image-based traffic analysis, explainable AI, and rule-based decision support.*