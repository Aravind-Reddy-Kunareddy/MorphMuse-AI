# MorphMuse AI 🎨 — Creative Image Transformation Studio

MorphMuse AI is a Streamlit-based creative image transformation application that combines deep learning-based image recognition with computer vision techniques to transform sketches and photographs.

## Features

### ✏️ Sketch Alchemy

- Upload photographs of hand-drawn sketches.
- Preprocess sketches to improve visibility.
- Recognise sketch categories using a custom CNN when trained weights are available.
- Choose between **Preserve My Sketch** and **Inspired Creation**.
- Apply colour palettes and artistic transformations.
- Download transformed artwork as PNG.

### 🌈 Photo Dreamer

- Upload photographs.
- Recognise image content using pretrained MobileNetV3Small.
- Apply four artistic treatments using OpenCV and Pillow.
- Adjust transformation intensity.
- Download transformed images.

### 🖼️ My Gallery

- Browse previously saved creations.
- View sketch and photo transformations.

### ℹ️ About AI

- Explore the models, techniques and technologies used in MorphMuse AI.

## Technologies Used

- Python 3.13
- Streamlit
- TensorFlow
- OpenCV
- NumPy
- Pillow
- Matplotlib
- Pandas
- Scikit-learn

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MorphMuse_AI
```

### 2. Create a virtual environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Application

```powershell
streamlit run app.py
```

Open the local URL displayed in your terminal.

## Train the Sketch CNN

The project includes a training pipeline for the custom sketch classification model.

Prepare the dataset:

```powershell
python training/prepare_dataset.py --per-class 500
```

Train the model:

```powershell
python training/train_sketch.py --epochs 12 --batch-size 32
```

Evaluate the model:

```powershell
python training/evaluate.py
```

The dataset preparation script downloads Google Quick, Draw! simplified drawings and prepares them for training.

The trained model is not included in this repository and must be generated through the training pipeline.

## Project Structure

```text
MorphMuse_AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
│   ├── styles/
│   └── textures/
├── core/
│   ├── preprocessing.py
│   ├── sketch_predictor.py
│   ├── contour_extractor.py
│   ├── region_detection.py
│   ├── sketch_transformer.py
│   ├── photo_predictor.py
│   ├── photo_stylizer.py
│   └── image_export.py
├── datasets/
│   ├── quickdraw/
│   └── processed/
├── models/
├── training/
├── views/
│   ├── sketch_studio.py
│   ├── photo_studio.py
│   ├── gallery.py
│   └── about.py
└── outputs/
    ├── sketches/
    └── photos/
```

## Deep Learning and Computer Vision

Deep learning is used for image recognition through the custom sketch CNN and pretrained MobileNetV3Small.

The artistic transformations in the current version use conventional computer vision and image-processing techniques.

MorphMuse AI does not currently use a trained GAN, diffusion model or learned neural style-transfer architecture.

## Limitations

- Automatic sketch recognition requires trained CNN weights.
- Google Quick, Draw! examples are stylised doodles and differ from real photographs of paper sketches.
- Region colouring may be approximate when sketch lines are open, faint or overlapping.
- Prediction confidence does not guarantee correctness.
- Artistic photo effects are conventional image-processing techniques rather than learned style transfer.

## Future Improvements

- Train and evaluate the custom sketch CNN.
- Improve sketch region segmentation and colouring.
- Improve recognition on real-world photographed sketches.
- Introduce additional artistic transformation styles.
- Evaluate image preservation and transformation quality.

## Evaluation

The training evaluation script reports classification metrics such as accuracy, precision, recall and F1-score, along with a confusion matrix.

Further testing on real photographed sketches is required before claiming robustness on real-world inputs.

---

**MorphMuse AI — Turn imagination into expression.**
