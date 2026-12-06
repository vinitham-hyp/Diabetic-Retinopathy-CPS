# Intelligent Ophthalmic Disease Detection CPS

### Edge-Based Diabetic Retinopathy Screening System Using Explainable AI

## Project Overview

This project develops an intelligent Cyber-Physical System (CPS) for diabetic retinopathy screening using retinal fundus images.

It uses an EfficientNet-B0 deep learning model to classify retinal images into five DR severity grades. Grad-CAM provides visual explanations, while an Arduino-based hardware simulation displays results using LEDs, an LCD, and a buzzer.

## Objectives

- Detect diabetic retinopathy from retinal fundus images.
- Classify images into five DR grades.
- Generate visual explanations using Grad-CAM.
- Export the trained model to ONNX.
- Demonstrate hardware alerts using Arduino simulation.

## Technologies Used

- Python
- PyTorch
- EfficientNet-B0
- OpenCV
- Streamlit
- ONNX Runtime
- Grad-CAM
- Arduino Uno
- Wokwi

## System Workflow

1. Retinal fundus image input.
2. Image quality verification and preprocessing.
3. DR classification using EfficientNet-B0.
4. Visual explanation using Grad-CAM.
5. ONNX-based inference.
6. Arduino hardware alert simulation.
7. Display results through LCD, LEDs, and buzzer.

## DR Classification

| Grade | Classification |
|---|---|
| 0 | No DR |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR |

## Experimental Results

According to the project report:

- Dataset: 1,000 retinal fundus images.
- Input image size: 224 × 224.
- Validation accuracy: 100% on the reported 200-image validation set.
- Final training loss: 0.0474.
- ONNX CPU inference latency: 370.04 ms per sample.

*These are experimental results from the project dataset and are not clinically validated diagnostic performance.*

## Hardware Alert Simulation

| DR Grade | LED Indication |
|---|---|
| Grade 0 | Green |
| Grade 1 | Blue |
| Grade 2 | Yellow |
| Grade 3 | Orange |
| Grade 4 | Red + Buzzer |

Hardware simulation uses Arduino Uno, five LEDs, a 16×2 I2C LCD, and a buzzer in Wokwi.

## Project Files

- `app.py` – Streamlit application
- `train.py` – Model training
- `evaluate.py` – Model evaluation
- `preprocess.py` – Image preprocessing
- `gradcam.py` – Explainable AI visualization
- `export_onnx.py` – ONNX model export
- `test_onnx.py` – ONNX inference testing
- `simulate_edge_hardware.py` – Hardware simulation

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Author

**Vinitha M**

M.Tech – VLSI Engineering

## Disclaimer

This project is developed for academic and research purposes. It is a screening-support prototype and is not intended to replace professional medical diagnosis.