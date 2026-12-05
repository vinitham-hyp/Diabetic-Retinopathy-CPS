import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import time

st.set_page_config(page_title="Diabetic Retinopathy Screening System", layout="wide")

st.title("👁️ Edge-based Diabetic Retinopathy Screening System")
st.markdown("Automated DR Grading & Explainable AI (Grad-CAM) Visualizer")

# Load Model Architecture & Weights
@st.cache_resource
def load_dr_model():
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 5)
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load('dr_model_1000.pth', map_location=device))
    model.to(device)
    model.eval()
    return model, device

try:
    model, device = load_dr_model()
except Exception as e:
    st.error(f"Error loading model: {e}")

# Grad-CAM Implementation
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, target_class):
        self.model.eval()
        output = self.model(input_tensor)
        
        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)

        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]
        weights = np.mean(gradients, axis=(1, 2))
        
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - np.min(cam)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
        return cam

# File Uploader UI
uploaded_file = st.file_uploader("Upload Retinal Fundus Image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    col1, col2, col3 = st.columns(3)
    
    raw_img = Image.open(uploaded_file).convert('RGB')
    
    with col1:
        st.subheader("1. Input Fundus Image")
        st.image(raw_img, use_container_width=True)

    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(raw_img).unsqueeze(0).to(device)

    # Inference Execution
    start_time = time.time()
    outputs = model(input_tensor)
    probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
    pred_class = torch.argmax(probabilities).item()
    inference_time = (time.time() - start_time) * 1000

    classes = ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
    confidence = probabilities[pred_class].item() * 100

    with col2:
        st.subheader("2. AI Diagnosis")
        st.metric(label="Predicted Severity", value=classes[pred_class])
        st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
        st.metric(label="Inference Latency", value=f"{inference_time:.1f} ms")

    # Grad-CAM Heatmap Generation
    cam_generator = GradCAM(model, model.features[-1])
    heatmap = cam_generator.generate(input_tensor, pred_class)

    orig_np = np.array(raw_img.resize((224, 224)))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_np, 0.6, heatmap_colored, 0.4, 0)

    with col3:
        st.subheader("3. Clinical Lesion Heatmap")
        st.image(overlay, use_container_width=True)