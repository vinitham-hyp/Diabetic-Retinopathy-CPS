import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import os

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()

        self.model.zero_grad()
        output[0, target_class].backward()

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
        return cam, target_class

def run_gradcam_on_sample():
    # 1. Setup Model Architecture & Load Weights
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 5)
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load('dr_model_1000.pth', map_location=device))
    model.to(device)

    # 2. Target Last Convolutional Layer of EfficientNet-B0
    target_layer = model.features[-1]
    cam_generator = GradCAM(model, target_layer)

    # 3. Pick a Sample Image from Processed Dataset
    sample_class = '4_Proliferative'  # You can test with 0_No_DR, 1_Mild, etc.
    folder_path = os.path.join('dataset/processed_images', sample_class)
    
    if not os.path.exists(folder_path):
        # Fallback if folder structure differs
        folder_path = [os.path.join('dataset/processed_images', d) for d in os.listdir('dataset/processed_images') if os.path.isdir(os.path.join('dataset/processed_images', d))][0]

    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print("No images found for testing Grad-CAM.")
        return

    sample_img_path = os.path.join(folder_path, image_files[0])
    print(f"Generating Grad-CAM for image: {sample_img_path}")

    # 4. Preprocess Image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    raw_img = Image.open(sample_img_path).convert('RGB')
    input_tensor = transform(raw_img).unsqueeze(0).to(device)

    # 5. Generate Heatmap
    heatmap, pred_class = cam_generator.generate(input_tensor)

    # 6. Overlay Heatmap on Original Image
    orig_np = cv2.imread(sample_img_path)
    orig_np = cv2.resize(orig_np, (224, 224))
    
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig_np, 0.6, heatmap_colored, 0.4, 0)

    classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']
    pred_label = classes[pred_class] if pred_class < len(classes) else str(pred_class)

    # Save Result Image
    output_path = 'gradcam_result.png'
    cv2.imwrite(output_path, overlay)
    print(f"\nPredicted Class: {pred_label}")
    print(f"Grad-CAM Heatmap saved successfully as '{output_path}' in your project folder!")

if __name__ == '__main__':
    run_gradcam_on_sample()