import onnxruntime as ort
import numpy as np
from PIL import Image
from torchvision import transforms
import time
import os

def test_onnx_inference():
    onnx_model_path = "dr_model_1000.onnx"
    
    # 1. Create ONNX Runtime Session (Lightweight Edge Engine)
    session = ort.InferenceSession(onnx_model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # 2. Pick a Sample Image
    folder_path = 'dataset/processed_images/0_No_DR'
    if not os.path.exists(folder_path):
        folder_path = [os.path.join('dataset/processed_images', d) for d in os.listdir('dataset/processed_images') if os.path.isdir(os.path.join('dataset/processed_images', d))][0]

    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    sample_img_path = os.path.join(folder_path, image_files[0])

    # 3. Image Preprocessing for ONNX
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    raw_img = Image.open(sample_img_path).convert('RGB')
    input_tensor = transform(raw_img).unsqueeze(0).numpy()

    # 4. Measure Inference Time (Latency Test)
    start_time = time.time()
    outputs = session.run([output_name], {input_name: input_tensor})
    end_time = time.time()

    logits = outputs[0]
    predicted_class = np.argmax(logits, axis=1)[0]
    latency_ms = (end_time - start_time) * 1000

    classes = ['0_No_DR', '1_Mild', '2_Moderate', '3_Severe', '4_Proliferative']
    
    print("\n--- Edge ONNX Inference Test ---")
    print(f"Sample Image Path: {sample_img_path}")
    print(f"Predicted DR Grade: {classes[predicted_class]}")
    print(f"Edge Inference Time: {latency_ms:.2f} ms")

if __name__ == '__main__':
    test_onnx_inference()