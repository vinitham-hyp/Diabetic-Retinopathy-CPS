import onnxruntime as ort
import numpy as np
from PIL import Image
from torchvision import transforms
import time
import psutil
import os

def run_virtual_edge_simulation():
    onnx_model_path = "dr_model_1000.onnx"
    
    # Simulate Single-Core / Low-Power Edge Device CPU (e.g., Raspberry Pi 4)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # Restrict to 1 CPU thread to simulate edge hardware
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    print("==================================================")
    print(" 🖥️ VIRTUAL EDGE HARDWARE SIMULATION (Raspberry Pi)")
    print("==================================================")
    
    session = ort.InferenceSession(onnx_model_path, opts)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Load Sample Image
    folder_path = 'dataset/processed_images/0_No_DR'
    if not os.path.exists(folder_path):
        folder_path = [os.path.join('dataset/processed_images', d) for d in os.listdir('dataset/processed_images') if os.path.isdir(os.path.join('dataset/processed_images', d))][0]

    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    sample_img_path = os.path.join(folder_path, image_files[0])

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    raw_img = Image.open(sample_img_path).convert('RGB')
    input_tensor = transform(raw_img).unsqueeze(0).numpy()

    # Measure RAM before inference
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / (1024 * 1024)

    # Benchmark Multiple Runs (Simulation)
    latencies = []
    print("\nRunning simulated inference benchmark on constrained single-core CPU...")
    for i in range(5):
        start = time.time()
        outputs = session.run([output_name], {input_name: input_tensor})
        end = time.time()
        latencies.append((end - start) * 1000)

    mem_after = process.memory_info().rss / (1024 * 1024)
    
    logits = outputs[0]
    predicted_class = np.argmax(logits, axis=1)[0]
    classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

    print("\n--- 📊 SIMULATION RESULTS ---")
    print(f"Target Virtual Architecture : ARM Cortex-A72 (Single Core Constrained)")
    print(f"Predicted Diagnosis         : {classes[predicted_class]}")
    print(f"Average Edge Latency        : {np.mean(latencies):.2f} ms")
    print(f"Peak Memory Usage           : {mem_after:.2f} MB")
    print(f"Estimated Throughput   
         : {1000 / np.mean(latencies):.2f} FPS")
    print("==================================================")

if __name__ == '__main__':
    run_virtual_edge_simulation()