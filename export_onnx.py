import torch
import torch.nn as nn
from torchvision import models

def export_to_onnx():
    # 1. Load Model Architecture
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 5)
    )

    # 2. Load Weights
    device = torch.device('cpu')
    model.load_state_dict(torch.load('dr_model_1000.pth', map_location=device))
    model.eval()

    # 3. Create Dummy Input (Batch size 1, 3 Channels, 224x224 Image)
    dummy_input = torch.randn(1, 3, 224, 224)

    # 4. Export to ONNX
    onnx_file_path = "dr_model_1000.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input_image'],
        output_names=['class_probabilities'],
        dynamic_axes={'input_image': {0: 'batch_size'}, 'class_probabilities': {0: 'batch_size'}}
    )

    print(f"\nModel successfully exported to ONNX format: '{onnx_file_path}'")

if __name__ == '__main__':
    export_to_onnx()