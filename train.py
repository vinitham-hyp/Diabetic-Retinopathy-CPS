import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

def main():
    # 1. Image Augmentations & Normalization
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Preprocessed Folder Dataset-a Load Panrom
    data_dir = 'dataset/processed_images'
    full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)

    # 80% Training (800 images), 20% Validation (200 images)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    print(f"Dataset Loaded: {len(train_dataset)} Train images, {len(val_dataset)} Validation images")

    # 3. EfficientNet-B0 Pretrained Model Setup
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    
    # Final Layer-a 5 Classes (DR Levels 0-4)-ku Change Panrom
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 5)
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on Device: {device}")
    model = model.to(device)

    # 4. Loss Function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

    # 5. Training Loop (10 Epochs)
    EPOCHS = 10
    print("\n--- Starting Training ---")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {epoch_loss:.4f}")

    # Model Weights-a Save Panrom
    torch.save(model.state_dict(), 'dr_model_1000.pth')
    print("\nModel Successfully Saved as 'dr_model_1000.pth'!")

if __name__ == '__main__':
    main()