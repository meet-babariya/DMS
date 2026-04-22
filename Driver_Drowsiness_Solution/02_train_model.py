import os
import argparse
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset, WeightedRandomSampler
import random
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from collections import Counter

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./dataset")
    parser.add_argument("--output_dir", default="./model")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    except Exception as e:
        print(f"Could not load dataset from {args.data_dir}: {e}")
        return
        
    if len(dataset) == 0:
        print("Dataset is empty. Cannot train. Please check step 1.")
        return
    
    print(f"Classes found: {dataset.classes}")
    print(f"Class-to-index mapping: {dataset.class_to_idx}")
    class_names = dataset.classes  # Save before wrapping in Subset
    
    # Count images per class
    class_counts = Counter(dataset.targets)
    print(f"Images per class: { {class_names[k]: v for k, v in class_counts.items()} }")
    
    # Balance the dataset by undersampling the majority class
    # Find the minority class count
    min_count = min(class_counts.values())
    max_per_class = min(min_count, 500)  # Cap at 500 per class for speed
    
    # Gather indices per class and subsample
    class_indices = {}
    for idx, label in enumerate(dataset.targets):
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(idx)
    
    balanced_indices = []
    for label, indices in class_indices.items():
        sampled = random.sample(indices, min(len(indices), max_per_class))
        balanced_indices.extend(sampled)
        print(f"  Class '{dataset.classes[label]}': using {len(sampled)} images")
    
    random.shuffle(balanced_indices)
    dataset = Subset(dataset, balanced_indices)
    print(f"Balanced dataset size: {len(dataset)} images")
        
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    
    # Freeze the pre-trained backbone to significantly speed up training and reduce memory/heat
    for param in model.features.parameters():
        param.requires_grad = False

    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"Training on {device}...")
    
    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / train_size
        
        model.eval()
        correct = 0
        total = 0
        # Track per-class accuracy
        class_correct = [0, 0]
        class_total = [0, 0]
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                for i in range(len(labels)):
                    label = labels[i].item()
                    class_correct[label] += (predicted[i] == labels[i]).item()
                    class_total[label] += 1

        val_acc = correct / total
        per_class_str = ""
        for c in range(2):
            if class_total[c] > 0:
                per_class_str += f" | {class_names[c]}: {class_correct[c]/class_total[c]:.2%}"
        print(f"Epoch {epoch+1}/{args.epochs} - Loss: {epoch_loss:.4f} - Val Acc: {val_acc:.4f}{per_class_str}")

        if val_acc >= best_acc:
            best_acc = val_acc
            model_path = os.path.join(args.output_dir, "drowsiness_model.pth")
            torch.save(model.state_dict(), model_path)
    
    print(f"Training completed. Best model saved to {os.path.join(args.output_dir, 'drowsiness_model.pth')}")

if __name__ == "__main__":
    main()
