import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    DATASET_DIR,
    IMAGE_SIZE,
    LEARNING_RATE,
    METRICS_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    NUM_EPOCHS,
)


LIGHTWEIGHT_CANDIDATES = ("simple_cnn", "efficientnet_b0", "densenet121", "resnet50")
MODEL_LABELS = {
    "vit_b_16": "Vision Transformer B/16",
    "simple_cnn": "CNN nho",
    "efficientnet_b0": "EfficientNet-B0",
    "densenet121": "DenseNet-121",
    "resnet50": "ResNet-50",
}


def build_transforms():
    train_tfms = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tfms, eval_tfms


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(num_classes: int, pretrained: bool = True, model_name: str = "vit_b_16"):
    if model_name == "vit_b_16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=weights)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "simple_cnn":
        return SimpleCNN(num_classes)

    raise ValueError(f"Unsupported model: {model_name}")


def count_parameters(model: nn.Module):
    return sum(param.numel() for param in model.parameters())


def model_path_for(model_name: str):
    if model_name == "vit_b_16":
        return MODEL_PATH
    return ARTIFACTS_DIR / f"fruit_{model_name}.pth"


def select_two_lightest_models(num_classes: int):
    rows = []
    for model_name in LIGHTWEIGHT_CANDIDATES:
        model = build_model(num_classes, pretrained=False, model_name=model_name)
        rows.append(
            {
                "model_name": model_name,
                "label": MODEL_LABELS[model_name],
                "parameters": count_parameters(model),
            }
        )
    return sorted(rows, key=lambda item: item["parameters"])[:2], rows


def make_loaders(dataset_dir: Path, batch_size: int):
    train_tfms, eval_tfms = build_transforms()
    train_ds = datasets.ImageFolder(dataset_dir / "train", transform=train_tfms)
    valid_ds = datasets.ImageFolder(dataset_dir / "valid", transform=eval_tfms)
    test_ds = datasets.ImageFolder(dataset_dir / "test", transform=eval_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, valid_loader, test_loader, train_ds.classes


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


def evaluate(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_model(model_name, class_names, train_loader, valid_loader, test_loader, args, device):
    model_path = model_path_for(model_name)
    model = build_model(
        len(class_names),
        pretrained=not args.no_pretrained,
        model_name=model_name,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    parameter_count = count_parameters(model)

    best_valid_acc = 0.0
    history = []
    
    if getattr(args, "skip_trained", False) and Path(model_path).exists():
        print(f"\nSkipping training for {MODEL_LABELS[model_name]} as weights already exist at {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        
        if model_name == "vit_b_16" and METRICS_PATH.exists():
            try:
                saved_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                history = saved_metrics.get("history", [])
                best_valid_acc = saved_metrics.get("best_valid_accuracy", 0.0)
            except Exception:
                pass
                
        test_metrics = evaluate(model, test_loader, device)
        return {
            "model_name": model_name,
            "label": MODEL_LABELS[model_name],
            "parameters": parameter_count,
            "model_path": str(model_path),
            "class_names": class_names,
            "best_valid_accuracy": best_valid_acc,
            "test": test_metrics,
            "history": history,
        }

    print(f"\nTraining {MODEL_LABELS[model_name]} ({parameter_count:,} parameters)")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        valid_loss, valid_acc = run_epoch(model, valid_loader, criterion, optimizer, device, False)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "valid_loss": valid_loss,
            "valid_accuracy": valid_acc,
        }
        history.append(row)
        print(
            f"{model_name} epoch {epoch}/{args.epochs} - "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"valid_loss={valid_loss:.4f}, valid_acc={valid_acc:.4f}"
        )

        if valid_acc >= best_valid_acc:
            best_valid_acc = valid_acc
            torch.save(model.state_dict(), model_path)

    model.load_state_dict(torch.load(model_path, map_location=device))
    test_metrics = evaluate(model, test_loader, device)

    return {
        "model_name": model_name,
        "label": MODEL_LABELS[model_name],
        "parameters": parameter_count,
        "model_path": str(model_path),
        "class_names": class_names,
        "best_valid_accuracy": best_valid_acc,
        "test": test_metrics,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Train fruit recognition models.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_LABELS),
        default="vit_b_16",
        help="Model to train when not using --compare-lightweight.",
    )
    parser.add_argument(
        "--compare-lightweight",
        action="store_true",
        help="Train ViT and the two lightest models among CNN, EfficientNet-B0, DenseNet-121, ResNet-50.",
    )
    parser.add_argument(
        "--skip-trained",
        action="store_true",
        help="Skip training if model weights already exist.",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset folder not found: {args.dataset}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, valid_loader, test_loader, class_names = make_loaders(args.dataset, args.batch_size)
    model_names = [args.model]
    candidate_table = []
    selected_lightweight = []

    if args.compare_lightweight:
        selected_lightweight, candidate_table = select_two_lightest_models(len(class_names))
        model_names = ["vit_b_16"] + [item["model_name"] for item in selected_lightweight]
        print("Selected lightweight models:")
        for item in selected_lightweight:
            print(f"- {item['label']}: {item['parameters']:,} parameters")

    results = [
        train_model(model_name, class_names, train_loader, valid_loader, test_loader, args, device)
        for model_name in model_names
    ]

    primary_metrics = results[0]
    METRICS_PATH.write_text(json.dumps(primary_metrics, indent=2), encoding="utf-8")
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    if args.compare_lightweight:
        comparison = {
            "selection_rule": "Two smallest parameter counts among CNN, EfficientNet-B0, DenseNet-121, ResNet-50.",
            "candidate_models": candidate_table,
            "selected_models": selected_lightweight,
            "results": results,
        }
        MODEL_COMPARISON_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print(f"Saved comparison: {MODEL_COMPARISON_PATH}")

    print(f"Saved model: {primary_metrics['model_path']}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(json.dumps(primary_metrics["test"], indent=2))


if __name__ == "__main__":
    main()
