import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image
from torchvision import transforms

from config import (
    CLASS_NAMES_PATH,
    DATASET_DIR,
    IMAGE_SIZE,
    METRICS_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
)
from train import build_model, model_path_for, MODEL_LABELS


app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


models = {}
class_names = []


def load_all_classifiers():
    global models, class_names
    class_names = read_json(CLASS_NAMES_PATH, [])
    if not class_names:
        return

    for name in MODEL_LABELS:
        path = model_path_for(name)
        if path.exists():
            try:
                m = build_model(len(class_names), pretrained=False, model_name=name)
                m.load_state_dict(torch.load(path, map_location=device))
                m.to(device)
                m.eval()
                models[name] = m
                print(f"Loaded model {name} from {path}")
            except Exception as e:
                print(f"Failed to load model {name}: {e}")


load_all_classifiers()


def ensure_model_loaded():
    if not models:
        load_all_classifiers()
    return len(models) > 0


preprocess = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

input_preprocess = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def decode_image():
    if "image" in request.files:
        return Image.open(request.files["image"].stream).convert("RGB")

    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image")
    if not data_url:
        raise ValueError("No image was provided.")

    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(data_url))).convert("RGB")


def image_to_data_url(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def colorize_heatmap(values: np.ndarray):
    values = np.clip(values, 0, 1)
    red = (255 * values).astype(np.uint8)
    green = (180 * np.maximum(0, 1 - np.abs(values - 0.55) * 2)).astype(np.uint8)
    blue = (255 * (1 - values)).astype(np.uint8)
    alpha = (170 * values + 35).astype(np.uint8)
    return np.dstack([red, green, blue, alpha])


def make_heatmap_overlay(model_instance, image: Image.Image, input_tensor: torch.Tensor, class_idx: int):
    model_instance.zero_grad(set_to_none=True)
    grad_tensor = input_tensor.clone().detach().requires_grad_(True)
    logits = model_instance(grad_tensor)
    logits[0, class_idx].backward()

    saliency = grad_tensor.grad.detach().abs().mean(dim=1)[0].cpu().numpy()
    saliency = saliency - saliency.min()
    saliency = saliency / (saliency.max() + 1e-8)

    heatmap = Image.fromarray(colorize_heatmap(saliency), mode="RGBA")
    heatmap = heatmap.resize(image.size, Image.Resampling.BICUBIC)
    base = image.convert("RGBA")
    overlay = Image.alpha_composite(base, heatmap)
    return overlay.convert("RGB")


def predict_image(image: Image.Image):
    if not ensure_model_loaded():
        raise RuntimeError("Model is not trained yet. Run: python train.py")

    tensor = input_preprocess(image).unsqueeze(0).to(device)
    results = {}

    for name, m in models.items():
        logits = m(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu()

        top_prob, top_idx = torch.max(probs, dim=0)
        heatmap = make_heatmap_overlay(m, image, tensor, int(top_idx))
        scores = [
            {"label": class_names[i], "probability": float(prob)}
            for i, prob in enumerate(probs)
        ]
        scores.sort(key=lambda item: item["probability"], reverse=True)
        results[name] = {
            "label": class_names[int(top_idx)],
            "confidence": float(top_prob),
            "scores": scores,
            "heatmap": image_to_data_url(heatmap),
            "label_display": MODEL_LABELS[name],
        }

    return {
        "predictions": results,
        "primary_model": "vit_b_16" if "vit_b_16" in results else list(results.keys())[0]
    }


def find_background_image():
    for split in ("train", "valid", "test"):
        folder = DATASET_DIR / split
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                return path
    return None


@app.route("/")
def index():
    ensure_model_loaded()
    metrics = read_json(METRICS_PATH, {})
    comparison = read_json(MODEL_COMPARISON_PATH, {})
    return render_template(
        "index.html",
        metrics=metrics.get("test", {}),
        history=metrics.get("history", []),
        comparison=comparison,
        class_names=metrics.get("class_names", class_names),
        model_ready=len(models) > 0,
    )


@app.route("/background-image")
def background_image():
    path = find_background_image()
    if path is None:
        return "", 404
    return send_file(path)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        image = decode_image()
        result = predict_image(image)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
