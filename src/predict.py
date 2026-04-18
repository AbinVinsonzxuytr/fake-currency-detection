"""
predict.py — Predict a single currency image
Usage: python src/predict.py --image path/to/note.jpg
Also imported by app.py
"""

import os, sys, argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

MODEL_DIR  = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
IMG_SIZE   = 224
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_class_names():
    path = os.path.join(MODEL_DIR, "class_names.txt")
    if not os.path.exists(path):
        return ["fake", "genuine"]
    with open(path) as f:
        return [l.strip() for l in f.readlines()]

def load_model(num_classes):
    model = models.resnet50(weights=None)
    in_f  = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_f, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model

def preprocess(image_path):
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return tf(Image.open(image_path).convert("RGB")).unsqueeze(0)

_model = _class_names = None

def predict(image_path):
    global _model, _class_names
    if _class_names is None:
        _class_names = load_class_names()
    if _model is None:
        _model = load_model(len(_class_names))

    tensor = preprocess(image_path).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(_model(tensor), dim=1)[0]

    idx        = torch.argmax(probs).item()
    label      = _class_names[idx]
    confidence = probs[idx].item()
    all_probs  = {_class_names[i]: round(probs[i].item(), 4) for i in range(len(_class_names))}
    return label, confidence, all_probs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"File not found: {args.image}"); sys.exit(1)

    label, conf, probs = predict(args.image)
    print("\n" + "═"*38)
    print("   CURRENCY DETECTION RESULT")
    print("═"*38)
    print(f"  File       : {args.image}")
    print(f"  Prediction : {label.upper()}")
    print(f"  Confidence : {conf*100:.2f}%")
    for cls, p in probs.items():
        print(f"  {cls:10s} : {p*100:.2f}%")
    print("═"*38)
