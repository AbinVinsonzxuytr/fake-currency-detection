# Fake Currency Detection — ResNet50

## Your Dataset Summary
- Genuine: 42 images (500 & 2000 note features + full notes)
- Fake: 12 images (500_f1–f6, 2000_f1–f6)
- After augmentation: ~300 images per class

## Run Order (do this exactly)

### 1. Install packages
```
pip install -r requirements.txt
```

### 2. Augment the dataset (IMPORTANT — run before training)
```
python augment_dataset.py
```
This expands your 54 images to ~600 using flips, rotations, brightness/contrast changes etc.

### 3. Train the model
```
python src/train.py
```
Takes ~10–20 min on CPU. Saves model/best_model.pth when done.

### 4. Evaluate
```
python src/evaluate.py
```
Prints accuracy, precision, recall, F1. Saves confusion matrix + ROC curve.

### 5. Run the web app
```
python app.py
```
Open: http://localhost:5000

### 6. Test a single image from command line
```
python src/predict.py --image dataset/val/genuine/genuine_1.jpg
python src/predict.py --image dataset/val/fake/fake_1.jpg
```

## Folder Structure
```
fake_currency_detection/
├── dataset/
│   ├── train/
│   │   ├── genuine/   ← 42 original genuine images
│   │   └── fake/      ← 12 original fake images
│   └── val/           ← created by augment_dataset.py
├── model/             ← best_model.pth saved here after training
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── templates/
│   └── index.html
├── app.py
├── augment_dataset.py
└── requirements.txt
```
