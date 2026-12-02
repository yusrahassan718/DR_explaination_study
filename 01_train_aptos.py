"""
Step 1: train a ResNet18 baseline for DR severity grading on APTOS 2019.

Run in a Kaggle notebook: GPU on, Internet on (needed to download ImageNet weights).
Add the input "APTOS 2019 Blindness Detection" to the notebook first.
Paste this file into one cell, or run the cells separated by '# %%'.
Outputs are written to /kaggle/working. Download them all when it finishes.
"""
# %% imports and settings
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import glob

# find the labels CSV (columns id_code, diagnosis) and index every image by file name,
# so this works whatever the folder layout of the attached APTOS input is
ROOTS = [r for r in ["/kaggle/input", "/content", "."] if os.path.isdir(r)]
_csvs = []
for _root in ROOTS:
    for _p in glob.glob(os.path.join(_root, "**", "*.csv"), recursive=True):
        try:
            if {"id_code", "diagnosis"} <= set(pd.read_csv(_p, nrows=1).columns):
                _csvs.append(_p)
        except Exception:
            pass
_csvs.sort(key=lambda p: ("train" not in os.path.basename(p).lower(), p))
print("label files found:", _csvs)
IMG_INDEX = {}
for _root in ROOTS:
    for _dp, _dirs, _files in os.walk(_root):
        if _dp.startswith("/kaggle/working"):
            continue
        for _fn in _files:
            if _fn.lower().endswith((".png", ".jpg", ".jpeg")):
                IMG_INDEX.setdefault(os.path.splitext(_fn)[0], os.path.join(_dp, _fn))
print("images found:", len(IMG_INDEX))
if not _csvs or not IMG_INDEX:
    raise SystemExit("APTOS not found. Run: !find /kaggle/input -maxdepth 3 | head -40 and send me the output.")
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else (
    "/content" if os.path.isdir("/content") else ".")
SIZE, BATCH, EPOCHS, LR, SEED = 256, 32, 10, 1e-4, 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
if device.type == "cpu":  # lighter settings so a CPU-only run finishes in reasonable time
    SIZE, EPOCHS = 224, 6
    print("CPU mode: image size", SIZE, "epochs", EPOCHS)

# %% labels and fixed 70/15/15 split (APTOS test labels are not public)
# some copies split the labels over several CSVs (train/valid/test): combine them all
df = pd.concat([pd.read_csv(p)[["id_code", "diagnosis"]] for p in _csvs]).drop_duplicates("id_code")  # 0-4
df = df[df["id_code"].isin(IMG_INDEX)].reset_index(drop=True)  # keep rows that have an image
print("labelled images usable:", len(df), "(APTOS train should be 3662)")
print(df["diagnosis"].value_counts().sort_index())

train_df, rest_df = train_test_split(
    df, test_size=0.30, stratify=df["diagnosis"], random_state=SEED)
val_df, test_df = train_test_split(
    rest_df, test_size=0.50, stratify=rest_df["diagnosis"], random_state=SEED)
train_df, val_df, test_df = [d.reset_index(drop=True) for d in (train_df, val_df, test_df)]

pd.concat([
    train_df.assign(split="train"),
    val_df.assign(split="val"),
    test_df.assign(split="test"),
]).to_csv(f"{OUT}/splits.csv", index=False)
print(len(train_df), len(val_df), len(test_df))


# %% preprocessing: crop black border, resize, cache as uint8 arrays
def load_image(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    keep = gray > 10
    rows, cols = np.where(keep.any(1))[0], np.where(keep.any(0))[0]
    if len(rows) and len(cols):
        img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def load_split(frame):
    paths = [IMG_INDEX[i] for i in frame["id_code"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(pool.map(load_image, paths))
    return np.stack(images), frame["diagnosis"].values


X_train, y_train = load_split(train_df)
X_val, y_val = load_split(val_df)
X_test, y_test = load_split(test_df)
print("loaded:", X_train.shape, X_val.shape, X_test.shape)

# %% dataset (same normalisation for train, val, test and later explanations)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
AUG = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
])


class DRData(Dataset):
    def __init__(self, X, y, train):
        self.X, self.y, self.train = X, y, train

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).permute(2, 0, 1).float() / 255.0
        if self.train:
            x = AUG(x)
        return (x - MEAN) / STD, int(self.y[i])


train_loader = DataLoader(DRData(X_train, y_train, True), BATCH, shuffle=True, num_workers=2)
val_loader = DataLoader(DRData(X_val, y_val, False), BATCH, num_workers=2)
test_loader = DataLoader(DRData(X_test, y_test, False), BATCH, num_workers=2)

# %% model: ResNet18 with ImageNet weights, 5 output classes
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 5)
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


@torch.no_grad()
def predict(loader):
    model.eval()
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    probs = np.concatenate(probs)
    return probs, probs.argmax(1)


# %% training: keep the epoch with the best validation QWK
best_qwk = -1.0
for epoch in range(EPOCHS):
    model.train()
    total = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    _, val_pred = predict(val_loader)
    qwk = cohen_kappa_score(y_val, val_pred, weights="quadratic")
    print(f"epoch {epoch + 1}/{EPOCHS}  loss {total / len(train_loader):.4f}  "
          f"val acc {accuracy_score(y_val, val_pred):.3f}  val QWK {qwk:.3f}")
    if qwk > best_qwk:
        best_qwk = qwk
        torch.save(model.state_dict(), f"{OUT}/resnet18_aptos.pt")

# %% final evaluation on the held-out test split
model.load_state_dict(torch.load(f"{OUT}/resnet18_aptos.pt", map_location=device))
probs, pred = predict(test_loader)
metrics = {
    "seed": SEED, "epochs": EPOCHS, "lr": LR, "image_size": SIZE,
    "best_val_qwk": best_qwk,
    "test_accuracy": accuracy_score(y_test, pred),
    "test_qwk": cohen_kappa_score(y_test, pred, weights="quadratic"),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
}
print(json.dumps(metrics, indent=2))
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

out = test_df[["id_code", "diagnosis"]].copy()
out["pred"] = pred
for k in range(5):
    out[f"p{k}"] = probs[:, k]
out.to_csv(f"{OUT}/test_predictions.csv", index=False)
print("saved: splits.csv, resnet18_aptos.pt, metrics.json, test_predictions.csv")