"""
Step 3: controls for the explanation study, plus faithfulness on APTOS.

Part A (IDRiD, 81 lesion-annotated images)
  - adds a plain "brightness" map as an extra baseline,
  - measures how much of each map sits on the optic disc (a non-lesion bright structure)
    and re-computes lesion AUROC with the optic disc excluded,
  - repeats the localisation metrics with a RANDOMISED model (layer4 + classifier reset)
    as a sanity check: maps that do not change when the model is destroyed do not
    reflect what the model learned.
Part B (APTOS test split, 550 images with true grades)
  - deletion/insertion faithfulness for correct vs wrong predictions, and for comparison with IDRiD.
  - deletion/insertion are also reported divided by the model's confidence ("_norm"),
    because the raw scores depend strongly on how confident the prediction is.

Attach to the Kaggle notebook: IDRiD "segmentation" dataset, "aptos-baseline", and the
APTOS copy (sovitrath/diabetic-retinopathy-224x224-2019-data). GPU optional; no Internet needed.
Outputs: /kaggle/working/controls_idrid.csv and aptos_faithfulness.csv
"""
# %% imports and settings
import glob
import os
import random

import copy

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision import models

SEED, SIZE = 42, 224          # image size must match the baseline (224)
IG_STEPS, DEL_STEPS = 32, 20  # Integrated Gradients steps; points on deletion/insertion curves
DILATE_PX = 3                 # tolerance (pixels at 224x224) for the pointing game
MATCH_CORR = 0.98             # similarity needed to link a segmentation image to a grading image
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
LESIONS = ["Microaneurysms", "Haemorrhages", "Hard Exudates", "Soft Exudates"]  # optic disc excluded

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# %% numpy helpers (no torch needed)
# <<helpers
def crop_box(img_rgb):
    """Bounding box of the non-black part of a fundus photo."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    keep = gray > 10
    rows, cols = np.where(keep.any(1))[0], np.where(keep.any(0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, img_rgb.shape[0], 0, img_rgb.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def prep_image(img_rgb, box):
    r0, r1, c0, c1 = box
    return cv2.resize(img_rgb[r0:r1, c0:c1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def prep_mask(mask_full, box):
    """Crop like the image, shrink with area averaging so tiny lesions are not lost."""
    r0, r1, c0, c1 = box
    small = cv2.resize(mask_full[r0:r1, c0:c1].astype(np.float32), (SIZE, SIZE),
                       interpolation=cv2.INTER_AREA)
    return small > 0


def thumbnail(path):
    g = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-8)


def pointing_hit(m, lesion):
    """1 if the strongest point of the map lies on (or within DILATE_PX of) a lesion."""
    k = np.ones((2 * DILATE_PX + 1, 2 * DILATE_PX + 1), np.uint8)
    dil = cv2.dilate(lesion.astype(np.uint8), k).astype(bool)
    y, x = np.unravel_index(np.argmax(m), m.shape)
    return float(dil[y, x])


def enrichment(m, lesion):
    """Share of map mass on lesions divided by the share of image area they cover (1 = chance)."""
    if m.sum() <= 0 or lesion.mean() == 0:
        return np.nan
    return float((m * lesion).sum() / m.sum() / lesion.mean())


def pixel_auroc(m, lesion):
    if lesion.sum() == 0 or lesion.all():
        return np.nan
    return float(roc_auc_score(lesion.ravel(), m.ravel()))


def top_fraction_masks(importance, steps):
    """steps+1 boolean masks: the k-th marks the top k/steps share of pixels by importance."""
    flat = importance.ravel()
    order = np.argsort(-flat, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(flat.size)
    return [(rank < round(k / steps * flat.size)).reshape(importance.shape)
            for k in range(steps + 1)]


def curve_auc(values):
    trap = getattr(np, "trapezoid", None) or np.trapz  # name differs across NumPy versions
    return float(trap(values, np.linspace(0, 1, len(values))))


def bootstrap_ci(values, n=2000, seed=SEED):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
# helpers>>

# %% locate data
def find_dir(name):
    hits = [h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if os.path.isdir(h)]
    if not hits:
        raise SystemExit(f"Folder '{name}' not found. Attach the needed datasets and re-run.")
    return hits[0]


SEG = find_dir("A. Segmentation")
weights = glob.glob("/kaggle/input/**/resnet18_aptos.pt", recursive=True)
if not weights:
    raise SystemExit("resnet18_aptos.pt not found. Attach the aptos-baseline dataset.")
seg_images = sorted(glob.glob(os.path.join(SEG, "1. Original Images", "**", "*.jpg"), recursive=True)
                    + glob.glob(os.path.join(SEG, "1. Original Images", "**", "*.JPG"), recursive=True))
print("segmentation images:", len(seg_images), "(expected 81)")


def region_mask(img_path, sid, names):
    """Union of the ground-truth masks whose folder name contains one of `names`."""
    split = "a. Training Set" if "Training" in img_path else "b. Testing Set"
    union = None
    for folder in glob.glob(os.path.join(SEG, "2. All Segmentation Groundtruths", split, "*")):
        if any(n in folder for n in names):
            files = glob.glob(os.path.join(folder, f"{sid}_*"))
            if files:
                m = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE) > 0
                union = m if union is None else (union | m)
    return union


# %% model
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 5)
model.load_state_dict(torch.load(weights[0], map_location=device))
model = model.to(device).eval()


def to_tensor(img_uint8):
    x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().div(255.0)[None].to(device)
    return (x - MEAN) / STD


def cam_maps(x, target):
    """Grad-CAM and Grad-CAM++ on the last convolutional block (layer4)."""
    store = {}
    hook = model.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    logits = model(x)
    hook.remove()
    A = store["a"]
    g = torch.autograd.grad(logits[0, target], A)[0]
    out = {}
    w = g.mean((2, 3), keepdim=True)
    out["gradcam"] = F.relu((w * A).sum(1, keepdim=True))
    g2, g3 = g ** 2, g ** 3
    denom = 2 * g2 + A.sum((2, 3), keepdim=True) * g3
    alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
    w = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    out["gradcampp"] = F.relu((w * A).sum(1, keepdim=True))
    maps = {}
    for k, v in out.items():
        v = F.interpolate(v, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
        v = v.detach().cpu().numpy()
        maps[k] = v / (v.max() + 1e-8)
    return maps


def integrated_gradients(x, target):
    """Integrated Gradients from a black image; |attribution| summed over channels, lightly blurred."""
    base = ((torch.zeros_like(x) - MEAN) / STD)
    alphas = torch.linspace(0, 1, IG_STEPS, device=device).view(-1, 1, 1, 1)
    xs = (base + alphas * (x - base)).detach().requires_grad_(True)
    score = model(xs)[:, target].sum()
    grads = torch.autograd.grad(score, xs)[0]
    attr = ((x - base)[0] * grads.mean(0)).abs().sum(0).detach().cpu().numpy()
    attr = cv2.GaussianBlur(attr, (0, 0), 3)
    return attr / (attr.max() + 1e-8)


@torch.no_grad()
def prob_curve(x, x_blur, importance, target, mode):
    """Probability of the predicted class as the most important pixels are removed/inserted."""
    batch = []
    for m in top_fraction_masks(importance, DEL_STEPS):
        mt = torch.from_numpy(m).to(device)[None, None]
        batch.append((torch.where(mt, x_blur, x) if mode == "deletion"
                      else torch.where(mt, x, x_blur))[0])
    return torch.softmax(model(torch.stack(batch)), 1)[:, target].cpu().numpy()


# %% shared helpers for this script
def brightness_map(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 3)
    return (g - g.min()) / (g.max() - g.min() + 1e-8)


def faith(x, x_blur, m, pred, p):
    d = curve_auc(prob_curve(x, x_blur, m, pred, "deletion"))
    i = curve_auc(prob_curve(x, x_blur, m, pred, "insertion"))
    return {"del": d, "ins": i, "del_norm": d / p, "ins_norm": i / p}


def get_maps(x, pred, rng, with_brightness_img=None):
    maps = cam_maps(x, pred)
    maps["ig"] = integrated_gradients(x, pred)
    maps["random"] = cv2.GaussianBlur(rng.random((SIZE, SIZE)).astype(np.float32), (0, 0), 6)
    if with_brightness_img is not None:
        maps["brightness"] = brightness_map(with_brightness_img)
    return maps


# %% Part A: IDRiD controls
trained_model = model
rand_model = copy.deepcopy(model)
torch.manual_seed(SEED)
for mod in list(rand_model.layer4.modules()) + [rand_model.fc]:
    if hasattr(mod, "reset_parameters"):
        mod.reset_parameters()
rand_model = rand_model.to(device).eval()

rng = np.random.default_rng(SEED)
rowsA = []
for p in seg_images:
    sid = os.path.splitext(os.path.basename(p))[0]
    lesion_full = region_mask(p, sid, LESIONS)
    if lesion_full is None:
        continue
    od_full = region_mask(p, sid, ["Optic Disc"])
    img_full = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    box = crop_box(img_full)
    img = prep_image(img_full, box)
    lesion = prep_mask(lesion_full, box)
    od = prep_mask(od_full, box) if od_full is not None else np.zeros_like(lesion)
    x = to_tensor(img)
    x_blur = to_tensor(cv2.GaussianBlur(img, (0, 0), 10))

    model = trained_model
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    pred = int(probs.argmax())
    for tag in ["trained", "randomised"]:
        model = trained_model if tag == "trained" else rand_model
        maps = get_maps(x, pred, rng, img if tag == "trained" else None)
        if tag == "randomised":
            maps.pop("random", None)
        for name, m in maps.items():
            row = {"id": sid, "model": tag, "method": name, "pred": pred,
                   "p_pred": float(probs[pred]), "lesion_frac": float(lesion.mean()),
                   "od_frac": float(od.mean()),
                   "hit": pointing_hit(m, lesion), "enrich": enrichment(m, lesion),
                   "auroc": pixel_auroc(m, lesion),
                   "auroc_noOD": pixel_auroc(m[~od], lesion[~od]),
                   "od_enrich": enrichment(m, od)}
            if tag == "trained":
                row.update(faith(x, x_blur, m, pred, float(probs[pred])))
            rowsA.append(row)
    model = trained_model
    print("A", sid)

A = pd.DataFrame(rowsA)
A.to_csv(f"{OUT}/controls_idrid.csv", index=False)
print(A.groupby(["model", "method"])[["hit", "enrich", "auroc", "auroc_noOD", "od_enrich"]].mean().round(3))

# %% Part B: APTOS test split faithfulness
N_APTOS = None  # set e.g. 200 to run faster
pred_files = glob.glob("/kaggle/input/**/test_predictions.csv", recursive=True)
tp = pd.read_csv(pred_files[0])
IMG_INDEX = {}
for _dp, _dirs, _files in os.walk("/kaggle/input"):
    for _fn in _files:
        if _fn.lower().endswith((".png", ".jpg", ".jpeg")):
            IMG_INDEX.setdefault(os.path.splitext(_fn)[0], os.path.join(_dp, _fn))
tp = tp[tp["id_code"].isin(IMG_INDEX)].reset_index(drop=True)
print("APTOS test images found:", len(tp), "(expected 550)")
if len(tp) == 0:
    raise SystemExit("APTOS images not found. Attach the APTOS dataset used for training.")
if N_APTOS:
    tp = tp.sample(N_APTOS, random_state=SEED).reset_index(drop=True)

model = trained_model
rng = np.random.default_rng(SEED)
rowsB = []
for k, r in tp.iterrows():
    img_full = cv2.cvtColor(cv2.imread(IMG_INDEX[r["id_code"]]), cv2.COLOR_BGR2RGB)
    img = prep_image(img_full, crop_box(img_full))
    x = to_tensor(img)
    x_blur = to_tensor(cv2.GaussianBlur(img, (0, 0), 10))
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    pred = int(probs.argmax())
    maps = get_maps(x, pred, rng)
    for name, m in maps.items():
        row = {"id": r["id_code"], "method": name, "diagnosis": int(r["diagnosis"]), "pred": pred,
               "pred_in_csv": int(r["pred"]), "p_pred": float(probs[pred]),
               "correct": float(pred == int(r["diagnosis"]))}
        row.update(faith(x, x_blur, m, pred, float(probs[pred])))
        rowsB.append(row)
    if (k + 1) % 25 == 0:
        print("B", k + 1, "of", len(tp))
        pd.DataFrame(rowsB).to_csv(f"{OUT}/aptos_faithfulness.csv", index=False)

B = pd.DataFrame(rowsB)
B.to_csv(f"{OUT}/aptos_faithfulness.csv", index=False)
print("prediction agrees with test_predictions.csv:", round((B["pred"] == B["pred_in_csv"]).mean(), 3))
print(B.groupby(["method", "correct"])[["del_norm", "ins_norm", "del", "ins"]].mean().round(3))
print("saved: controls_idrid.csv, aptos_faithfulness.csv")