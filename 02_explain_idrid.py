"""
Step 2: explanation maps for the APTOS-trained ResNet18, evaluated on IDRiD.

Run in a Kaggle notebook (GPU optional, Internet not needed) with these datasets attached:
  -  IDRiD "segmentation" dataset   (folder 'A. Segmentation')
  -  IDRiD "disease-grading" dataset (folder 'B. Disease Grading')
  -  "aptos-baseline" dataset        (resnet18_aptos.pt)

What it does, for each of the 81 lesion-annotated IDRiD images:
  1. predicts a DR grade with the baseline model,
  2. explains the predicted class with Grad-CAM, Grad-CAM++ and Integrated Gradients
     (plus a random-map baseline for comparison),
  3. measures lesion localisation (pointing game, enrichment, pixel AUROC) against the
     union of the microaneurysm, haemorrhage and exudate masks,
  4. measures faithfulness with deletion and insertion curves.
It also tries to find each image's true grade in the IDRiD grading set (by image
similarity), so correct and wrong predictions can be compared.
Outputs go to /kaggle/working: per-image CSV, summary CSV, example figure.
"""
# %% imports and settings
import glob
import os
import random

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
        raise SystemExit(f"Folder '{name}' not found. Attach the IDRiD datasets and re-run.")
    return hits[0]


SEG = find_dir("A. Segmentation")
GRD = find_dir("B. Disease Grading")
weights = glob.glob("/kaggle/input/**/resnet18_aptos.pt", recursive=True)
if not weights:
    raise SystemExit("resnet18_aptos.pt not found. Attach the aptos-baseline dataset.")
print("segmentation:", SEG, "\ngrading:", GRD, "\nweights:", weights[0])

seg_images = sorted(glob.glob(os.path.join(SEG, "1. Original Images", "**", "*.jpg"), recursive=True)
                    + glob.glob(os.path.join(SEG, "1. Original Images", "**", "*.JPG"), recursive=True))
print("segmentation images:", len(seg_images), "(expected 81)")


def lesion_mask(img_path, sid):
    """Union of the lesion masks for one image; a missing file means no lesion of that type."""
    split = "a. Training Set" if "Training" in img_path else "b. Testing Set"
    union, found = None, []
    for lesion in LESIONS:
        folder = [d for d in glob.glob(os.path.join(SEG, "2. All Segmentation Groundtruths",
                                                    split, "*")) if lesion in d]
        files = glob.glob(os.path.join(folder[0], f"{sid}_*")) if folder else []
        if files:
            m = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE) > 0
            union = m if union is None else (union | m)
            found.append(lesion)
    return union, found


# %% link segmentation images to their grading labels (by image similarity)
grading_imgs = sorted(glob.glob(os.path.join(GRD, "1. Original Images", "**", "*.jpg"), recursive=True)
                      + glob.glob(os.path.join(GRD, "1. Original Images", "**", "*.JPG"), recursive=True))
labels = {}
for csv in glob.glob(os.path.join(GRD, "2. Groundtruths", "**", "*.csv"), recursive=True):
    d = pd.read_csv(csv)
    d.columns = [c.strip().lower() for c in d.columns]
    name_col = [c for c in d.columns if "image" in c][0]
    grade_col = [c for c in d.columns if "retinopathy" in c or "grade" in c][0]
    split = "train" if "train" in os.path.basename(csv).lower() else "test"
    for n, g in zip(d[name_col], d[grade_col]):
        labels[(split, str(n).strip())] = int(g)
print("grading labels read:", len(labels), "| grading images:", len(grading_imgs))

grade_of = {}  # segmentation image id -> true grade
if grading_imgs and labels:
    G = np.stack([thumbnail(p) for p in grading_imgs])
    for p in seg_images:
        sid = os.path.splitext(os.path.basename(p))[0]
        corr = G @ thumbnail(p)
        j = int(np.argmax(corr))
        if corr[j] >= MATCH_CORR:
            gsplit = "train" if "Training" in grading_imgs[j] else "test"
            gname = os.path.splitext(os.path.basename(grading_imgs[j]))[0]
            if (gsplit, gname) in labels:
                grade_of[sid] = labels[(gsplit, gname)]
print(f"segmentation images linked to a grade: {len(grade_of)} of {len(seg_images)}")
if not grade_of:
    print("NOTE: no links found, so correct-vs-wrong analysis will not be possible. "
          "Send me this output.")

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


# %% run all images
rng = np.random.default_rng(SEED)
METHODS = ["gradcam", "gradcampp", "ig", "random"]
rows, store_for_fig = [], []
for p in seg_images:
    sid = os.path.splitext(os.path.basename(p))[0]
    union, found = lesion_mask(p, sid)
    if union is None:
        continue
    img_full = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    box = crop_box(img_full)
    img = prep_image(img_full, box)
    lesion = prep_mask(union, box)

    x = to_tensor(img)
    x_blur = to_tensor(cv2.GaussianBlur(img, (0, 0), 10))
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    pred = int(probs.argmax())

    maps = cam_maps(x, pred)
    maps["ig"] = integrated_gradients(x, pred)
    maps["random"] = cv2.GaussianBlur(rng.random((SIZE, SIZE)).astype(np.float32), (0, 0), 6)

    row = {"id": sid, "pred": pred, "p_pred": float(probs[pred]),
           "true_grade": grade_of.get(sid, np.nan), "lesion_frac": float(lesion.mean()),
           "lesion_types": "+".join(found)}
    row["correct"] = (float(pred == row["true_grade"]) if sid in grade_of else np.nan)
    for name in METHODS:
        m = maps[name]
        row[f"{name}_hit"] = pointing_hit(m, lesion)
        row[f"{name}_enrich"] = enrichment(m, lesion)
        row[f"{name}_auroc"] = pixel_auroc(m, lesion)
        row[f"{name}_del"] = curve_auc(prob_curve(x, x_blur, m, pred, "deletion"))
        row[f"{name}_ins"] = curve_auc(prob_curve(x, x_blur, m, pred, "insertion"))
    rows.append(row)
    store_for_fig.append((sid, img, lesion, maps, pred, row["true_grade"]))
    print(sid, "pred", pred, "true", row["true_grade"])

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/explanation_metrics_per_image.csv", index=False)
print("images analysed:", len(df))

# %% summary with bootstrap 95% intervals
groups = {"all": df}
if df["correct"].notna().any():
    groups["correct"] = df[df["correct"] == 1]
    groups["wrong"] = df[df["correct"] == 0]
groups["pred_grade_0"] = df[df["pred"] == 0]
groups["pred_grade_1plus"] = df[df["pred"] >= 1]
summary = []
for gname, gd in groups.items():
    for name in METHODS:
        for metric in ["hit", "enrich", "auroc", "del", "ins"]:
            vals = gd[f"{name}_{metric}"].dropna().values
            lo, hi = bootstrap_ci(vals)
            summary.append({"group": gname, "method": name, "metric": metric, "n": len(vals),
                            "mean": float(vals.mean()) if len(vals) else np.nan,
                            "ci_low": lo, "ci_high": hi})
summary = pd.DataFrame(summary)
summary.to_csv(f"{OUT}/explanation_summary.csv", index=False)
print(summary[summary.group == "all"].pivot(index="method", columns="metric", values="mean").round(3))

# %% example figure: 6 images, original with lesion outline + three maps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

picked = store_for_fig[:6]
fig, axes = plt.subplots(len(picked), 4, figsize=(9, 2.2 * len(picked)))
axes = np.atleast_2d(axes)
for r, (sid, img, lesion, maps, pred, true) in enumerate(picked):
    contours, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    base = img.copy()
    cv2.drawContours(base, contours, -1, (0, 255, 0), 1)
    axes[r, 0].imshow(base)
    axes[r, 0].set_ylabel(f"{sid}\npred {pred}, true {true}", fontsize=7)
    for c, name in enumerate(["gradcam", "gradcampp", "ig"], start=1):
        heat = cv2.cvtColor(cv2.applyColorMap((maps[name] * 255).astype(np.uint8), cv2.COLORMAP_JET),
                            cv2.COLOR_BGR2RGB)
        axes[r, c].imshow(cv2.addWeighted(img, 0.55, heat, 0.45, 0))
        if r == 0:
            axes[r, c].set_title({"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++",
                                  "ig": "Integrated Gradients"}[name], fontsize=8)
for a in axes.ravel():
    a.set_xticks([])
    a.set_yticks([])
axes[0, 0].set_title("Image + lesions (green)", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/example_explanations.png", dpi=170)
print("saved: explanation_metrics_per_image.csv, explanation_summary.csv, example_explanations.png")