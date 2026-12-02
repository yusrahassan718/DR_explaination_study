# Do explanation maps for diabetic retinopathy grading point at lesions?

A small, reproducible study of how well Grad-CAM, Grad-CAM++ and Integrated Gradients
(a) localise retinal lesions and (b) are faithful to a DR grading model, with sanity checks.
One student, one model, one seed. It does **not** propose a new method, and similar studies exist
(see References). The value is a careful comparison with controls and honest limits.

**Status:** all experiments reported here are done.

## Questions
1. Which method localises lesions best on IDRiD, and is that localisation specific to the trained model?
2. Which method is most faithful (deletion/insertion), and does faithfulness differ between correct and wrong predictions?
3. Do the conclusions hold on IDRiD (different camera) and on APTOS test images?

## Data (not stored here)
| Dataset | Use | Source |
|---|---|---|
| APTOS 2019, 3,662 labelled images, grades 0-4 | baseline training/validation/test (stratified 70/15/15, seed 42); faithfulness on a random 200-image subset of the test split | Kaggle competition data. Copy used: user-uploaded 224x224 version `sovitrath/diabetic-retinopathy-224x224-2019-data` |
| IDRiD segmentation set, 81 images with pixel-level lesion masks | localisation and sanity checks | Porwal et al., *Data* 2018, 3(3):25 (check the licence on the source page). A Zenodo copy of the original files was used |

IDRiD grades for the 81 segmentation images could **not** be linked reliably (image-similarity matching
was not discriminative), so no IDRiD accuracy is reported and no analysis uses IDRiD grades.

## Pipeline
1. `01_train_aptos.py` - ResNet18 (ImageNet weights), 224 px, 6 epochs, Adam 1e-4, CPU run.
2. `02_explain_idrid.py` - explanations and metrics on the 81 IDRiD images.
3. `03_controls_and_aptos.py` - brightness baseline, optic-disc check, randomised-model sanity check,
   and faithfulness on APTOS.

## Results (means with 95% bootstrap intervals; details in `results/`)
**Baseline (APTOS test, n=550):** accuracy 0.809, QWK 0.881. Grade 3 recall is only 0.10.

**Localisation on IDRiD (n=81), pixel AUROC (0.5 = chance):**
| Method | Trained model | Layer4 + classifier randomised |
|---|---|---|
| Integrated Gradients | 0.727 [0.709, 0.745] | 0.664 [0.648, 0.679] |
| Grad-CAM++ | 0.662 [0.630, 0.691] | 0.466 [0.443, 0.489] |
| Grad-CAM | 0.633 [0.599, 0.666] | 0.551 [0.527, 0.576] |
| Brightness map (control) | 0.587 [0.563, 0.613] | - |
| Random map | 0.501 [0.487, 0.515] | - |

IG localises best but keeps about 72% of its above-chance AUROC after randomising the top of the network;
Grad-CAM keeps 38% and Grad-CAM++ none. So much of IG's advantage is not specific to what the model learned.

**Faithfulness, images predicted grade >= 1 (deletion lower is better, insertion higher is better,
both divided by the prediction's confidence):** Grad-CAM is best on both measures on APTOS and IDRiD;
IG and Grad-CAM++ beat random on deletion but are not distinguishable from random on insertion.
The method ranking is the same on both datasets.

**Correct vs wrong (APTOS subset, predicted grade >= 1, 64 vs 34 images):** no significant difference
for any method. Predicted-grade-0 images were analysed separately and are not interpretable with these
metrics (random maps behave very differently there).

Figures: `figures/`. Raw per-image outputs: `results/`.

## Limitations
- Single model and seed; short CPU training; third-party 224 px copy of APTOS; no tuning.
- 81 IDRiD images; APTOS faithfulness on a random 200-image subset (35 wrong predictions).
- The randomisation check resets only layer4 and the classifier, not the whole network.
- Many exploratory comparisons, no multiplicity correction.
- Deletion/insertion use a blurred-image baseline and depend on confidence; localisation and
  faithfulness measure different things.
- Grade-0 predictions excluded from the faithfulness comparisons.

## References (verified)
- Selvaraju et al., Grad-CAM, ICCV 2017, arXiv:1610.02391.
- Chattopadhay et al., Grad-CAM++, WACV 2018, arXiv:1710.11063.
- Sundararajan, Taly, Yan, Axiomatic Attribution for Deep Networks, ICML 2017, arXiv:1703.01365.
- Petsiuk, Das, Saenko, RISE (deletion/insertion metrics), BMVC 2018, arXiv:1806.07421.
- Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018, arXiv:1810.03292.
- Porwal et al., IDRiD dataset, *Data* 2018, 3(3):25.
- Nguyen et al., Lesion-Aware Explainable AI for DR Grading, arXiv:2611.19550 (2026).
- Verma et al., Explainable DR Classification Using Vision Foundation Models, arXiv:2608.28207 (2026).