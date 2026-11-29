# ML Experiment Log — CNN Defect Classification

**Project:** Solar Panel Defect & Output Degradation Forecaster  
**Experiment:** Initial 12-class infrared image-classification baseline  
**Status:** Data pipeline and first training pass completed; diagnostic investigation ongoing  
**Last updated:** 2026-11-29

> This log records observed results, not target or claimed final performance. The model is an early baseline and is not ready for integration or deployment.

## 1. Dataset and data-quality checks

Dataset: RaptorMaps InfraredSolarModules  
Image-level target: `anomaly_class` from `module_metadata.json`

The original ZIP in Google Drive was checked and contained **20,000 image files**. The complete extracted copy currently used in Colab was:

```text
/content/solar_dataset/InfraredSolarModules/
├── images/
└── module_metadata.json
```

The Google Drive extracted copy was incomplete (7,347 images), so it was not used for this experiment. The original ZIP remains the recovery source. The dataset itself is not committed to GitHub.

Verified data checks:

| Check | Observed result |
|---|---:|
| Metadata records | 20,000 |
| Image files found at active Colab path | 20,000 |
| Missing images | 0 |
| Image dimensions (PIL width, height) | 24 × 40 |
| Image mode | L (grayscale, one channel) |
| Image format | JPEG |
| Corrupted images found by inspection | 0 |
| Number of classes | 12 |

The images are represented for PyTorch as `[1, 40, 24]` (channels, height, width). Pixel values are converted to float32 and scaled from the 0–255 range to 0–1.

## 2. Class distribution

Original metadata distribution:

| Class | Images |
|---|---:|
| No-Anomaly | 10,000 |
| Cell | 1,877 |
| Vegetation | 1,639 |
| Diode | 1,499 |
| Cell-Multi | 1,288 |
| Shadowing | 1,056 |
| Cracking | 940 |
| Offline-Module | 827 |
| Hot-Spot | 249 |
| Hot-Spot-Multi | 246 |
| Soiling | 204 |
| Diode-Multi | 175 |
| **Total** | **20,000** |

The data is substantially imbalanced. Stratification preserves these class proportions in each split; it does not make the classes equally sized.

## 3. Train / validation / test split

A stratified split was created with `random_state=42`:

- Training: 70% (14,000 images)
- Validation: 15% (3,000 images)
- Test: 15% (3,000 images)

Observed split counts:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Cell | 1,314 | 282 | 281 |
| Cell-Multi | 902 | 193 | 193 |
| Cracking | 658 | 141 | 141 |
| Diode | 1,049 | 225 | 225 |
| Diode-Multi | 123 | 26 | 26 |
| Hot-Spot | 174 | 38 | 37 |
| Hot-Spot-Multi | 172 | 37 | 37 |
| No-Anomaly | 7,000 | 1,500 | 1,500 |
| Offline-Module | 579 | 124 | 124 |
| Shadowing | 739 | 158 | 159 |
| Soiling | 143 | 30 | 31 |
| Vegetation | 1,147 | 246 | 246 |
| **Total** | **14,000** | **3,000** | **3,000** |

Image-ID overlap checks returned zero for train-validation, train-test, and validation-test. The test set has not been used for model selection or reported evaluation.

## 4. PyTorch input pipeline

Implemented a custom `SolarImageDataset` and PyTorch `DataLoader` objects.

Verified batch output:

```text
Image batch shape: torch.Size([64, 1, 40, 24])
Label batch shape: torch.Size([64])
Image dtype: torch.float32
Label dtype: torch.int64
Pixel range in inspected batch: 0.007843... to 1.0
```

Batch size: 64. Training loader shuffles examples; validation and test loaders do not.

## 5. Initial CNN baseline

A small custom CNN was implemented for the low-resolution grayscale images:

1. Conv2d: 1 → 16 channels, 3×3 kernel, padding 1; ReLU; 2×2 max pooling.
2. Conv2d: 16 → 32 channels, 3×3 kernel, padding 1; ReLU; 2×2 max pooling.
3. Conv2d: 32 → 64 channels, 3×3 kernel, padding 1; ReLU.
4. Adaptive average pooling to 1×1.
5. Flatten, Dropout(0.3), and Linear(64, 12).

A forward-pass check succeeded:

```text
Input:  [64, 1, 40, 24]
Output: [64, 12]
```

The output contains 12 raw logits per image. Cross-entropy loss is applied directly to logits; no Softmax is added to the model's forward pass.

## 6. Initial training configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Weighted CrossEntropyLoss |
| Batch size | 64 |
| Device used | CPU |
| Class-weight formula | N / (C × class_count) |

Class weights were calculated in the same sorted class order used by the label mapping. The observed values were:

| Class | Weight |
|---|---:|
| Cell | 0.8879 |
| Cell-Multi | 1.2934 |
| Cracking | 1.7730 |
| Diode | 1.1122 |
| Diode-Multi | 9.4851 |
| Hot-Spot | 6.7050 |
| Hot-Spot-Multi | 6.7829 |
| No-Anomaly | 0.1667 |
| Offline-Module | 2.0150 |
| Shadowing | 1.5787 |
| Soiling | 8.1585 |
| Vegetation | 1.0171 |

Class weighting changes the loss contribution of examples from each class; it does not create additional images or oversample minority classes.

## 7. First-epoch results

One training epoch was completed on CPU.

| Metric | Training | Validation |
|---|---:|---:|
| Loss | 2.4787 | 2.4588 |
| Accuracy | 13.91% | 11.47% |
| Macro F1 | 0.0693 | 0.0374 |

These results are poor and are recorded as an early diagnostic baseline only. They must not be presented as final model performance.

### Validation prediction distribution after epoch 1

| Predicted class | Count |
|---|---:|
| Cracking | 2,446 |
| No-Anomaly | 290 |
| Shadowing | 188 |
| Cell | 76 |
| Cell-Multi | 0 |
| Diode | 0 |
| Diode-Multi | 0 |
| Hot-Spot | 0 |
| Hot-Spot-Multi | 0 |
| Offline-Module | 0 |
| Soiling | 0 |
| Vegetation | 0 |
| **Total** | **3,000** |

The model is heavily biased toward predicting Cracking (81.53% of validation predictions). Its Cracking recall was 0.8652, but precision was only 0.0499. Eight classes received no predictions.

The full class-wise validation report from this run:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Cell | 0.0921 | 0.0248 | 0.0391 | 282 |
| Cell-Multi | 0.0000 | 0.0000 | 0.0000 | 193 |
| Cracking | 0.0499 | 0.8652 | 0.0943 | 141 |
| Diode | 0.0000 | 0.0000 | 0.0000 | 225 |
| Diode-Multi | 0.0000 | 0.0000 | 0.0000 | 26 |
| Hot-Spot | 0.0000 | 0.0000 | 0.0000 | 38 |
| Hot-Spot-Multi | 0.0000 | 0.0000 | 0.0000 | 37 |
| No-Anomaly | 0.6862 | 0.1327 | 0.2223 | 1,500 |
| Offline-Module | 0.0000 | 0.0000 | 0.0000 | 124 |
| Shadowing | 0.0851 | 0.1013 | 0.0925 | 158 |
| Soiling | 0.0000 | 0.0000 | 0.0000 | 30 |
| Vegetation | 0.0000 | 0.0000 | 0.0000 | 246 |
| **Macro average** | **0.0761** | **0.0937** | **0.0374** | **3,000** |

## 8. Small-batch overfitting diagnostic — in progress

A separate, freshly initialized CNN was trained repeatedly on one fixed batch of 64 training images, using ordinary (unweighted) CrossEntropyLoss and Adam at learning rate 0.001.

| Step | Loss | Accuracy |
|---:|---:|---:|
| 10 | 2.2006 | 51.56% |
| 20 | 1.9588 | 51.56% |
| 30 | 1.8241 | 51.56% |
| 40 | 1.6957 | 51.56% |
| 50 | 1.7484 | 51.56% |

Loss decreased initially, but accuracy stayed at 51.56%. This diagnostic is **not yet conclusive**. The actual-versus-predicted class counts for this fixed batch still need to be inspected to determine whether the model is predicting a dominant class.

## 9. Current interpretation and next actions

**Observed issue:** The first baseline exhibits severe prediction bias and very low validation Macro F1.

**Not yet established:** The root cause. One epoch is insufficient to determine whether this is primarily caused by training duration, class imbalance, optimization, image-label mapping, batch composition, preprocessing, or architecture.

Next steps:

1. Inspect actual versus predicted class counts on the fixed 64-image diagnostic batch.
2. Verify label-to-index mapping, labels returned by the Dataset, and batch class composition.
3. Confirm that the small-batch test can fit a fixed batch before scaling up training.
4. Review training/validation behaviour and adjust the baseline based on evidence.
5. Keep the test set untouched until model selection is complete.
6. Consider GPU training for iteration speed; the first experiment ran on CPU.

No final accuracy claim is made. No model checkpoint has been selected. Segmentation and power-output forecasting have not been trained in this experiment.

## 10. Reproducibility and data handling

- The raw dataset and extracted images are intentionally excluded from Git.
- Keep the original 20,000-image ZIP in Drive as the recovery copy.
- Colab `/content` storage is temporary; re-extract from the ZIP after a runtime reset.
- Record random seeds, configurations, and actual results for future runs.
- This is an ongoing experiment, not a production-ready model.
