# Surface Defect Detection on KolektorSDD2

Four deep learning solutions and a state-of-the-art benchmark for image-level surface defect detection on the Kolektor Surface-Defect Dataset 2 (KSDD2).

**CEAI412 – Deep Learning · Fall 2026 · Final Project**
College of Computer Science & Engineering, Department of CS and AI

## Team

| Folder | Solution | Member |
|---|---|---|
| `solution_1_cnn` | #1 Custom CNN-5, trained from scratch (supervised) | Mohammed Alharbi |
| `solution_2_efficientnet` | #2 EfficientNet-B0, frozen ImageNet features (transfer learning) | Abdulelah Saeed Binmahfood |
| `solution_3_autoencoder` | #3 Convolutional autoencoder (unsupervised) | Mohammed Abdullah Alghamdi |
| `solution_4_vit` | #4 Vision Transformer ViT-B/16, fine-tuned | Yazan Saeed Alghamdi |
| `soa_supersimplenet` | SOA benchmark: SuperSimpleNet (Rolih et al., 2025) | Khaled Faiz Almalki |

## Results (official test set: 1,004 images, 110 defective)

| Solution | AP | AUROC | Precision | Recall | F1 | Inference (T4, batch 1) |
|---|---|---|---|---|---|---|
| #1 Custom CNN-5 | 0.854 | 0.950 | 0.934 | 0.645 | 0.763 | 3.83 ms |
| #2 EfficientNet-B0 | 0.845 | 0.950 | 0.986 | 0.654 | 0.787 | 8.04 ms |
| #3 Autoencoder | 0.768 | 0.915 | 0.790 | 0.582 | 0.670 | 4.75 ms |
| #4 ViT-B/16 | 0.880 | 0.956 | 0.884 | 0.764 | 0.820 | 13.20 ms |
| SOA SuperSimpleNet | 0.977 | 0.996 | 0.960 | 0.864 | 0.909 | 65.16 ms |

Inference time is the model forward pass only on an NVIDIA Tesla T4: 30 warm-up passes, then the mean of 100 timed passes with CUDA synchronization. The full analysis is in the final report.

## Dataset

The dataset is **not** included in this repository.

1. Download KolektorSDD2 from https://www.vicos.si/resources/kolektorsdd2/ (license CC BY-NC-SA 4.0).
2. Use the official train/test split: 2,331 training images (246 defective) and 1,004 test images (110 defective).
3. Exclude the duplicate file `train/10301 (copy).png`.

Each notebook explains where it expects the dataset folder. The SOA notebook downloads it automatically with the official SuperSimpleNet script.

## Repository structure

```
ksdd2-surface-defect-detection/
├── solution_1_cnn/
│   └── CustomCNN_KSDD2_Final.ipynb
├── solution_2_efficientnet/
│   ├── Solution2_EfficientNetB0_KSDD2_Final.ipynb
│   └── EfficientNetB0_10epochs.pth
├── solution_3_autoencoder/
│   ├── Autoencoder_Final.ipynb
│   └── Autoencoder_T4_Benchmark.ipynb
├── solution_4_vit/
│   ├── ViT_Experiments.ipynb
│   └── ViT_Final_Model_T4_Benchmark.ipynb
└── soa_supersimplenet/
    └── SOA_SuperSimpleNet_KSDD2_final.ipynb
```

## How to run

All notebooks were run on Google Colab with an NVIDIA Tesla T4 GPU, except where noted. Open a notebook in Colab, choose **Runtime → Change runtime type → GPU**, then **Runtime → Run all**.

| Solution | Run order | Environment |
|---|---|---|
| #1 Custom CNN-5 | `CustomCNN_KSDD2_Final.ipynb` | Colab T4, PyTorch |
| #2 EfficientNet-B0 | `Solution2_EfficientNetB0_KSDD2_Final.ipynb` (trained weights: `EfficientNetB0_10epochs.pth`) | Colab T4, PyTorch, torchvision, scikit-learn |
| #3 Autoencoder | 1. `Autoencoder_Final.ipynb` (training) → 2. `Autoencoder_T4_Benchmark.ipynb` (T4 timing) | Training on an Apple M4 Pro (MPS), benchmark on Colab T4 |
| #4 ViT-B/16 | 1. `ViT_Experiments.ipynb` (experiments) → 2. `ViT_Final_Model_T4_Benchmark.ipynb` (final model and timing) | Colab T4, PyTorch, torchvision |
| SOA SuperSimpleNet | `SOA_SuperSimpleNet_KSDD2_final.ipynb` | Installs its own Python 3.10 environment (PyTorch 2.1.0 + CUDA 11.8, Anomalib 0.7.0, PyTorch Lightning 1.9.5) inside Colab |

**SOA note:** the trained weights are not included in this repository because of their size. With `TRAIN = False` the notebook expects them in the owner's Google Drive; to reproduce from scratch, set `TRAIN = True` (300 epochs, about 3.7 h, needs a GPU with more memory than a T4; we used an A100 80 GB).

## References

- B. Rolih, M. Fučka, D. Skočaj, "No Label Left Behind: A Unified Surface Defect Detection Model for All Supervision Regimes," *Journal of Intelligent Manufacturing*, 2025. Official code: https://github.com/blaz-r/SuperSimpleNet
- J. Božič, D. Tabernik, D. Skočaj, "Mixed supervision for surface-defect detection: from weakly to fully supervised learning," *Computers in Industry*, 2021 (KolektorSDD2).
