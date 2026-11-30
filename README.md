# CNN Architectures: Build It vs. Transfer It

A systematic PyTorch study comparing custom from-scratch implementations of **ResNet-18** and **AlexNet** against ImageNet-pretrained transfer learning across multiple fine-tuning depths and dataset sizes on **CIFAR-10**.

## Experiment Overview
* **Dataset:** `uoft-cs/cifar10` (`64×64`, ImageNet normalization)
  * **Standard Regime:** 5,000 train images (500/class, `seed=42`) | 2,000 test images
  * **Low-Data Regime:** 500 train images (50/class, `seed=42`) | 2,000 test images
* **Training Protocol:** 10 epochs, Batch Size 64, `AdamW` (`weight_decay=1e-4`), differential LR (`1e-3` new head / scratch, `1e-4` pretrained layers), with frozen `BatchNorm` layers locked in `.eval()` mode.

## Fine-Tuning Matrix
| Run | ResNet-18 Configuration | AlexNet Configuration |
| :--- | :--- | :--- |
| **S** | Custom implementation (from scratch) | Custom implementation (from scratch) |
| **L0 / A0** | Pretrained; `fc` only | Pretrained; final `Linear` layer only |
| **L1 / A1** | Pretrained; `layer4` + `fc` | Pretrained; full 3-layer FC classifier |
| **L2** | Pretrained; `layer3` + `layer4` + `fc` | — |
| **L3 / A3** | Pretrained; full network fine-tuning | Pretrained; full network fine-tuning |

## Team & Deliverables
* **Notebook:** `notebooks/CNN_A1_Team<No>_<Name1>_<Name2>_<Name3>_<Name4>.ipynb`
* **Report:** `report/CNN_A1_Team<No>_<Name1>_<Name2>_<Name3>_<Name4>.pdf`
