<h1 align="center">
  TSO-LPR: Teacher-Guided Super-Resolution OCR-Based License Plate Recognition
</h1>

<p align="center">
  Sanghyeok Chung,
  Donggun Kim,
  Jeongbin You,
  Younghyuk Kim,
  Yoonsuk Hyun<sup>*</sup>,
  Seungsang Oh<sup>*</sup>
</p>

<p align="center">
  <em>Department of Mathematics, Korea University, South Korea</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Conference-AAAI%202027-blue" alt="AAAI 2027">
  <img src="https://img.shields.io/badge/ICPR%202026%20LRLPR%20Competition-1st%20Place-success" alt="ICPR 2026">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache-2.0 License">
  </a>
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
</p>

---

This is the official repository for **TSO-LPR (AAAI 2027)**, a teacher-guided, recognition-aware SR–OCR framework for low-resolution license plate recognition (LRLPR).

TSO-LPR aims to accurately recognize license plate characters from severely degraded images by jointly optimizing super-resolution (SR) and optical character recognition (OCR).

🏆 **TSO-LPR achieved 1st place in the <a href="https://icpr26lrlpr.github.io/#citation">ICPR 2026 Competition on Low-Resolution License Plate Recognition</a>.**


---

## 🔍 Overview

<p align="center">
  <img src="figure/TSO-LPR.svg" width="100%" alt="TSO-LPR Architecture">
</p>

TSO-LPR consists of four key components designed to improve recognition accuracy under severe low-resolution conditions:

- **Recognition-Aware SR–OCR Learning**  
  Jointly optimizes SR and OCR in an end-to-end manner, allowing recognition gradients to guide the SR module toward generating OCR-friendly representations rather than merely enhancing visual quality.

- **Teacher-Guided Student Learning**  
  Transfers intermediate OCR features and output distributions from an EMA teacher receiving cleaner HR-derived inputs to a student receiving degraded LR inputs. The teacher is used only during training.

- **Recognition-Targeted Fine-Tuning (RT-FT)**  
  Jointly fine-tunes the SR and OCR modules using only the OCR loss, shifting the optimization focus from image reconstruction and knowledge distillation to recognition accuracy.

- **Character-Constrained Masking Augmentation (CMA)**  
  Randomly masks portions of license plate images while preserving sufficient visual evidence for each character, improving robustness to partial character degradation.

---

## 📊 Results

Single-model exact-match accuracy (%) across three datasets:

| Method | LRLPR-26 | UFPR-SR-Plates | RodoSol-ALPR |
|---|---:|---:|---:|
| OCR-only (GP-LPR) | 62.93 | 33.46 | 31.11 |
| SR/OCR two-stage (MambaIRv2 + GP-LPR)  | 72.07 | 54.56 | 51.11 |
| **TSO-LPR** | **81.57** | **63.02** | **73.43** |



🥇 Our three-model ensemble ranked **1st** in the ICPR 2026 LRLPR competition with an official recognition rate of **82.13%**.

---

## 📂 Repository Structure

```text
TSO-LPR/
├── train_TSO_LPR.py       # Training, fine-tuning, and evaluation
├── utils/
│   └── utils.py           # Data loading, preprocessing, and augmentation
├── accel/                 # Optional fast training (--fast, --cuda_kernels)
├── tests/                 # Checks that the fast paths match the original code
└── model/
    ├── tso_lpr.py         # TSO-LPR framework integrating SR and OCR
    ├── mambairv2.py       # Super-resolution backbone (MambaIRv2)
    └── gp_lpr/
        ├── LPR_model.py   # License plate recognition backbone (GP-LPR)
        ├── Trans_atten.py # Transformer-based attention modules
        └── attention.py   # Deformable attention implementation
```

---

## 🧩 Data Preparation

Download the datasets from their official repositories and organize them as shown below. Set `--data_path` to the corresponding dataset root directory.

All LR and HR images are resized to 16 × 48 and 32 × 96, respectively, during data loading.

<details>
<summary><b>1. LRLPR-26</b></summary>
  
#### ([Official Dataset](https://github.com/raysonlaroca/lrlpr-26-dataset))

```text
LRLPR-26/
├── train/
│   ├── Scenario-A/
│   │   ├── track_00001/
│   │   │   ├── lr-001.png
│   │   │   ├── ... 
│   │   │   ├── lr-005.png
│   │   │   ├── hr-001.png
│   │   │   ├── ...
│   │   │   ├── hr-005.png
│   │   │   └── annotations.json
│   │   └── ...
│   └── Scenario-B/
│       └── ...
└── test/
    ├── track_00001/
    │   ├── lr-001.png
    │   ├── ...
    │   ├── lr-005.png
    │   └── annotations.json
    └── ...
```
</details>

<details>
<summary><b>2. UFPR-SR-Plates</b></summary>
  
#### ([Official Dataset](https://github.com/valfride/UFPR-SR-Plates))

```text
UFPR-SR-Plates/
├── split.txt
├── track_00001/
│   ├── lr-001.png
│   ├── ...
│   ├── lr-005.png
│   ├── hr-001.png
│   ├── ...
│   └── hr-005.png
├── track_00002/
└── ...
```
</details>

<details>
<summary><b>3. RodoSol-ALPR</b></summary>

#### ([Official Dataset](https://github.com/raysonlaroca/rodosol-alpr-dataset))

As described in the paper, the original cropped license plate images are used as HR targets. LR counterparts are generated by progressively adding Gaussian noise until the structural similarity index (SSIM) between the degraded and original images falls below 0.5.

Organize the preprocessed LR–HR pairs as follows:

```text
RodoSol-ALPR/
├── split.txt
├── cars-br/
│   ├── img_000001-LR.jpg
│   ├── img_000001-HR.jpg
│   ├── img_000001.txt
│   └── ...
├── cars-me/
│   └── ...
├── motorcycles-br/
│   └── ...
└── motorcycles-me/
    └── ...
```

- `*-HR.jpg`: Original cropped license plate image.
- `*-LR.jpg`: Synthetically degraded license plate image.
- LR–HR pairs must be prepared before training.

</details>

---

## 🚀 Training

### Training Example
Download compatible MambaIRv2 classical SR Base ×2 pretrained weights from the [upstream releases](https://github.com/csguoh/MambaIR/releases).
```bash
python train_TSO_LPR.py \
    --data LRLPR-26 \
    --data_path /path/to/LRLPR-26 \
    --root_path ./outputs \
    --SR_pretrained_path /path/to/mambairv2_x2.pth \
    --train_mode ALL \
    --num_epochs 16 \
    --num_epochs_rtft 4 \
    --lr 1e-4 \
    --lr_rtft 5e-5 \
    --sr 1 \
    --ocr 25 \
    --fd 0.1 \
    --od 0.1 \
    --cma True
```

<details>
<summary><b>Training Arguments</b></summary>

| Argument | Default | Description |
|---|---|---|
| `--data` | `LRLPR-26` | Dataset: `LRLPR-26`, `UFPR-SR-Plates`, or `RodoSol-ALPR` |
| `--data_path` | `None` | Dataset root directory |
| `--root_path` | `None` | Experiment output directory |
| `--SR_pretrained_path` | `None` | Pretrained MambaIRv2 ×2 checkpoint |
| `--model_path` | `None` | TSO-LPR checkpoint for standalone RT-FT |
| `--train_mode` | `Main_only` | Training mode: `Main_only`, `RT_FT_only`, or `ALL` |
| `--num_epochs` | `16` | Number of main training epochs |
| `--num_epochs_rtft` | `4` | Number of RT-FT epochs |
| `--batch_size` | `8` | Data loader batch size |
| `--lr` | `1e-4` | Main training learning rate |
| `--lr_rtft` | `1e-5` | RT-FT learning rate |
| `--sr` | `1` | SR loss weight |
| `--ocr` | `25` | OCR loss weight |
| `--fd` | `0.1` | Feature-level distillation loss weight |
| `--fd_layer` | `5` | OCR feature extraction layer for distillation |
| `--od` | `0.1` | Output-level distillation loss weight |
| `--kl_T` | `2` | Distillation temperature |
| `--cma` | `True` | Enable character-constrained masking augmentation |
| `--pw` | `0.25` | Width-wise masking ratio |
| `--ph` | `0.25` | Height-wise masking ratio |
| `--K` | `7` | Number of characters per license plate |
| `--alphabet` | `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ` | Character vocabulary |
| `--fast` | off | bf16, `torch.compile`, data on the GPU, and CUDA graphs |
| `--cuda_kernels` | off | With `--fast`: custom CUDA kernels for the SR module |
| `--lr_only` | off | The student only sees LR images, not down-sampled HR ones |

### Training Modes

- `Main_only`: Performs main training using SR, OCR, and distillation losses.
- `RT_FT_only`: Loads a checkpoint specified by `--model_path` and fine-tunes the model using only the OCR loss.
- `ALL`: Performs main training followed by RT-FT using the best main-training checkpoint.
</details>


<details>
<summary><b>Dataset-Specific Hyperparameters</b></summary>


The following settings are used in the paper:

| Hyperparameter | LRLPR-26 | UFPR-SR-Plates | RodoSol-ALPR |
|---|---:|---:|---:|
| Main epochs | 16 | 16 | 80 |
| RT-FT epochs | 4 | 4 | 20 |
| Main learning rate | 1e-4 | 2e-4 | 1e-4 |
| RT-FT learning rate | 5e-5 | 5e-6 | 5e-6 |
| SR loss weight | 1 | 1 | 1 |
| OCR loss weight | 25 | 15 | 25 |
| FD loss weight | 0.1 | 0.1 | 0.1 |
| OD loss weight | 0.1 | 0.1 | 0.1 |

</details>

### Fast Training

`--fast` runs the same training several times faster. Checkpoints are interchangeable with the default mode.

```bash
make -C accel/kernels        # optional, needs nvcc: builds the kernels used by --cuda_kernels
python train_TSO_LPR.py --fast --cuda_kernels ...   # same arguments as above
```

See [accel/README.md](accel/README.md) for what each option does, measured speed, and limitations.

### Training Outputs

Training logs and model checkpoints are automatically saved under `--root_path`:

```text
outputs/
└── exp/
    └── LRLPR-26/
        └── TSO_LPR_sr_1.0_ocr_25.0_fd_0.1_od_0.1_cma_True/
            ├── log.txt
            └── model/
                ├── best_acc_model_Main.pt
                └── best_acc_model_RT_FT.pt
```

| File | Description |
|---|---|
| `log.txt` | Experiment settings, epoch-wise accuracy, training time, and best accuracy |
| `best_acc_model_Main.pt` | Best checkpoint from the main training stage |
| `best_acc_model_RT_FT.pt` | Best checkpoint from the RT-FT stage |

---

## 📚 Citation

```bibtex
TBD
```

---

## Acknowledgments

Our implementation builds upon the following works:

- **[MambaIRv2](https://github.com/csguoh/MambaIR)**:
  MambaIRv2: Attentive State Space Restoration (CVPR 2025),
  used as the super-resolution backbone.

- **[GP-LPR](https://github.com/MMM2024/GP_LPR)**:
  Irregular License Plate Recognition via Global Information
  Integration (MMM 2024), used as the OCR backbone.

We sincerely thank the original authors for making their
implementations publicly available.

Third-party code remains subject to its respective copyright
and licensing terms.
