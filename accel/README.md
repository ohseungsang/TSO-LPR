# Fast training

Three independent, opt-in flags for `train_TSO_LPR.py`. Without them, training runs as before.

| Flag | What it does | Changes the training? |
|---|---|---|
| `--fast` | bf16 autocast, `torch.compile`, fused Adam, images kept on the GPU, whole step replayed as a CUDA graph | Same losses and data. bf16 instead of fp32, and the teacher runs once per image (see below) |
| `--cuda_kernels` | Custom CUDA kernels for the SR module. Needs `--fast` | No |
| `--lr_only` | The student only sees the LR images, not the down-sampled HR ones | **Yes**: half of the images per epoch |

## Speed

Main training stage, in LR/HR pairs per second:

| | RTX 5090 | RTX 2000 Ada Laptop (8 GB) |
|---|--:|--:|
| Default | 21.6 (batch 8) | 3.0 (batch 2) |
| `--fast` | 85 (batch 16) | 8.4 (batch 2) |
| `--fast --cuda_kernels` | 168 (batch 16, 19 GB) | 16.9 (batch 2) |
| `--fast --cuda_kernels --lr_only --fd 0 --od 0` | 350 (batch 16, 10 GB) | 43.1 (batch 8) |

The laptop column was measured with this code and PyTorch 2.14. The RTX 5090 column was measured with PyTorch 2.16 and the
standalone training loop that this code was ported from, which uses the same kernels (they compile to the same PTX).
The first epoch also spends about a minute compiling.

`--lr_only --fd 0 --od 0` is a different recipe, not only a faster one: the student does not see the down-sampled HR
images and there is no teacher. See the pull request for the accuracy we measured before using it.

## What changes with `--fast`

- **Precision.** The networks run in bf16; losses, normalization statistics, and the selective scan stay in fp32.
- **Teacher.** The default loop feeds the teacher `[down_hr, down_hr]`. Both halves are the same images and only differ in
  the random token routing of the SR module. `--fast` runs one half and uses its output for both, which has the same
  expectation and costs half as much.
- **Data.** All the resized images are loaded once and kept on the GPU as uint8: about 14 KB per LR/HR pair, 1.4 GB for
  LRLPR-26. The masking augmentation is drawn on the GPU with the same distribution.
- **torchvision.** The OCR module uses `deform_conv2d`, which some versions of torchvision launch outside of the current
  CUDA stream (0.24.1 does; 0.29.1 and 0.29.2 do not). Inside a CUDA graph it would be left out without any error and the
  network would train on wrong features. `--fast` checks this when it starts and, if needed, prints a warning and trains
  without the graph.
- **Learning rate.** The recorded step keeps the learning rate it was recorded with. The scripts use a constant one per
  stage; a scheduler would need a tensor learning rate.

## Kernels

`accel/kernels` covers the six layers of a `BasicBlock` with one autograd function:

| File | Contents |
|---|---|
| `block.py` | Forward and backward passes of the block, and `install()` |
| `window_attention.cu` | Shifted-window attention with relative position bias |
| `selective_scan.cu` | Mamba selective scan that reads and writes directly in routing order |
| `block.cu` | Norm + residuals, activation + depthwise convolution, token routing |
| `token_matmul.cu` | Products whose summed dimension is small, where cuBLAS is slower |

They need an NVIDIA GPU with bf16 tensor cores (Ampere or newer) and are built for the GPU of the machine that runs
`make`. They are written for the MambaIRv2-Base configuration of TSO-LPR and 16-pixel-high inputs; anything else falls
back to the original code. Double backward is not supported.

## Tests

```bash
python -m pytest tests -q
```

They compare the attention with the previous implementation, every kernel with PyTorch, a whole block (output and all
gradients) with the original code under the same routing noise, and the recorded step with a normal one.
