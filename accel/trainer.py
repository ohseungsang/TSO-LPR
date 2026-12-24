# SPDX-License-Identifier: Apache-2.0
"""Fast version of the two training loops (--fast). Same losses, same data and same augmentation as Train_Epoch and
RT_FT_Epoch in train_TSO_LPR.py; what changes is how the step is executed:

- the resized images are kept in GPU memory as uint8, and the masking augmentation runs on the GPU;
- bf16 autocast, torch.compile and fused Adam;
- the teacher sees each image once instead of twice (see _teacher);
- after a few steps, the whole step is recorded as a CUDA graph and replayed, so the CPU no longer launches ~14,000
  kernels per step.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import deform_conv2d
from tqdm import tqdm

WARMUP_STEPS = 10  # steps before recording: compilation and the state of Adam have to be ready


def autocast(args):
    # Without the weight cache: cached casts would not survive between replays of the graph
    return torch.autocast("cuda", torch.bfloat16, enabled=args.fast, cache_enabled=False)


def can_record():
    """Whether deform_conv2d, used by the OCR module, works inside a CUDA graph. Some versions of torchvision (0.24.1, for
    example) launch it outside of the current stream: it is left out of the graph without any error, and the replayed
    step silently trains on wrong features. 0.29.1 and 0.29.2 are fine."""
    x = torch.arange(16.0, device="cuda").view(1, 1, 4, 4)
    offset = torch.zeros(1, 18, 4, 4, device="cuda")
    weight = torch.ones(1, 1, 3, 3, device="cuda", requires_grad=True)

    def run():
        y = deform_conv2d(x, offset, weight, padding=1)
        return torch.cat([y.detach().flatten(), torch.autograd.grad(y.sum(), weight)[0].flatten()])

    result, graph = run(), torch.cuda.CUDAGraph()
    expected = result.clone()
    with torch.cuda.graph(graph):
        result.copy_(run())
    result.zero_()
    graph.replay()
    torch.cuda.synchronize()
    return torch.allclose(result, expected)


def prepare(model, args):
    """Compiles the hot modules in place, which leaves the names in the state_dict untouched."""
    torch.cuda.set_device(args.device)
    torch.set_float32_matmul_precision("high")
    if args.cuda_kernels:
        import model.mambairv2 as mambairv2
        from accel.kernels import install
        install(mambairv2)
    for name, module in model.named_modules():
        if type(module).__name__ == "AttentiveLayer" or name == "OCR_module":
            module.compile()
    return model


class GPUData:
    """All the training images, already resized, as uint8 tensors on the GPU (about 14 KB per LR/HR pair)."""

    def __init__(self, dataset, args):
        cma, dataset.cma = dataset.cma, "False"  # clean images: the masks are drawn at every step
        loader = DataLoader(dataset, batch_size=256, num_workers=args.num_workers)
        parts = [[], [], [], []]
        for lr, _, down_hr, hr, label in tqdm(loader, desc="Loading the training set"):
            for part, x in zip(parts, (lr, down_hr, hr)):
                part.append((x * 255).round().to(torch.uint8))  # exact: the dataset divides uint8 values by 255
            parts[3].append(label)
        dataset.cma = cma
        self.lr, self.down_hr, self.hr, self.label = (torch.cat(p).to(args.device) for p in parts)

    def __len__(self):
        return len(self.label)

    @classmethod
    def of(cls, dataset, args):
        """Loads the dataset only once, even if several training stages use it."""
        if not hasattr(dataset, "gpu_data"):
            dataset.gpu_data = cls(dataset, args)
        return dataset.gpu_data


def mask(x, args):
    """Character-Constrained Masking Augmentation: a horizontal band and some columns between 8 and 39, in black."""
    n, _, h, w = x.shape
    band, columns = int(16 * args.ph), int(32 * args.pw)
    rows = torch.arange(h, device=x.device)[None]
    top = torch.randint(0, h - band + 1, (n, 1), device=x.device)
    horizontal = (rows >= top) & (rows < top + band)
    vertical = torch.zeros(n, w, dtype=torch.bool, device=x.device)
    vertical.scatter_(1, torch.randint(8, 40, (n, columns), device=x.device), True)
    return x.masked_fill(horizontal[:, None, :, None] | vertical[:, None, None, :], 0.0)


class FastTrainer:
    """Runs epochs of the main stage, or of RT-FT if teacher is None."""

    def __init__(self, student, teacher, train_loader, optimizer, args):
        self.student, self.teacher, self.optimizer, self.args = student, teacher, optimizer, args
        self.data = GPUData.of(train_loader.dataset, args)
        self.student_params = list(student.parameters())
        self.teacher_params = list(teacher.parameters()) if teacher is not None else None
        # The graph keeps the addresses of these tensors: they are always updated in place
        self.index = torch.zeros(args.batch_size, dtype=torch.long, device=args.device)
        self.correct = torch.zeros((), device=args.device)
        self.loss_sum = torch.zeros((), device=args.device)
        self.graph, self.steps = None, 0
        self.record = can_record()
        if not self.record:
            print("Warning: this version of torchvision cannot be used inside CUDA graphs, so the step will not be recorded. "
                  "Training is correct but slower; upgrade torchvision to avoid it.")

    def _views(self, a, b):
        return a if self.args.lr_only else torch.cat([a, b], dim=0)

    def _teacher(self, down_hr):
        """EMA update and teacher outputs. Train_Epoch feeds [down_hr, down_hr], which only differ in the random routing
        of the SR module. Here both halves share a single pass: same expectation, half of the work."""
        torch._foreach_lerp_(self.teacher_params, self.student_params, 1.0 - 0.99)
        with autocast(self.args):
            _, logits, feature = self.teacher(down_hr)
        return self._views(logits, logits).float(), self._views(feature, feature).float()

    def _step(self):
        args, data, index = self.args, self.data, self.index
        image = lambda x: x[index].float() / 255
        lr, down_hr = image(data.lr), image(data.down_hr)
        label = self._views(data.label[index], data.label[index])

        if args.cma != "False":
            chosen = torch.rand(len(index), 1, 1, 1, device=lr.device) < 0.7
            augment = lambda x: torch.where(chosen, mask(x, args), x)
        else:
            augment = lambda x: x
        inputs = augment(lr) if args.lr_only else torch.cat([augment(lr), augment(down_hr)], dim=0)

        with autocast(args):
            sr_img, preds, feature = self.student(inputs)
        preds = preds.float()

        loss = args.ocr * F.cross_entropy(preds.transpose(1, 2), label) * args.K
        if self.teacher is not None:
            hr = image(data.hr)
            loss = loss + args.sr * F.l1_loss(sr_img.float(), self._views(hr, hr))
            if args.fd != 0 or args.od != 0:
                with torch.no_grad():
                    hr_logits, hr_feature = self._teacher(down_hr)
                if args.fd != 0:
                    loss = loss + args.fd * F.mse_loss(feature.float(), hr_feature)
                if args.od != 0:
                    log_s = F.log_softmax(preds / args.kl_T, dim=2)
                    p_t = F.softmax(hr_logits / args.kl_T, dim=2)
                    kl = F.kl_div(log_s, p_t, reduction="none").sum(dim=2).mean() * args.kl_T ** 2
                    loss = loss + args.od * kl

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.correct.add_((preds.argmax(dim=2) == label).all(dim=1).sum())
        self.loss_sum.add_(loss.detach())

    def _record(self):
        """Recording does not execute anything: the step takes place when the graph is replayed."""
        torch.cuda.synchronize()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()

    def run_epoch(self):
        batch, steps = self.args.batch_size, len(self.data) // self.args.batch_size
        order = torch.randperm(len(self.data), device=self.args.device)
        self.correct.zero_()
        self.loss_sum.zero_()
        self.student.train()
        if self.teacher is not None:
            self.teacher.eval()
        for i in tqdm(range(steps), desc="Train"):
            self.index.copy_(order[i * batch:(i + 1) * batch])
            if self.record and self.graph is None and self.steps == WARMUP_STEPS:
                self._record()
            if self.graph is None:
                self._step()
            else:
                self.graph.replay()
            self.steps += 1
        if not torch.isfinite(self.loss_sum):
            raise FloatingPointError("The training loss is not finite")
        views = 1 if self.args.lr_only else 2
        return (self.correct / (steps * batch * views)).item()

    def close(self):
        """Frees the graph and its memory, so that another stage can start."""
        torch.cuda.synchronize()
        self.graph = None
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
