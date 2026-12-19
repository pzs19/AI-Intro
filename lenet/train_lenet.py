#!/usr/bin/env python3
"""
Train a clean Modern LeNet-5 (ReLU + MaxPool, 32x32 input in [0, 1]) on MNIST,
verify Float16 export accuracy, inspect learned C1 kernels, and export compact
weights + curated real MNIST standard & tricky samples for the single-file web app.
"""
import base64
import json
import os
import struct
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

OUT_DIR = "/home/disk/disk1/panzs/research/edu/lenet_lab"
DATA_DIR = os.path.join(OUT_DIR, "mnist_data")
os.makedirs(DATA_DIR, exist_ok=True)


class ModernLeNet5(nn.Module):
    """Modern instructional LeNet-5: exact 1998 tensor shapes, ReLU + MaxPool."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)   # 32 -> 28
        self.s2 = nn.MaxPool2d(kernel_size=2, stride=2)                 # 28 -> 14
        self.c3 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)  # 14 -> 10
        self.s4 = nn.MaxPool2d(kernel_size=2, stride=2)                 # 10 -> 5
        self.f5 = nn.Linear(16 * 5 * 5, 120)
        self.f6 = nn.Linear(120, 84)
        self.out = nn.Linear(84, 10)

    def forward(self, x):
        x = F.relu(self.c1(x))
        x = self.s2(x)
        x = F.relu(self.c3(x))
        x = self.s4(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.f5(x))
        x = F.relu(self.f6(x))
        x = self.out(x)
        return x


def analyze_c1_kernel(k: np.ndarray) -> str:
    """Heuristically describe a 5x5 C1 kernel in intuitive Chinese."""
    # k shape: (5, 5)
    top = k[:2, :].mean()
    bot = k[3:, :].mean()
    left = k[:, :2].mean()
    right = k[:, 3:].mean()
    center = k[1:4, 1:4].mean()
    border = (k.sum() - k[1:4, 1:4].sum()) / 16.0

    # Diagonal contrasts
    main_diag = np.mean([k[i, i] for i in range(5)] + [k[i, i+1] for i in range(4)] + [k[i+1, i] for i in range(4)])
    anti_diag = np.mean([k[i, 4-i] for i in range(5)] + [k[i, 3-i] for i in range(4)] + [k[i+1, 4-i] for i in range(4)])

    # Gradients (vertical edge = left vs right; horizontal edge = top vs bot)
    gx = right - left
    gy = bot - top
    gd = main_diag - anti_diag
    cs = center - border

    scores = {
        "水平边缘（下亮）": gy if gy > 0 else -1e9,
        "水平边缘（上亮）": -gy if gy < 0 else -1e9,
        "竖直边缘（右亮）": gx if gx > 0 else -1e9,
        "竖直边缘（左亮）": -gx if gx < 0 else -1e9,
        "主对角斜线 (\\)": gd * 1.15 if gd > 0 else -1e9,
        "反对角斜线 (/)": -gd * 1.15 if gd < 0 else -1e9,
        "中心笔画响应": cs * 0.9 if cs > 0 else -1e9,
        "空心/轮廓抑制": -cs * 0.9 if cs < 0 else -1e9,
    }
    best_label = max(scores.items(), key=lambda kv: kv[1])[0]
    return best_label


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ModernLeNet5 on {device}...")

    # Pad 28x28 -> 32x32, slight affine augmentation for natural hand-drawn mouse/touch strokes
    train_tf = transforms.Compose([
        transforms.Pad(2, fill=0),
        transforms.RandomAffine(
            degrees=10,
            translate=(0.08, 0.08),
            scale=(0.90, 1.10),
        ),
        transforms.ToTensor(),  # [0, 1]
    ])
    test_tf = transforms.Compose([
        transforms.Pad(2, fill=0),
        transforms.ToTensor(),  # [0, 1]
    ])

    train_ds = datasets.MNIST(DATA_DIR, train=True, download=True, transform=train_tf)
    test_ds = datasets.MNIST(DATA_DIR, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    # Try up to a few seeds if any C1 channel is dead (very rare with ReLU + AdamW)
    best_model = None
    best_acc = 0.0

    for attempt in range(3):
        torch.manual_seed(SEED + attempt * 7)
        model = ModernLeNet5().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
        epochs = 14
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, epochs + 1):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
            scheduler.step()

            if epoch in (1, 5, 10, epochs):
                model.eval()
                correct = 0
                total = 0
                with torch.no_grad():
                    for x, y in test_loader:
                        x, y = x.to(device), y.to(device)
                        pred = model(x).argmax(dim=1)
                        correct += (pred == y).sum().item()
                        total += y.size(0)
                acc = correct / total
                print(f"[Attempt {attempt+1}] Epoch {epoch:2d}/{epochs} - Test Acc: {acc*100:.2f}%")

        # Check all 6 C1 channels and all 16 C3 channels are alive on test set
        model.eval()
        c1_act = torch.zeros(6, device=device)
        c3_act = torch.zeros(16, device=device)
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                a1 = F.relu(model.c1(x))
                c1_act += a1.mean(dim=(0, 2, 3))
                a3 = F.relu(model.c3(model.s2(a1)))
                c3_act += a3.mean(dim=(0, 2, 3))
        c1_min = c1_act.min().item()
        c3_min = c3_act.min().item()
        print(f"Channel health: min C1 act={c1_min:.4f}, min C3 act={c3_min:.4f}")
        if c1_min > 0.05 and c3_min > 0.02 and acc > best_acc:
            best_acc = acc
            best_model = model
            break

    assert best_model is not None, "Failed to train healthy model"
    model = best_model.cpu().eval()

    # Check Float16 roundtrip accuracy
    model_fp16 = ModernLeNet5()
    sd_fp16 = {}
    for k, v in model.state_dict().items():
        sd_fp16[k] = v.to(torch.float16).to(torch.float32)
    model_fp16.load_state_dict(sd_fp16)
    model_fp16.eval()

    correct_fp16 = 0
    total = 0
    all_probs = []
    all_labels = []
    all_imgs = []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model_fp16(x)
            probs = F.softmax(logits, dim=1)
            pred = probs.argmax(dim=1)
            correct_fp16 += (pred == y).sum().item()
            total += y.size(0)
            all_probs.append(probs.numpy())
            all_labels.append(y.numpy())
            all_imgs.append(x.squeeze(1).numpy())

    fp16_acc = correct_fp16 / total
    print(f"Float16 roundtrip Test Acc: {fp16_acc*100:.2f}% (Float32 was {best_acc*100:.2f}%)")

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_imgs = np.concatenate(all_imgs, axis=0)

    # Save PyTorch checkpoint
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "lenet5_modern.pt"))

    # Inspect C1 kernels
    c1_w = model_fp16.c1.weight.detach().numpy()[:, 0, :, :]  # (6, 5, 5)
    c1_labels = []
    print("\nLearned C1 5x5 kernels:")
    for i in range(6):
        lbl = analyze_c1_kernel(c1_w[i])
        c1_labels.append(lbl)
        print(f"  C1-{i}: {lbl} | min={c1_w[i].min():.2f}, max={c1_w[i].max():.2f}")

    # Pack all weights into one little-endian float16 binary blob + manifest
    layer_order = [
        ("c1.weight", model.c1.weight),
        ("c1.bias", model.c1.bias),
        ("c3.weight", model.c3.weight),
        ("c3.bias", model.c3.bias),
        ("f5.weight", model.f5.weight),
        ("f5.bias", model.f5.bias),
        ("f6.weight", model.f6.weight),
        ("f6.bias", model.f6.bias),
        ("out.weight", model.out.weight),
        ("out.bias", model.out.bias),
    ]
    manifest = {}
    chunks = []
    offset = 0
    total_params = 0
    for name, tensor in layer_order:
        arr = tensor.detach().cpu().numpy().astype("<f2")  # little-endian IEEE 754 float16
        shape = list(arr.shape)
        count = int(arr.size)
        manifest[name] = {"offset": offset, "count": count, "shape": shape}
        chunks.append(arr.tobytes())
        offset += count
        total_params += count

    raw_bytes = b"".join(chunks)
    weights_b64 = base64.b64encode(raw_bytes).decode("ascii")
    print(f"\nTotal params: {total_params}, raw fp16 bytes: {len(raw_bytes):,}, base64 chars: {len(weights_b64):,}")

    # Select 10 clean canonical digits (0-9) from real MNIST test set
    canonical_samples = []
    for digit in range(10):
        idxs = np.where(all_labels == digit)[0]
        # Pick high confidence (>0.998) with nicely balanced ink density (not too thin/thick)
        best_idx = None
        best_score = -1e9
        for idx in idxs:
            p = all_probs[idx, digit]
            if p < 0.995:
                continue
            ink = all_imgs[idx].mean()
            # Ideal ink density around 0.09 - 0.14
            score = p - 3.0 * abs(ink - 0.115)
            if score > best_score:
                best_score = score
                best_idx = idx
        img_u8 = np.clip(np.round(all_imgs[best_idx] * 255), 0, 255).astype(np.uint8)
        canonical_samples.append({
            "id": f"std_{digit}",
            "label": str(digit),
            "trueDigit": int(digit),
            "title": f"标准手写 {digit}",
            "note": f"MNIST 测试集真实样本 #{int(best_idx)}",
            "data": base64.b64encode(img_u8.tobytes()).decode("ascii"),
        })

    # Select 4 pedagogically interesting "tricky" real MNIST test digits
    tricky_specs = [
        ("tricky_4_9", 4, 9, "像 9 的 4", "上部开口较窄的 4，观察 F6/输出层在 4 和 9 之间的拉锯"),
        ("tricky_7_2", 7, 2, "带钩的 7", "笔画偏斜或带横折的 7，观察 7 与 2/1 的特征竞争"),
        ("tricky_8_3", 8, 3, "未封口的 8", "左侧笔画较浅的 8，看看模型为何在 8 和 3/5 间犹豫"),
        ("tricky_5_3", 5, 3, "圆润的 5", "转角偏圆的 5，对比上半部笔画如何影响分类决策"),
    ]
    tricky_samples = []
    for sid, true_d, rival_d, title, note in tricky_specs:
        idxs = np.where(all_labels == true_d)[0]
        # Find an example where true_d and rival_d BOTH have meaningful probability (interesting competition!)
        best_idx = None
        best_score = -1e9
        for idx in idxs:
            p_true = float(all_probs[idx, true_d])
            p_rival = float(all_probs[idx, rival_d])
            # Prefer borderline cases where both are > 0.15 and sum > 0.75
            if p_true > 0.12 and p_rival > 0.12:
                score = min(p_true, p_rival) + 0.5 * (p_true + p_rival)
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx is None:
            # Fallback: max rival prob among true_d
            best_idx = int(idxs[np.argmax(all_probs[idxs, rival_d])])
        img_u8 = np.clip(np.round(all_imgs[best_idx] * 255), 0, 255).astype(np.uint8)
        pred_d = int(np.argmax(all_probs[best_idx]))
        p_t = float(all_probs[best_idx, true_d])
        p_r = float(all_probs[best_idx, rival_d])
        print(f"Tricky {sid}: idx={best_idx}, true={true_d}, pred={pred_d}, P({true_d})={p_t:.2f}, P({rival_d})={p_r:.2f}")
        tricky_samples.append({
            "id": sid,
            "label": title,
            "trueDigit": int(true_d),
            "title": title,
            "note": f"{note}（真值 {true_d}，MNIST #{int(best_idx)}）",
            "data": base64.b64encode(img_u8.tobytes()).decode("ascii"),
        })

    export_obj = {
        "meta": {
            "name": "Modern LeNet-5 (ReLU + MaxPool)",
            "dataset": "MNIST (32x32 padded, [0,1])",
            "testAccuracy": round(fp16_acc * 100, 2),
            "totalParams": total_params,
            "c1Labels": c1_labels,
        },
        "manifest": manifest,
        "weightsFp16B64": weights_b64,
        "canonicalSamples": canonical_samples,
        "trickySamples": tricky_samples,
    }

    out_json = os.path.join(OUT_DIR, "lenet_weights_and_samples.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(export_obj, f, ensure_ascii=False)
    print(f"Exported model & samples to {out_json} ({os.path.getsize(out_json):,} bytes)")


if __name__ == "__main__":
    train()
