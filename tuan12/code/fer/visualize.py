"""Ve bieu do: phan bo lop, mau anh, loss/acc, confusion matrix, du doan dung/sai,
va TRUC QUAN HOA FILTER CONVOLUTION CUOI CUNG (yeu cau cua de bai)."""
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch


def _finish(fig, path, show):
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ------------------------------------------------------------------ DATA
def plot_class_distribution(data, path=None, show=True):
    counts = data.class_counts()
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, split in zip(axs, ["train", "val", "test"]):
        c = counts[split]
        ax.bar(list(c.keys()), list(c.values()), color="#4c72b0")
        ax.set_title(f"{split} ({sum(c.values())} anh)")
        ax.tick_params(axis="x", rotation=45)
        for i, v in enumerate(c.values()):
            ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    _finish(fig, path, show)


def show_samples(data, n_per_class=8, split="train", path=None, show=True, seed=0):
    x, y = getattr(data, f"x_{split}").cpu(), getattr(data, f"y_{split}").cpu()
    rng = np.random.RandomState(seed)
    C = len(data.classes)
    fig, axs = plt.subplots(C, n_per_class, figsize=(n_per_class * 1.3, C * 1.4))
    for c in range(C):
        idx = np.where(y.numpy() == c)[0]
        pick = rng.choice(idx, n_per_class, replace=False)
        for j, k in enumerate(pick):
            axs[c, j].imshow(x[k, 0], cmap="gray"); axs[c, j].axis("off")
        axs[c, 0].set_title(data.classes[c], fontsize=9, loc="left")
    _finish(fig, path, show)


def show_augmentation(data, cfg, idx=0, n=8, path=None, show=True):
    from .augment import augment_batch
    x = data.x_train[idx:idx + 1].float().cpu() / 255.0
    xs = augment_batch(x.repeat(n, 1, 1, 1), cfg["rotation"], cfg["shift"], cfg["zoom"], cfg["flip"])
    fig, axs = plt.subplots(1, n + 1, figsize=((n + 1) * 1.4, 1.8))
    axs[0].imshow(x[0, 0], cmap="gray", vmin=0, vmax=1); axs[0].set_title("goc")
    for i in range(n):
        axs[i + 1].imshow(xs[i, 0], cmap="gray", vmin=0, vmax=1); axs[i + 1].set_title(f"aug {i+1}")
    for a in axs:
        a.axis("off")
    _finish(fig, path, show)


# ------------------------------------------------------------------ KET QUA
def plot_history(hist, path=None, title="", show=True):
    hist = pd.DataFrame(hist)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(hist["epoch"], hist["acc"], label="train"); axs[0].plot(hist["epoch"], hist["val_acc"], label="val")
    axs[0].set(title=f"Accuracy {title}", xlabel="epoch", ylabel="accuracy"); axs[0].legend(); axs[0].grid(alpha=.3)
    axs[1].plot(hist["epoch"], hist["loss"], label="train"); axs[1].plot(hist["epoch"], hist["val_loss"], label="val")
    axs[1].set(title=f"Loss {title}", xlabel="epoch", ylabel="loss"); axs[1].legend(); axs[1].grid(alpha=.3)
    _finish(fig, path, show)


def plot_confusion(cm, classes, path=None, title="Confusion matrix (%)", show=True):
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i, j in itertools.product(range(len(classes)), repeat=2):
        ax.text(j, i, f"{cmn[i, j]:.0f}%", ha="center", va="center",
                color="white" if cmn[i, j] > 50 else "black", fontsize=10)
    ax.set(title=title, xlabel="Predicted", ylabel="True")
    fig.colorbar(im, fraction=0.046)
    _finish(fig, path, show)


def show_predictions(model, data, kind="wrong", n=32, cols=8, path=None, show=True, seed=0):
    """Hien thi anh test du doan sai (kind='wrong') hoac dung (kind='right').
    Tieu de: du doan (that)."""
    from .train import evaluate, DEFAULT_CFG
    device = next(model.parameters()).device
    data.to(device)
    _, _, preds = evaluate(model, data.x_test, data.y_test, data, DEFAULT_CFG)
    y = data.y_test.cpu().numpy()
    mask = (preds != y) if kind == "wrong" else (preds == y)
    idx = np.where(mask)[0]
    idx = np.random.RandomState(seed).choice(idx, min(n, len(idx)), replace=False)
    rows = int(np.ceil(len(idx) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.8))
    axs = np.atleast_2d(axs)
    for a in axs.ravel():
        a.axis("off")
    for a, k in zip(axs.ravel(), idx):
        a.imshow(data.x_test[k, 0].cpu(), cmap="gray")
        a.set_title(f"{data.classes[preds[k]]}\n({data.classes[y[k]]})", fontsize=8,
                    color="red" if kind == "wrong" else "green")
    fig.suptitle(f"{'Du doan SAI' if kind=='wrong' else 'Du doan DUNG'}: du doan (nhan that)")
    _finish(fig, path, show)


def compare_experiments(log_file="experiments_log.csv", path=None, show=True):
    df = pd.read_csv(log_file).sort_values("name")
    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.7), 4.5))
    x = np.arange(len(df)); w = 0.4
    ax.bar(x - w / 2, df["best_val_acc"] * 100, w, label="val acc")
    ax.bar(x + w / 2, df["test_acc"] * 100, w, label="test acc")
    ax.set_xticks(x); ax.set_xticklabels(df["name"], rotation=60, ha="right")
    ax.set_ylabel("accuracy (%)"); ax.set_ylim(max(0, df["test_acc"].min() * 100 - 10), 75)
    ax.axhline(69, color="red", ls="--", lw=1, label="Best the gioi public (69%)")
    ax.legend(); ax.grid(axis="y", alpha=.3); ax.set_title("So sanh cac thi nghiem")
    _finish(fig, path, show)
    return df


# ------------------------------------------------------------------ FILTER (conv cuoi)
def visualize_filter_weights(model, which=-1, max_filters=64, path=None, show=True):
    """Ve TRONG SO cua cac filter 3x3 cua lop conv (which=-1: lop conv cuoi, 0: lop dau).
    Lop co nhieu kenh vao -> lay TRUNG BINH theo kenh vao de ra anh 3x3.
    Chon cac filter co chuan L2 lon nhat."""
    w = model.conv_layer(which).weight.detach().cpu()        # O, I, 3, 3
    O, I = w.shape[:2]
    norms = w.flatten(1).norm(dim=1)
    order = norms.argsort(descending=True)[:max_filters]
    cols = 8; rows = int(np.ceil(len(order) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.3))
    for a in np.atleast_2d(axs).ravel():
        a.axis("off")
    for a, o in zip(np.atleast_2d(axs).ravel(), order):
        f = w[o].mean(0).numpy()
        m = np.abs(f).max() + 1e-8
        a.imshow(f, cmap="seismic", vmin=-m, vmax=m); a.set_title(f"#{int(o)}", fontsize=7)
    name = "cuoi" if which == -1 else "dau" if which == 0 else str(which)
    fig.suptitle(f"Filter lop conv {name}: {max_filters if O>=max_filters else O}/{O} filter (TB theo {I} kenh vao)")
    _finish(fig, path, show)


def visualize_feature_maps(model, data, idx=0, split="test", max_maps=32, path=None, show=True):
    """Feature map cua lop conv cuoi voi 1 anh: cho thay filter 'nhin' vao dau tren mat."""
    device = next(model.parameters()).device
    model.eval()
    idx = idx % len(getattr(data, f"y_{split}"))
    x = getattr(data, f"x_{split}")[idx:idx + 1].float().to(device) / 255.0
    with torch.no_grad():
        fm = model.last_feature_maps((x - data.mean) / data.std)[0].cpu()
        pred = model(((x - data.mean) / data.std)).argmax(1).item()
    n = min(max_maps, fm.size(0))
    order = fm.flatten(1).std(1).argsort(descending=True)[:n]       # map "noi bat" nhat
    cols = 8; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows + 1, cols, figsize=(cols * 1.3, (rows + 1) * 1.4))
    for a in axs.ravel():
        a.axis("off")
    axs[0, 0].imshow(x[0, 0].cpu(), cmap="gray")
    true = getattr(data, f"y_{split}")[idx].item()
    axs[0, 1].text(0, 0.5, f"that: {data.classes[true]}\ndu doan: {data.classes[pred]}", fontsize=9, va="center")
    for a, o in zip(axs[1:].ravel(), order):
        a.imshow(fm[o], cmap="viridis"); a.set_title(f"#{int(o)}", fontsize=7)
    fig.suptitle(f"Feature map cua lop conv cuoi ({fm.size(1)}x{fm.size(2)}), {n}/{fm.size(0)} kenh noi bat nhat")
    _finish(fig, path, show)


def visualize_filters_activation_max(model, data, n_filters=16, steps=200, lr=0.1,
                                     path=None, show=True, seed=0):
    """Gradient ascent tren anh dau vao de tim 'mau' ma tung filter conv cuoi phan ung manh nhat."""
    device = next(model.parameters()).device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    C = model.conv_layer(-1).out_channels
    ids = torch.from_numpy(np.linspace(0, C - 1, n_filters).astype(int)).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(n_filters, 1, 48, 48, generator=g) * 0.1).to(device).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            fm = model.last_feature_maps(x)
            act = fm[torch.arange(n_filters, device=device), ids].mean(dim=(1, 2)).sum()
            (-act + 1e-3 * (x ** 2).sum() / n_filters).backward()
            opt.step()
    for p in model.parameters():
        p.requires_grad_(True)
    imgs = x.detach().cpu()[:, 0]
    cols = 8; rows = int(np.ceil(n_filters / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.7))
    for a in np.atleast_2d(axs).ravel():
        a.axis("off")
    for a, im, o in zip(np.atleast_2d(axs).ravel(), imgs, ids.cpu()):
        im = (im - im.min()) / (im.max() - im.min() + 1e-8)
        a.imshow(im, cmap="gray"); a.set_title(f"filter #{int(o)}", fontsize=8)
    fig.suptitle("Mau kich hoat toi da cua cac filter conv cuoi (gradient ascent)")
    _finish(fig, path, show)
