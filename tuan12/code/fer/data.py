"""Doc dataset FER2013 (dang thu muc train/ test/ moi lop 1 folder) vao bo nho.

Toan bo anh 48x48 (~35k anh, ~80MB) duoc nap 1 lan vao tensor uint8, sau do dua
len GPU. Khong dung DataLoader => train rat nhanh va khong loi multiprocessing
tren Windows/Jupyter.
"""
import os
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def _read_split(split_dir, classes=None):
    if classes is None:
        classes = sorted(d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d)))
    xs, ys = [], []
    for ci, cname in enumerate(classes):
        cdir = os.path.join(split_dir, cname)
        for fn in sorted(os.listdir(cdir)):
            if not fn.lower().endswith(IMG_EXT):
                continue
            img = Image.open(os.path.join(cdir, fn)).convert("L")
            if img.size != (48, 48):
                img = img.resize((48, 48))
            xs.append(np.asarray(img, dtype=np.uint8))
            ys.append(ci)
    return np.stack(xs), np.array(ys, dtype=np.int64), classes


class FERData:
    """Chua train / val / test (tensor uint8, shape N x 1 x 48 x 48)."""

    def __init__(self, x_train, y_train, x_val, y_val, x_test, y_test, classes):
        t = lambda a: torch.from_numpy(a).unsqueeze(1)  # N,1,48,48 uint8
        self.x_train, self.x_val, self.x_test = t(x_train), t(x_val), t(x_test)
        self.y_train, self.y_val, self.y_test = (torch.from_numpy(y_train),
                                                  torch.from_numpy(y_val),
                                                  torch.from_numpy(y_test))
        self.classes = list(classes)
        f = self.x_train.float() / 255.0
        self.mean, self.std = float(f.mean()), float(f.std())

    def to(self, device):
        for k in ["x_train", "y_train", "x_val", "y_val", "x_test", "y_test"]:
            setattr(self, k, getattr(self, k).to(device))
        return self

    def class_counts(self):
        out = {}
        for name, y in [("train", self.y_train), ("val", self.y_val), ("test", self.y_test)]:
            c = torch.bincount(y.cpu(), minlength=len(self.classes)).tolist()
            out[name] = dict(zip(self.classes, c))
        return out

    def __repr__(self):
        return (f"FERData(train={len(self.y_train)}, val={len(self.y_val)}, "
                f"test={len(self.y_test)}, classes={self.classes})")


def load_fer2013(data_dir, val_ratio=0.1, seed=42, use_cache=True):
    """data_dir co 2 thu muc con: train/ va test/ (moi lop 1 thu muc con).

    - test/  -> tap TEST (chi dung de bao cao ket qua cuoi).
    - train/ -> tach ngau nhien (stratified) val_ratio lam tap VALIDATION de
      chon model / early stopping, phan con lai la TRAIN.
    """
    train_dir, test_dir = os.path.join(data_dir, "train"), os.path.join(data_dir, "test")
    for d in (train_dir, test_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Khong thay thu muc: {d}\n"
                                    f"Kiem tra lai DATA_DIR (phai chua 2 thu muc train va test).")
    cache = os.path.join("cache", "fer2013_cache.npz")
    if use_cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if str(z["data_dir"]) == os.path.abspath(data_dir):
            x_tr, y_tr, x_te, y_te, classes = z["x_tr"], z["y_tr"], z["x_te"], z["y_te"], list(z["classes"])
            print("[data] Nap tu cache:", cache)
        else:
            x_tr = None
    else:
        x_tr = None
    if x_tr is None:
        print("[data] Dang doc anh tu thu muc (lan dau, mat khoang 1 phut)...")
        x_tr, y_tr, classes = _read_split(train_dir)
        x_te, y_te, _ = _read_split(test_dir, classes)
        if use_cache:
            os.makedirs("cache", exist_ok=True)
            np.savez_compressed(cache, x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te,
                                classes=np.array(classes), data_dir=os.path.abspath(data_dir))
    idx_tr, idx_va = train_test_split(np.arange(len(y_tr)), test_size=val_ratio,
                                      stratify=y_tr, random_state=seed)
    data = FERData(x_tr[idx_tr], y_tr[idx_tr], x_tr[idx_va], y_tr[idx_va], x_te, y_te, classes)
    print("[data]", data)
    return data
