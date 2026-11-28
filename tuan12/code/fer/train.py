"""Huan luyen + danh gia 1 thi nghiem; tu dong ghi nhat ky vao experiments_log.csv."""
import os, time, json, random, copy, datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report

from .models import FERNet, count_params
from .augment import augment_batch
from . import visualize

DEFAULT_CFG = dict(
    name="exp",
    # --- mo hinh ---
    arch="medium",          # small | medium | large
    activation="relu",      # relu | leaky_relu | elu | tanh | sigmoid
    use_bn=True,            # BatchNorm sau moi conv
    dropout_conv=0.2,
    dropout_fc=0.5,
    hidden=1024,
    # --- toi uu ---
    optimizer="adam",       # adam | adamw | sgd
    lr=1e-3,
    weight_decay=1e-4,
    momentum=0.9,           # chi cho sgd
    scheduler="plateau",    # none | plateau | cosine
    label_smoothing=0.0,
    class_weight=False,     # tang trong so cho lop it mau (vd: Disgust)
    # --- huan luyen ---
    batch_size=128,
    epochs=60,
    patience=10,            # early stopping theo val_acc
    seed=42,
    # --- data augmentation ---
    augment=True,
    rotation=10.0,
    shift=0.1,
    zoom=0.1,
    flip=True,
)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _prep(xb, data, cfg, train):
    x = xb.float() / 255.0
    if train and cfg["augment"]:
        x = augment_batch(x, cfg["rotation"], cfg["shift"], cfg["zoom"], cfg["flip"])
    return (x - data.mean) / data.std


@torch.no_grad()
def evaluate(model, x, y, data, cfg, bs=512):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    loss, preds = 0.0, []
    for i in range(0, len(x), bs):
        out = model(_prep(x[i:i + bs], data, cfg, False)).float()
        loss += ce(out, y[i:i + bs]).item()
        preds.append(out.argmax(1))
    preds = torch.cat(preds)
    return loss / len(x), (preds == y).float().mean().item(), preds.cpu().numpy()


def _make_optimizer(cfg, params):
    o = cfg["optimizer"]
    if o == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if o == "adamw":
        return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if o == "sgd":
        return torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg["momentum"],
                               weight_decay=cfg["weight_decay"], nesterov=True)
    raise ValueError(o)


def _make_model(cfg, n_classes):
    return FERNet(cfg["arch"], cfg["activation"], cfg["use_bn"], cfg["dropout_conv"],
                  cfg["dropout_fc"], cfg["hidden"], n_classes)


def load_trained_model(run_dir, device=None):
    """Nap lai model da train tu runs/<ten_thi_nghiem>/."""
    device = device or get_device()
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    n_classes = json.load(open(os.path.join(run_dir, "result.json")))["n_classes"]
    model = _make_model(cfg, n_classes)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu"))
    return model.to(device).eval(), cfg


def run_experiment(cfg, data, out_root="runs", log_file="experiments_log.csv",
                   device=None, verbose=True, skip_if_done=False):
    cfg = {**DEFAULT_CFG, **cfg}
    run_dir = os.path.join(out_root, cfg["name"])
    result_path = os.path.join(run_dir, "result.json")
    if skip_if_done and os.path.exists(result_path):
        print(f"[skip] {cfg['name']} da chay xong -> bo qua (dat skip_if_done=False de chay lai)")
        return json.load(open(result_path))
    os.makedirs(run_dir, exist_ok=True)

    device = device or get_device()
    set_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    data.to(device)
    C = len(data.classes)
    model = _make_model(cfg, C).to(device)
    n_params = count_params(model)

    weight = None
    if cfg["class_weight"]:
        cnt = torch.bincount(data.y_train, minlength=C).float()
        weight = (cnt.sum() / (C * cnt)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg["label_smoothing"])
    opt = _make_optimizer(cfg, model.parameters())
    sched = None
    if cfg["scheduler"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    elif cfg["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"\n===== {cfg['name']} | {cfg['arch']} | act={cfg['activation']} | opt={cfg['optimizer']} "
          f"lr={cfg['lr']} | params={n_params/1e6:.2f}M | device={device} =====")
    N, bs = len(data.y_train), cfg["batch_size"]
    hist = []
    best_acc, best_epoch, best_state, bad = -1.0, 0, None, 0
    t0 = time.time()
    try:
        for ep in range(1, cfg["epochs"] + 1):
            te = time.time()
            model.train()
            perm = torch.randperm(N, device=device)
            tl, tc, seen = 0.0, 0, 0
            for i in range(0, N, bs):
                idx = perm[i:i + bs]
                if len(idx) < 2:
                    continue
                xb, yb = _prep(data.x_train[idx], data, cfg, True), data.y_train[idx]
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    out = model(xb)
                    loss = criterion(out.float(), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item(); seen += len(idx)
            vl, va, _ = evaluate(model, data.x_val, data.y_val, data, cfg)
            lr_now = opt.param_groups[0]["lr"]
            if sched is not None:
                sched.step(va) if cfg["scheduler"] == "plateau" else sched.step()
            hist.append(dict(epoch=ep, loss=tl / seen, acc=tc / seen, val_loss=vl, val_acc=va, lr=lr_now))
            improved = va > best_acc + 1e-4
            if improved:
                best_acc, best_epoch, bad = va, ep, 0
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            else:
                bad += 1
            if verbose:
                print(f"Epoch {ep:3d}/{cfg['epochs']} | loss {tl/seen:.4f} acc {tc/seen:.4f} | "
                      f"val_loss {vl:.4f} val_acc {va:.4f} | lr {lr_now:.1e} | {time.time()-te:.1f}s"
                      f"{'  *best*' if improved else ''}")
            if bad >= cfg["patience"]:
                print(f"Early stopping: {cfg['patience']} epoch khong cai thien val_acc.")
                break
    except KeyboardInterrupt:
        print("Da dung thu cong -> danh gia model tot nhat hien co.")
    train_time = time.time() - t0

    # ---- danh gia tren TEST bang model tot nhat (chi dung test 1 lan o day) ----
    model.load_state_dict(best_state)
    model.to(device)
    test_loss, test_acc, preds = evaluate(model, data.x_test, data.y_test, data, cfg)
    y_true = data.y_test.cpu().numpy()
    cm = confusion_matrix(y_true, preds, labels=range(C))
    report = classification_report(y_true, preds, target_names=data.classes, digits=3, zero_division=0)
    hist_df = pd.DataFrame(hist)

    torch.save(best_state, os.path.join(run_dir, "best.pt"))
    hist_df.to_csv(os.path.join(run_dir, "history.csv"), index=False)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    np.save(os.path.join(run_dir, "confusion_matrix.npy"), cm)
    open(os.path.join(run_dir, "classification_report.txt"), "w").write(report)
    visualize.plot_history(hist_df, os.path.join(run_dir, "curves.png"), title=cfg["name"], show=False)
    visualize.plot_confusion(cm, data.classes, os.path.join(run_dir, "confusion_matrix.png"),
                             title=f"{cfg['name']} - Test acc {test_acc*100:.2f}%", show=False)

    result = dict(name=cfg["name"], n_classes=C, params_M=round(n_params / 1e6, 3),
                  best_epoch=best_epoch, epochs_run=len(hist), best_val_acc=round(best_acc, 4),
                  test_acc=round(test_acc, 4), test_loss=round(test_loss, 4),
                  final_train_acc=round(hist[-1]["acc"], 4) if hist else None,
                  train_time_s=round(train_time, 1), device=str(device))
    json.dump(result, open(result_path, "w"), indent=2)

    # ---- nhat ky thuc nghiem (1 dong / lan chay) ----
    row = {"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **cfg, **result}
    row.pop("n_classes", None)
    if os.path.exists(log_file):
        df = pd.concat([pd.read_csv(log_file), pd.DataFrame([row])], ignore_index=True)
        df = df.drop_duplicates(subset="name", keep="last")
    else:
        df = pd.DataFrame([row])
    df.to_csv(log_file, index=False)

    print(f"--> best epoch {best_epoch} | val_acc {best_acc:.4f} | TEST acc {test_acc:.4f} | {train_time/60:.1f} phut")
    print(report)
    result.update(model=model, history=hist_df, cm=cm, preds=preds)
    return result
