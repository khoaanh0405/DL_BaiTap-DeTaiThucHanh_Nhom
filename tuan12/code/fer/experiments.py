"""Danh sach cac thi nghiem (moi nhom thay doi 1 yeu to so voi baseline A2_medium).

Baseline: kien truc medium, ReLU, BatchNorm, Adam lr=1e-3, augmentation co ban.
"""
from .train import run_experiment

EXPERIMENT_GROUPS = {
    "A_kien_truc": [
        dict(name="A1_small", arch="small"),
        dict(name="A2_medium", arch="medium"),            # BASELINE
        dict(name="A3_large", arch="large"),
    ],
    "B_activation": [
        dict(name="B1_leaky_relu", activation="leaky_relu"),
        dict(name="B2_elu", activation="elu"),
        dict(name="B3_tanh", activation="tanh"),
        dict(name="B4_sigmoid", activation="sigmoid"),
    ],
    "C_optimizer_lr": [
        dict(name="C1_adam_lr1e-4", lr=1e-4),
        dict(name="C2_sgd_lr0.01", optimizer="sgd", lr=0.01),
        dict(name="C3_adamw_cosine", optimizer="adamw", lr=1e-3, scheduler="cosine"),
        dict(name="C4_adam_batch64", batch_size=64),
    ],
    "D_augmentation": [
        dict(name="D1_no_augment", augment=False),
        dict(name="D2_aug_manh", rotation=20, shift=0.15, zoom=0.2),
    ],
    "E_regularization": [
        dict(name="E1_no_batchnorm", use_bn=False, lr=1e-4),
        dict(name="E2_dropout_thap", dropout_conv=0.1, dropout_fc=0.3),
        dict(name="E3_dropout_cao", dropout_conv=0.3, dropout_fc=0.6),
        dict(name="E4_label_smoothing", label_smoothing=0.1),
        dict(name="E5_class_weight", class_weight=True),
    ],
}


def run_group(group, data, epochs=None, skip_if_done=True, **kw):
    """Chay lan luot cac thi nghiem trong 1 nhom. epochs=3 de chay thu nhanh."""
    results = []
    for cfg in EXPERIMENT_GROUPS[group]:
        cfg = dict(cfg)
        if epochs is not None:
            cfg["epochs"] = epochs
        results.append(run_experiment(cfg, data, skip_if_done=skip_if_done, **kw))
    return results
