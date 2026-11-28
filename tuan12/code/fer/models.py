"""CNN cho FER2013: kien truc cau hinh duoc (so block, activation, BN, dropout)."""
import torch
import torch.nn as nn

# (so kenh, so lop conv) cho tung block; sau moi block: MaxPool(2) + Dropout
ARCHS = {
    "small":  [(64, 2), (128, 2)],
    "medium": [(64, 2), (128, 2), (256, 2)],
    "large":  [(64, 2), (128, 2), (256, 3), (512, 3)],
}

ACTIVATIONS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "leaky_relu": lambda: nn.LeakyReLU(0.1, inplace=True),
    "elu": lambda: nn.ELU(inplace=True),
    "tanh": lambda: nn.Tanh(),
    "sigmoid": lambda: nn.Sigmoid(),
}


class FERNet(nn.Module):
    def __init__(self, arch="medium", activation="relu", use_bn=True,
                 dropout_conv=0.2, dropout_fc=0.5, hidden=1024,
                 num_classes=7, in_size=48):
        super().__init__()
        blocks = ARCHS[arch] if isinstance(arch, str) else arch
        layers, in_ch = [], 1
        self.conv_idx = []                       # vi tri cac Conv2d trong self.features
        for ch, n in blocks:
            for _ in range(n):
                self.conv_idx.append(len(layers))
                layers.append(nn.Conv2d(in_ch, ch, 3, padding=1, bias=not use_bn))
                if use_bn:
                    layers.append(nn.BatchNorm2d(ch))
                layers.append(ACTIVATIONS[activation]())
                in_ch = ch
            layers += [nn.MaxPool2d(2), nn.Dropout(dropout_conv)]
        self.features = nn.Sequential(*layers)
        # vi tri lop activation ngay sau conv cuoi cung (de lay feature map)
        self.last_act_idx = self.conv_idx[-1] + (2 if use_bn else 1)
        feat_dim = in_ch * (in_size // 2 ** len(blocks)) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(feat_dim, hidden), ACTIVATIONS[activation](),
            nn.Dropout(dropout_fc), nn.Linear(hidden, num_classes))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if activation in ("sigmoid", "tanh"):
                    nn.init.xavier_normal_(m.weight)      # hop voi ham bao hoa
                else:
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x))

    def conv_layer(self, which=-1):
        """which=-1: conv cuoi cung; which=0: conv dau tien."""
        return self.features[self.conv_idx[which]]

    def last_feature_maps(self, x):
        """Feature map sau (conv cuoi -> BN -> activation), truoc MaxPool."""
        return self.features[: self.last_act_idx + 1](x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
