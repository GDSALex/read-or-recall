"""The network shared by villa's `ink_9um`, Reader V3 and Argus V3: 17 layers around the surface -> ink logit per pixel.
A compact version for inference only. It keeps the parameter names, so it loads the public checkpoints as they are."""
import numpy as np
import torch
import torch.nn as nn

LAYERS = 17


class Conv(nn.Module):
    def __init__(self, i, o, k=3, stride=1, bias=True, act=True):
        super().__init__()
        ops = [nn.Conv2d(i, o, k, stride, (k - 1) // 2, bias=bias), nn.InstanceNorm2d(o, eps=1e-5, affine=True)]
        self.all_modules = nn.Sequential(*ops, *([nn.LeakyReLU(.01, inplace=True)] if act else []))

    def forward(self, x):
        return self.all_modules(x)


class Residual(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.conv1, self.conv2 = Conv(i, o, stride=stride), Conv(o, o, act=False)
        self.skip = nn.Sequential(*([nn.AvgPool2d(stride, stride)] if stride != 1 else []), *([Conv(i, o, 1, bias=False, act=False)] if i != o else []))
        self.nonlin2 = nn.LeakyReLU(.01, inplace=True)

    def forward(self, x):
        return self.nonlin2(self.conv2(self.conv1(x)) + self.skip(x))


class Box(nn.Module):
    """A container, only to keep the names."""

    def __init__(self, **modules):
        super().__init__()
        for k, m in modules.items():
            setattr(self, k, m)


class UNet(nn.Module):
    def __init__(self, width=(32, 64, 128, 256, 320, 320), blocks=(1, 3, 4, 6, 6, 6)):
        super().__init__()
        stages, i = [], width[0]
        for s, (o, n) in enumerate(zip(width, blocks)):
            stages.append(Box(blocks=nn.Sequential(*[Residual(i if b == 0 else o, o, 2 if s and b == 0 else 1) for b in range(n)])))
            i = o
        pairs = list(zip(width[:0:-1], width[-2::-1]))
        self.shared_encoder = Box(stem=Box(convs=nn.Sequential(Conv(width[0], width[0]))), stages=nn.ModuleList(stages))
        self.shared_decoder = Box(stages=nn.ModuleList([Box(convs=nn.Sequential(Conv(2 * b, b))) for _, b in pairs]),
                                  transpconvs=nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2) for a, b in pairs]))
        self.task_heads = nn.ModuleDict(dict(ink=nn.Conv2d(width[0], 1, 1)))

    def forward(self, x):
        x, skips = self.shared_encoder.stem.convs(x), []
        for s in self.shared_encoder.stages:
            x = s.blocks(x)
            skips.append(x)
        for i, (up, stage) in enumerate(zip(self.shared_decoder.transpconvs, self.shared_decoder.stages)):
            x = stage.convs(torch.cat((up(x), skips[-(i + 2)]), 1))
        return self.task_heads['ink'](x)


class DepthFusion(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        part = lambda i: [nn.Conv3d(i, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(.01, inplace=True)]
        self.features = nn.Sequential(*part(1), *part(c))
        self.attention_logits = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        f = self.features(x)
        w = torch.softmax(self.attention_logits(f).float(), dim=2)
        return torch.cat([(f * w.to(f.dtype)).sum(2), f.amax(2)], 1)


class Reader(nn.Module):
    """x [B, 1, 17, H, W], normalised; H and W multiples of 32 -> logit [B, H, W]"""

    def __init__(self):
        super().__init__()
        self.network, self.depth_fusion = UNet(), DepthFusion()

    def forward(self, x):
        return self.network(self.depth_fusion(x))[:, 0]


def load(path, device):
    c = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.is_tensor(next(iter(c.values()))):
        c = next(c[k] for k in ('ema_model', 'model', 'state_dict', 'model_state_dict') if isinstance(c.get(k), dict))
    c = {k.removeprefix('module.').removeprefix('_orig_mod.'): v for k, v in c.items()}
    net = Reader()
    own = net.state_dict()
    missing = [k for k in own if k not in c]
    unknown = [k for k in c if k not in own and k.split('.')[-2] not in ('conv', 'norm')]          # `conv` and `norm` are second names of the same weights
    if missing or unknown:
        raise SystemExit(f'{path} is not a model of this family: missing {missing[:2]}, unknown {unknown[:2]}')
    net.load_state_dict({k: c[k] for k in own})
    return net.to(device).eval()


def normalise(a):
    """villa's `robust_mad` for one window (17, H, W): cut at the 1st and 99th percentile, minus the median, over 1.4826 MAD."""
    a = a.astype(np.float32)
    s = a[:, ::2, ::2]
    lo, hi = np.percentile(s, (1, 99))
    s = s.clip(lo, hi)
    med = np.median(s)
    scale = 1.4826 * np.median(np.abs(s - med))
    return ((a.clip(lo, hi) - med) / (scale if scale > 1e-6 else max(float(s.std()), 1.))).astype(np.float32)
