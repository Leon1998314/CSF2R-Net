import torch
import torch.nn as nn
from ultralytics.nn.modules import C3

__all__ = ['FSCR', 'C3k2_FSCR', 'C2f_FSCR']


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class FSCR(nn.Module):

    def __init__(self, dim, r=16):
        super().__init__()
        reduced_dim = max(dim // r, 8)
        self.dwconv = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False)
        self.spatial_proj = nn.Conv2d(dim, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Linear(dim, reduced_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_dim, dim, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
    
        # 空间注意力
        spatial_feat = self.dwconv(x)
        spatial_attn = self.spatial_proj(spatial_feat).sigmoid()
    
        # 通道注意力
        channel_pool = self.pool(x).view(B, C)
        channel_attn = self.channel_fc(channel_pool).view(B, C, 1, 1)


        attn = spatial_attn * channel_attn
        attn = attn + 0.5
    
        return x * attn + 0.2 * x


class Bottleneck_FSCR(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=((3, 3), (3, 3)), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0][0], 1)
        self.cv2 = Conv(c_, c2, k[1][0], 1, g=g)
        self.add = shortcut and c1 == c2
        self.attn = FSCR(c2)

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        out = self.attn(out)
        return x + out if self.add else out


class C2f_FSCR(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck_FSCR(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))





class C3k2_FSCR(C2f_FSCR):
    def __init__(self, c1, c2, n=1, c3k=False, num_tokens=49, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_FSCR(self.c, self.c, shortcut, g,
                                                                            k=((3, 3), (3, 3)), e=1.0) for _ in range(n)
        )