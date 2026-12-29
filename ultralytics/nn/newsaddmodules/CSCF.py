import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['CSCF ']


def num_trainable_params(model):
    nums = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return nums


class GlobalSalienceExtract(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(2, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        max_ = x.max(1, keepdim=True)[0]
        return self.proj(torch.cat([avg, max_], dim=1))


class LocalContextExtract(nn.Module):
    def __init__(self, dim, reduction=None):
        super().__init__()
        self.reduction = 1 if reduction is None else 2
        self.dconv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        self.proj = nn.Sequential(
            nn.Conv2d(dim, dim // self.reduction, 1),
            nn.BatchNorm2d(dim // self.reduction),
            nn.Conv2d(dim // self.reduction, dim, 1),
            nn.BatchNorm2d(dim)
        )

    def forward(self, x):
        return self.proj(self.dconv(x))


class MultiScaleCompFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.local_ext = LocalContextExtract(dim)
        self.global_ext = GlobalSalienceExtract()
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x, g):
        local_feat = self.local_ext(x)
        global_feat = self.global_ext(g)
        if global_feat.shape[1] != local_feat.shape[1]:
            global_feat = global_feat.expand(-1, local_feat.shape[1], -1, -1)
        return self.bn(local_feat + global_feat)


class ChannelAtt(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.gap(x))


class SpatialAtt(nn.Module):
    def __init__(self, kernel_size=5):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_out, max_out], dim=1)
        attn = self.conv(attn)
        return self.sigmoid(attn)


class CSCF (nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.multi_fuse = MultiScaleCompFusion(dim)
        self.modal_select = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1),
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim // 4, 3, padding=1),
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, 2, 1)
        )

        self.ca = ChannelAtt(dim)
        self.sa = SpatialAtt(kernel_size=5)
        self.gate_vis = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )
        self.gate_ir = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )
    
        self.light_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
    
        self.out_map = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim)
        )
    
        self.norm = nn.BatchNorm2d(dim)
        self.res_scale = nn.Parameter(torch.ones(1) * 0.15)
    
    def forward(self, data):
        vis_feat, ir_feat = data[0], data[1]
        identity = vis_feat
    
        # Dual attention enhancement
        vis_feat = self.ca(vis_feat) * self.sa(vis_feat)
        ir_feat = self.ca(ir_feat) * self.sa(ir_feat)
    
        multi_feat = self.multi_fuse(vis_feat, ir_feat)
        modal_weight = F.softmax(self.modal_select(multi_feat), dim=1)
        w_vis, w_ir = modal_weight.split(1, dim=1)
    
        vis_enh = w_vis * vis_feat + vis_feat
        ir_enh = w_ir * ir_feat + ir_feat
    
        # Bidirectional gate
        gate_v = self.gate_vis(ir_enh)
        gate_i = self.gate_ir(vis_enh)
    
        # Multi-path gated fusion
        fuse_total = vis_enh * gate_v + ir_enh * gate_i + vis_enh * gate_i + ir_enh * gate_v
        fuse_total = fuse_total / 3.0
    
        mod_map = torch.sigmoid(self.light_proj(fuse_total))
        feat_out = self.out_map(mod_map * identity)
    
        return self.norm(feat_out + self.res_scale * identity)
