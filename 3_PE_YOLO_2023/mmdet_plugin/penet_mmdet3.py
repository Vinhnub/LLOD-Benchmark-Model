import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmdet.registry import MODELS


class Lap_Pyramid_Conv(nn.Module):
    def __init__(self, num_high=3, kernel_size=5, channels=3):
        super().__init__()
        self.num_high = num_high
        self.kernel = self.gauss_kernel(kernel_size, channels)

    def gauss_kernel(self, kernel_size, channels):
        kernel = cv2.getGaussianKernel(kernel_size, 0).dot(
            cv2.getGaussianKernel(kernel_size, 0).T
        )
        kernel = torch.FloatTensor(kernel).unsqueeze(0).repeat(channels, 1, 1, 1)
        kernel = nn.Parameter(data=kernel, requires_grad=False)
        return kernel

    def conv_gauss(self, x, kernel):
        n_channels, _, kw, kh = kernel.shape
        x = F.pad(x, (kw // 2, kh // 2, kw // 2, kh // 2), mode='reflect')
        x = F.conv2d(x, kernel.to(device=x.device, dtype=x.dtype), groups=n_channels)
        return x

    def downsample(self, x):
        return x[:, :, ::2, ::2]

    def pyramid_down(self, x):
        return self.downsample(self.conv_gauss(x, self.kernel))

    def upsample(self, x):
        up = torch.zeros(
            (x.size(0), x.size(1), x.size(2) * 2, x.size(3) * 2),
            device=x.device,
            dtype=x.dtype,
        )
        up[:, :, ::2, ::2] = x * 4
        return self.conv_gauss(up, self.kernel)

    def pyramid_decom(self, img):
        current = img
        pyr = []
        for _ in range(self.num_high):
            down = self.pyramid_down(current)
            up = self.upsample(down)
            if up.shape[2:] != current.shape[2:]:
                up = F.interpolate(up, size=current.shape[2:], mode='bilinear', align_corners=False)
            diff = current - up
            pyr.append(diff)
            current = down
        pyr.append(current)
        return pyr

    def pyramid_recons(self, pyr):
        image = pyr[0]
        for level in pyr[1:]:
            up = self.upsample(image)
            if up.shape[2:] != level.shape[2:]:
                up = F.interpolate(up, size=level.shape[2:], mode='bilinear', align_corners=False)
            image = up + level
        return image


class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.conv_x = nn.Conv2d(in_features, out_features, 3, padding=1)
        self.block = nn.Sequential(
            nn.Conv2d(in_features, in_features, 3, padding=1),
            nn.LeakyReLU(True),
            nn.Conv2d(in_features, in_features, 3, padding=1),
        )

    def forward(self, x):
        return self.conv_x(x + self.block(x))


class DPM(nn.Module):
    def __init__(self, inplanes, planes, act=None, bias=False):
        super().__init__()
        if act is None:
            act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.conv_mask = nn.Conv2d(inplanes, 1, kernel_size=1, bias=bias)
        self.softmax = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()
        self.channel_add_conv = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1, bias=bias),
            act,
            nn.Conv2d(planes, inplanes, kernel_size=1, bias=bias),
        )

    def spatial_pool(self, x):
        batch, channel, height, width = x.size()
        input_x = x.view(batch, channel, height * width).unsqueeze(1)
        context_mask = self.conv_mask(x).view(batch, 1, height * width)
        context_mask = self.softmax(context_mask).unsqueeze(3)
        context = torch.matmul(input_x, context_mask).view(batch, channel, 1, 1)
        return context

    def forward(self, x):
        context = self.spatial_pool(x)
        channel_add_term = self.channel_add_conv(context)
        return x + channel_add_term


def sobel(img):
    """Exact Sobel edge map from PENet.py, transferred onto img's device and dtype."""
    add_x_total = torch.zeros_like(img)
    img_cpu = img.detach().cpu().numpy()
    for i in range(img.shape[0]):
        x = img_cpu[i].transpose(1, 2, 0) * 255.0
        x_x = cv2.Sobel(x, cv2.CV_64F, 1, 0)
        x_y = cv2.Sobel(x, cv2.CV_64F, 0, 1)
        add_x = cv2.addWeighted(x_x, 0.5, x_y, 0.5, 0)
        add_x_t = torch.from_numpy(add_x.transpose(2, 0, 1)).to(device=img.device, dtype=img.dtype) / 255.0
        add_x_total[i] = add_x_t
    return add_x_total


class LowPassModule(nn.Module):
    def __init__(self, in_channel, sizes=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(s, s))) for s in sizes])
        self.relu = nn.ReLU()
        ch = in_channel // 4
        self.channel_splits = [ch, ch, ch, ch]

    def forward(self, feats):
        h, w = feats.size(2), feats.size(3)
        feats_split = torch.split(feats, self.channel_splits, dim=1)
        priors = [
            F.interpolate(self.stages[i](feats_split[i]), size=(h, w), mode='bilinear', align_corners=False)
            for i in range(4)
        ]
        bottle = torch.cat(priors, 1)
        return self.relu(bottle)


class AE(nn.Module):
    def __init__(self, n_feat, reduction=8, bias=False, groups=1):
        super().__init__()
        self.n_feat = n_feat
        self.groups = groups
        self.reduction = reduction
        self.agg = nn.Conv2d(6, 3, 1, stride=1, padding=0, bias=False)
        self.conv_edge = nn.Conv2d(3, 3, kernel_size=1, bias=bias)

        self.res1 = ResidualBlock(3, 32)
        self.res2 = ResidualBlock(32, 3)
        self.dpm = nn.Sequential(DPM(32, 32))

        self.conv1 = nn.Conv2d(3, 32, kernel_size=1)
        self.conv2 = nn.Conv2d(32, 3, kernel_size=1)
        self.lpm = LowPassModule(32)
        self.fusion = nn.Conv2d(6, 3, kernel_size=1)

    def forward(self, x):
        s_x = sobel(x)
        s_x = self.conv_edge(s_x)

        res = self.res1(x)
        res = self.dpm(res)
        res = self.res2(res)
        out = torch.cat([res, s_x + x], dim=1)
        out = self.agg(out)

        low_fea = self.conv1(x)
        low_fea = self.lpm(low_fea)
        low_fea = self.conv2(low_fea)

        out = torch.cat([out, low_fea], dim=1)
        out = self.fusion(out)
        return out


@MODELS.register_module(force=True)
class PENet(BaseModule):
    def __init__(
        self,
        num_high=3,
        ch_blocks=32,
        up_ksize=1,
        high_ch=32,
        high_ksize=3,
        ch_mask=32,
        gauss_kernel=5,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.num_high = num_high
        self.lap_pyramid = Lap_Pyramid_Conv(num_high, gauss_kernel)
        for i in range(0, self.num_high + 1):
            self.add_module(f'AE_{i}', AE(3))

    def forward(self, x):
        pyrs = self.lap_pyramid.pyramid_decom(img=x)
        trans_pyrs = []
        for i in range(self.num_high + 1):
            trans_pyr = getattr(self, f'AE_{i}')(pyrs[-1 - i])
            trans_pyrs.append(trans_pyr)
        out = self.lap_pyramid.pyramid_recons(trans_pyrs)
        return out
