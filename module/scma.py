import torch
import torch.nn as nn


class SCMA(nn.Module):
    def __init__(self, s, reduction=16, ):
        super(SCMA, self).__init__()

        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 确保MaxPool2d能够在每个特征图上进行池化操作
        self.max_pool = nn.MaxPool2d(kernel_size=(s, s))  # 使用与输入相同的池化窗口
        self.fc = nn.Sequential(
            nn.Conv2d(32, 32 // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(32 // reduction, 32, 1, bias=False)  # 修复点
        )
        self.sigmoid_channel = nn.Sigmoid()

        # 空间注意力
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        # 通道注意力
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_attn = self.sigmoid_channel(avg_out + max_out)
        x_channel = x * channel_attn

        # 空间注意力
        avg_out = torch.mean(x_channel, dim=1, keepdim=True)
        max_out, _ = torch.max(x_channel, dim=1, keepdim=True)
        spatial_attn = self.sigmoid_spatial(self.conv_spatial(torch.cat([avg_out, max_out], dim=1)))

        # 确保空间注意力图的尺寸与输入一致
        spatial_attn = torch.nn.functional.interpolate(spatial_attn, size=(x.size(2), x.size(3)), mode='bilinear',
                                                       align_corners=False)

        x_spatial = x_channel * spatial_attn

        return x_spatial


# 示例：使用SCMA模块
x = torch.randn(8, 32, 128, 128)  # 示例输入
scma_module = SCMA(s=128)
output = scma_module(x)
print(output.shape)  # 输出的形状
