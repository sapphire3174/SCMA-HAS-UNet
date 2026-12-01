import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AdaptiveSegmentationAttentionModule(nn.Module):
    def __init__(self, kernel_size=3, epsilon=1e-5):
        super(AdaptiveSegmentationAttentionModule, self).__init__()
        self.kernel_size = kernel_size
        self.epsilon = epsilon
        self.act = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()

        # 计算局部均值
        local_mean = F.avg_pool2d(x, self.kernel_size, stride=1, padding=self.kernel_size // 2)

        # 计算全局均值
        global_mean = x.mean(dim=[2, 3], keepdim=True)

        # 计算边界注意力权重
        boundary_weight = torch.abs(x - local_mean) / (torch.abs(x - global_mean) + self.epsilon)

        # 应用边界注意力权重
        y = x * self.act(boundary_weight)

        return y


# 测试模块
if __name__ == "__main__":
    x = torch.randn(8, 32, 256, 256)  # 1个批次，3个通道，256x256的图像
    model = AdaptiveSegmentationAttentionModule(kernel_size=3)
    y = model(x)
    print(y.shape)
