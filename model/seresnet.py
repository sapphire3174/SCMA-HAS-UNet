import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SEResNet34(nn.Module):
    def __init__(self, num_classes=1000):
        super(SEResNet34, self).__init__()
        self.resnet = resnet34(pretrained=False)

        # 替换ResNet34中的基本块为包含SE模块的SEBasicBlock
        self.resnet.layer1 = self._replace_block(self.resnet.layer1)
        self.resnet.layer2 = self._replace_block(self.resnet.layer2)
        self.resnet.layer3 = self._replace_block(self.resnet.layer3)
        self.resnet.layer4 = self._replace_block(self.resnet.layer4)

        self.fc = nn.Linear(512, num_classes)

    def _replace_block(self, layer):
        blocks = []
        for block in layer:
            blocks.append(nn.Sequential(
                block,
                SEBlock(block.conv1.out_channels)
            ))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)

        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

