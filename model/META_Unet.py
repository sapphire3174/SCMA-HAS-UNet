import torch
import torch.nn as nn
import torch.nn.functional as F
from model.ResNet import resnet34
from model.ResNet import resnet50
import math
# from mmcv.ops import DeformConv2dPack  # unused import, commented to avoid mmcv dependency
from einops import rearrange
from module.CBAM import CBAM
from module.sim import Simam_module
from module.SENet import SEAttention
from module.ECA import ECAAttention
from module.aspp import ASPP
from module.scma import SCMA
from torchvision import models
from module.triple import TripletAttention
from module.ema import EMA
from module.cot import CoTAttention
from module.ScConv import ScConv
from module.part import Partial_conv3
from model.seresnet import SEResNet34
from module.AdaptiveSegmentationAttentionModule import AdaptiveSegmentationAttentionModule


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:  # drop_prob废弃率=0，或者不是训练的时候，就保持原来不变
        return x
    keep_prob = 1 - drop_prob  # 保持率
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # (b, 1, 1, 1) 元组  ndim 表示几维，图像为4维
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)  # 0-1之间的均匀分布[2,1,1,1]
    random_tensor.floor_()  # 下取整从而确定保存哪些样本 总共有batch个数
    output = x.div(keep_prob) * random_tensor  # 除以 keep_prob 是为了让训练和测试时的期望保持一致
    # 如果keep，则特征值除以 keep_prob；如果drop，则特征值为0
    return output  # 与x的shape保持不变


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class CBR(nn.Module):

    def __init__(self, nIn, nOut, kSize, stride=1, groups=1, d=1):
        super().__init__()
        padding = (kSize - 1) // 2
        self.conv2d = nn.Conv2d(nIn, nOut, kernel_size=kSize, stride=stride, padding=(padding, padding), bias=False,
                                groups=groups, dilation=d)
        self.bn = nn.BatchNorm2d(nOut)
        self.act = nn.PReLU(nOut)

    def forward(self, input):

        output = self.conv2d(input)
        output = self.bn(output)
        output = self.act(output)
        return output


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Self_Attention(nn.Module):
    def __init__(self, dim, ratio_h=2, ratio_w=2, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.,
                 proj_drop=0.):
        super().__init__()
        self.s = int(ratio_h * ratio_w)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.ke = nn.Conv2d(dim, dim, kernel_size=(ratio_h, ratio_w), stride=(ratio_h, ratio_w), bias=qkv_bias)
        self.ve = nn.Conv2d(dim, dim, kernel_size=(ratio_h, ratio_w), stride=(ratio_h, ratio_w), bias=qkv_bias)
        self.norm_k = nn.LayerNorm(head_dim)
        self.norm_v = nn.LayerNorm(head_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # 新增: 添加多头自注意力权重的监督学习
        self.attn_weight = nn.Parameter(torch.ones(num_heads) / num_heads)

    def forward(self, x):
        B, N, C = x.shape
        H = W = int(math.sqrt(N))
        qkv = self.qkv(x).reshape(B, N, 3, C).permute(2, 0, 1, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)
        q = q.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.ke(k.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2).reshape(B, N // self.s,
                                                                                              self.num_heads,
                                                                                              C // self.num_heads).permute(
            0, 2, 1, 3)
        v = self.ve(v.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2).reshape(B, N // self.s,
                                                                                              self.num_heads,
                                                                                              C // self.num_heads).permute(
            0, 2, 1, 3)
        k = self.norm_k(k)
        v = self.norm_v(v)

        # 使用权重进行加权
        attn = (q @ k.transpose(-2, -1)) * self.scale * self.attn_weight[:, None, None]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class ETransformer_block(nn.Module):

    def __init__(self, dim, ratio_h=2, ratio_w=2, num_heads=8, qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, out_features=None, mlp_ratio=4., ):
        super().__init__()
        self.out_features = out_features
        self.norm1 = norm_layer(dim)
        self.attn = Self_Attention(
            dim, ratio_h, ratio_w, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop,
            proj_drop=drop)
        # 新增: 添加drop path机制
        self.drop_path = DropPath(drop) if drop > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, out_features=out_features, act_layer=act_layer,
                       drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        if self.out_features:
            return self.mlp(self.norm2(x))
        else:
            return x + self.mlp(self.norm2(x))


class Self_Attention_local(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # 新增: 使用可学习的相对位置编码
        self.relative_position_bias = nn.Parameter(torch.zeros(num_heads, 1, 1))

    def forward(self, x):
        B, R, N, C = x.shape
        qkv = self.qkv(x).reshape(B, R, N, 3, self.num_heads, C // self.num_heads).permute(3, 0, 1, 4, 2, 5)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        # 加入相对位置偏差
        attn = (q @ k.transpose(-2, -1)) * self.scale + self.relative_position_bias
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(-1, -2).reshape(B, R, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class ETransformer_block_local(nn.Module):
    def __init__(self, dim, qkv_bias=False, qk_scale=None, num_heads=8, drop=0., attn_drop=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, out_features=None, mlp_ratio=4., ):
        super().__init__()
        self.out_features = out_features
        self.norm1 = norm_layer(dim)
        self.attn = Self_Attention_local(
            dim, qkv_bias=qkv_bias, qk_scale=qk_scale, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, out_features=out_features, act_layer=act_layer,
                       drop=drop)
        # 新增: 添加drop path机制
        self.drop_path = DropPath(drop) if drop > 0. else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        if self.out_features:
            return self.mlp(self.norm2(x))
        else:
            return x + self.mlp(self.norm2(x))


class META(nn.Module):
    def __init__(self, dim, ph=4, pw=4, ratio_h=2, ratio_w=2, num_heads=8, drop=0., attn_drop=0.):
        super().__init__()
        self.ph = ph
        self.pw = pw
        self.loc_attn = ETransformer_block_local(dim=dim, num_heads=num_heads, drop=drop, attn_drop=attn_drop)
        self.glo_attn = ETransformer_block(dim=dim, ratio_h=ratio_h, ratio_w=ratio_w, num_heads=num_heads, drop=drop,
                                           attn_drop=attn_drop)
        # 新增: 添加全局自注意力与局部自注意力的加权融合机制
        self.global_weight = nn.Parameter(torch.tensor(0.5))
        self.local_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, feature=False):
        b, c, h, w = x.shape
        loc_x = rearrange(x, 'b d (nh ph) (nw pw) -> b (nh nw) (ph pw) d', ph=self.ph, pw=self.pw)
        glo_x = x.flatten(2).transpose(1, 2)
        loc_y = self.loc_attn(loc_x)
        loc_y = rearrange(loc_y, 'b (nh nw) (ph pw) d -> b d (nh ph) (nw pw)', nh=h // self.ph, nw=w // self.pw,
                          ph=self.ph, pw=self.pw)
        glo_y = self.glo_attn(glo_x)
        glo_y = glo_y.transpose(1, 2).reshape(b, c, h, w)

        # 加权融合全局和局部特征
        y = self.local_weight * loc_y + self.global_weight * glo_y
        y = torch.sigmoid(y)
        if feature:
            return loc_y, glo_y, x * y
        else:
            return x * y



class Seg_head(nn.Module):
    def __init__(self, nIn, nOut):
        """this class defines the seg-head used in the META-Unet

        Args:
            nIn (_type_): the number of channel dimension of the input feature map
            nOut (_type_): the number of channel dimension of the output feature map (i.e. the number of the classes)
        """
        super().__init__()
        self.conv1 = CBR(nIn=nIn, nOut=nIn, kSize=3)
        self.conv2 = nn.Conv2d(nIn, nOut, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        x = x + self.conv1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        x = self.conv2(x)

        return x

from model.ResNet import resnet18
class META_Unet_my(nn.Module):
    def __init__(self, nIn=1, classes=1, p1=4, p2=4, p3=4):
        """this class defines the META-Unet

        Args:
            nIn (int, optional): the number of channel dimension of the input image. Defaults to 3.
            classes (int, optional): the number of the classes. Defaults to 2.
            p1 (int, optional): the patch size used in the first META module. Defaults to 4.
            p2 (int, optional): the patch size used in the second META module. Defaults to 4.
            p3 (int, optional): the patch size used in the third META module. Defaults to 4.
        """
        super().__init__()
        self.backbone = resnet34(pretrained=True)
        channel = [32, 64, 128, 256, 512]
        num_heads = 4

        self.proj4 = CBR(nIn=channel[1], nOut=channel[0], kSize=1)
        self.proj8 = CBR(nIn=channel[2], nOut=channel[0], kSize=1)
        self.proj16 = CBR(nIn=channel[3], nOut=channel[0], kSize=1)
        self.proj32 = CBR(nIn=channel[4], nOut=channel[0], kSize=1)

        self.mstf32_16 = META(dim=channel[0], ph=p1, pw=p1, ratio_h=4, ratio_w=4, num_heads=num_heads, drop=0.,
                              attn_drop=0.)
        self.mstf16_8 = META(dim=channel[0], ph=p2, pw=p2, ratio_h=8, ratio_w=8, num_heads=num_heads, drop=0.,
                             attn_drop=0.)
        self.mstf8_4 = META(dim=channel[0], ph=p3, pw=p3, ratio_h=8, ratio_w=8, num_heads=num_heads, drop=0.,
                            attn_drop=0.)

        self.seg_head = Seg_head(channel[0], classes)
        # self.eca = ECAAttention()
        # self.skn = SKAttention(channel=1, reduction=8)
        # self.cbam = CBAM(32)
        # self.coa = CoordAtt(inp=32,oup=32)
        # self.sim = Simam_module()
        self.scma128 = SCMA(s=128)
        self.scma64 = SCMA(s=64)
        self.scma32 = SCMA(s=32)
        self.scma16 = SCMA(s=16)
        # self.aspp = ASPP(32,[6, 12, 18])
        # # # self.se = SEAttention(channel=1,reduction=8)
        # self.cot = CoTAttention(32)
        # self.ada = AdaptiveSegmentationAttentionModule(kernel_size=3)
        self.scconv = ScConv(32)
        # self.conv1 = nn.Conv2d(32,1,kernel_size=3,padding=1)


    def feature_forward(self, x):
        attention_list = []
        _, feat4, feat8, feat16, feat32 = self.backbone(x)

        feat4 = self.proj4(feat4)
        feat8 = self.proj8(feat8)
        feat16 = self.proj16(feat16)
        feat32 = self.proj32(feat32)

        feat32 = F.interpolate(feat32, scale_factor=2, mode="bilinear", align_corners=True)
        loc_16, glo_16, feat16 = self.mstf32_16(feat16 + feat32, feature=True)
        feat16 = F.interpolate(feat16, scale_factor=2, mode="bilinear", align_corners=True)
        loc_8, glo_8, feat8 = self.mstf16_8(feat8 + feat16, feature=True)
        feat8 = F.interpolate(feat8, scale_factor=2, mode="bilinear", align_corners=True)
        loc_4, glo_4, feat4 = self.mstf8_4(feat4 + feat8, feature=True)

        # b, c, h, w = feat4.shape
        # feat4 = feat4.flatten(2).transpose(-1, -2)
        # feat4 = self.emts1(feat4)
        # feat4 = feat4.transpose(-1, -2).reshape(b, c, h, w)
        feat = self.seg_head(feat4)
        attention_list.append(loc_16)
        attention_list.append(glo_16)
        attention_list.append(loc_8)
        attention_list.append(glo_8)
        attention_list.append(loc_4)
        attention_list.append(glo_4)
        # feat4 = F.interpolate(feat4, scale_factor=4, mode="bilinear", align_corners=True)
        # feat = self.seg_head(feat4)

        return attention_list, feat

    def forward(self, x):
        # x = self.eca(x)
        # x = self.conv1(x)
        _, feat4, feat8, feat16, feat32 = self.backbone(x)
        feat4 = self.proj4(feat4)
        feat8 = self.proj8(feat8)
        feat16 = self.proj16(feat16)
        feat32 = self.proj32(feat32)
        feat4 = self.scma128(feat4)
        feat8 = self.scma64(feat8)
        feat16 = self.scma32(feat16)
        feat32 = self.scma16(feat32)
        feat32 = F.interpolate(feat32, scale_factor=2, mode="bilinear", align_corners=True)
        feat16 = self.mstf32_16(feat16 + feat32)
        feat16 = self.scconv(feat16)
        feat16 = F.interpolate(feat16, scale_factor=2, mode="bilinear", align_corners=True)
        feat8 = self.mstf16_8(feat8 + feat16)
        feat8 = self.scconv(feat8)
        feat8 = F.interpolate(feat8, scale_factor=2, mode="bilinear", align_corners=True)
        feat4 = self.mstf8_4(feat4 + feat8)
        # feat4 = self.aspp(feat4)
        # feat4 = self.cbam1(feat4)


        # b, c, h, w = feat4.shape
        # feat4 = feat4.flatten(2).transpose(-1, -2)
        # feat4 = self.emts1(feat4)
        # feat4 = feat4.transpose(-1, -2).reshape(b, c, h, w)
        feat4 = self.scma128(feat4)
        # feat4 = self.eca(feat4)
        # feat4 = self.ada(feat4)
        feat = self.seg_head(feat4)

        # feat4 = F.interpolate(feat4, scale_factor=4, mode="bilinear", align_corners=True)
        # feat = self.seg_head(feat4)

        return feat

if __name__ == '__main__':
    from torchsummary import summary
    # x=torch.randn(8,1,512,512)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=META_Unet_my().to(device)
    # print(net(x).shape)
    summary(net, input_size=(1, 512, 512))

