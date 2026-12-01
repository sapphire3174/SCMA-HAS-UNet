from model.unet_model import UNet
from utils.dataset import ISBI_Loader, ISBI_Loader_val
from torch import optim
import torch.nn as nn
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from model.loss import Combined_Bce_Dice_Loss
from torchvision.utils import save_image
import torch.utils.data
import os
import random
import numpy as np
import torch
from model.unet_model import UNet
from utils.dataset import ISBI_Loader, ISBI_Loader_val
from torch import optim
import torch.nn as nn
from tqdm import tqdm
from model.TransUnet import get_transNet
from torchvision.utils import save_image
from PIL import Image
from model.loss import Combined_Bce_Dice_Loss
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
from model.unetplus import UnetPlusPlus
from model.META_Unet import META_Unet_my
from model.TransAttUnet import UNet_Attention_Transformer_Multiscale
import torch.utils.data
from model.meta import META_Unet
from model.CMUNeXt import CMUNeXt
from model.att_unet import AttU_Net
from model.ConD import ConDSeg
from model.Zig import ZRiR


# def set_seed(seed):
#     random.seed(seed)
#     np.random.seed(seed)
#     os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
#     os.environ['PYTHONHASHSEED'] = str(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#     torch.use_deterministic_algorithms(True)
    # torch.backends.cudnn.enabled = False

# set_seed(42)  # 设置随机种子

save_path = 'train_image'
def train_net(net, device, data_path,val_data_path, epochs=40, batch_size=1, lr=0.001):
    # 加载训练集
    torch.use_deterministic_algorithms(False)
    isbi_dataset = ISBI_Loader(data_path)
    print(len(isbi_dataset))
    per_epoch_num = len(isbi_dataset) / batch_size
    print(per_epoch_num)
    train_loader = torch.utils.data.DataLoader(dataset=isbi_dataset,
                                               batch_size=batch_size,
                                               shuffle=True, num_workers=0)

    val_dataset = ISBI_Loader_val(val_data_path)  # 假设有名为 val_data_path 的验证数据集路径
    print(len(val_dataset))
    val_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    # 定义RMSprop算法
    # optimizer = optim.RMSprop(net.parameters(), lr=lr, weight_decay=1e-8, momentum=0.9)
    optimizer = optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-8)
    # 用来存储损失的列表
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    # 训练epochs次
    with tqdm(total=(epochs) * per_epoch_num) as pbar:
        for epoch in range(epochs):
            # 训练模式
            net.train()
            running_loss = 0.0
            # 按照batch_size开始训练
            for i, (image, label) in enumerate(train_loader):
                optimizer.zero_grad()
                # 将数据拷贝到device中
                image = image.to(device=device, dtype=torch.float32)
                label = label.to(device=device, dtype=torch.float32)
                pred = net(image)
                # if isinstance(pred, tuple):
                #     pred = pred[0]  # 只使用元组中的第一个元素（预测值）
                # # 计算loss
                # loss = Combined_Bce_Dice_Loss(pred, label)
                # 修改
                if isinstance(pred, tuple):
                    mask, mask_fg, mask_bg, mask_uc = pred
                else:
                    mask = pred
                    mask_fg = mask_bg = mask_uc = None  # fallback

                # 主损失
                loss_main = Combined_Bce_Dice_Loss(mask, label)

                # 辅助损失（适当权重）
                loss_aux = 0.0
                if mask_fg is not None:
                    loss_aux += Combined_Bce_Dice_Loss(mask_fg, label)
                if mask_bg is not None:
                    loss_aux += Combined_Bce_Dice_Loss(mask_bg, label)
                if mask_uc is not None:
                    loss_aux += Combined_Bce_Dice_Loss(mask_uc, label)

                # 总损失
                loss = loss_main + 0.3 * loss_aux  # 你可以调节这个辅助损失的权重（0.1~0.5）
                # 更新参数
                loss.backward()
                optimizer.step()
                pbar.update(1)
                running_loss += loss.item()
                if i % 100 == 0:
                    print(f'{epoch}-{i}-loss===>>{loss.item()}')
                # _image = image[0]
                # _segment_image = label[0]
                # _out_image = pred[0]
                #
                # img = torch.stack([_segment_image, _out_image], dim=0)
                # # 创建 PIL 图像对象
                # save_image(img, f'{save_path}/{i}.png')
            # scheduler.step()  # 在每个epoch结束时调度器更新学习率
            net.eval()
            val_loss = 0.0
            with torch.no_grad():
                for val_image, val_label in val_loader:
                    val_image = val_image.to(device=device, dtype=torch.float32)
                    val_label = val_label.to(device=device, dtype=torch.float32)
                    val_pred = net(val_image)
                    # if isinstance(val_pred, tuple):  # 如果val_pred是元组，提取预测结果
                    #     val_pred = val_pred[0]
                    # 修改
                    if isinstance(val_pred, tuple):
                        mask, mask_fg, mask_bg, mask_uc = val_pred
                    else:
                        mask = val_pred
                        mask_fg = mask_bg = mask_uc = None

                    loss_val = Combined_Bce_Dice_Loss(mask, val_label)
                    if mask_fg is not None:
                        loss_val += 0.3 * (Combined_Bce_Dice_Loss(mask_fg, val_label) +
                                           Combined_Bce_Dice_Loss(mask_bg, val_label) +
                                           Combined_Bce_Dice_Loss(mask_uc, val_label))
                    val_loss += loss_val.item()
                    # val_loss += Combined_Bce_Dice_Loss(val_pred, val_label).item()

            val_loss /= len(val_loader)  # 计算平均验证损失
            train_losses.append(running_loss / per_epoch_num)
            val_losses.append(val_loss)

            print(f'Epoch {epoch} - Train Loss: {running_loss / per_epoch_num:.4f} - Val Loss: {val_loss:.4f}')
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(net.state_dict(), f'best_model.pth')
                # torch.save(net.state_dict(), f'teeth_{epoch + 1}.pth')
                print('Model saved with lower validation loss!')

    # 在训练完成后绘制并保存损失曲线图
    plt.figure(figsize=(10, 5))
    plt.plot(range(epochs), train_losses, label='Training Loss')
    plt.plot(range(epochs), val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.savefig('training_validation_loss.png')  # 保存为图片文件
    plt.show()  # 显示图像

if __name__ == "__main__":
    # 选择设备，有cuda用cuda，没有就用cpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 加载网络，图片单通道1，分类为1。
    # net = UNet(n_channels=1, n_classes=1)  # todo edit input_channels n_classes
    # net = AttU_Net()
    # net = CMUNeXt()
    # net = get_transNet(1)
    # net = UnetPlusPlus(num_classes=1)
    # net = META_Unet()
    # net = META_Unet_my()
    # net = UNet_Attention_Transformer_Multiscale(n_channels=1,n_classes=1)
    # net = ConDSeg()
    net = ZRiR(channels=[64, 128, 256, 512], num_classes=1, img_size=[256, 256], in_chans=1)
    # 将网络拷贝到deivce中
    #et.to(device=device)
    # net.load_state_dict(torch.load('teeth_40_metaunet_val_com_34_my.pth'))
    # 指定训练集地址，开始训练
    data_path = "D:/wzh1/dataset/tooth3d256"  # todo 修改为你本地的数据集位置
    val_path = "D:/wzh1/dataset/tooth3d256"
    # data_path = "D:/wzh1/dataset/1/2"  # todo 修改为你本地的数据集位置
    # val_path = "D:/wzh1/dataset/1/2"
    print("进度条出现卡着不动不是程序问题，是他正在计算，请耐心等待")
    train_net(net, device, data_path, val_path, epochs=40, batch_size=2)

