# 牙齿图像分割 — 多种子对比实验

2D 医学图像分割实验。提出模型 **META-Unet-my**（`model/META_Unet.py`），与三个基线在 3 个随机种子（42 / 123 / 2024）下对比，训练与评估见下方脚本。

## 模型对照

| 名称 | 说明 | 文件 |
|------|------|------|
| `ours` | META-Unet-my（本文模型） | `model/META_Unet.py` |
| `attunet` | AttU-Net | `model/att_unet.py` |
| `metaunet` | META-Unet | `model/meta.py` |
| `cmunext` | CMUNeXt | `model/CMUNeXt.py` |

`model/` 下还保留了更多尝试过的分割模型（UNet / UNet++ / TransUNet / VM-Unet 等），`module/` 为可插拔注意力模块，`utils/` 为数据加载与评估指标。

## 目录结构

```
.
├── train_seed.py         # 多种子训练（ours/attunet/metaunet/cmunext）
├── train.py / test*.py   # 训练与测试脚本
├── eval_seed.py          # 单种子评估
├── analyze_multiseed.py  # 多种子结果汇总（均值±标准差/置信区间/配对检验）
├── p-value1.py / p-value2.py
├── predict.py / ui.py    # 推理 / 可视化界面
├── estimate.py / speed.py / pinggu.py / esti.py  # 参数量/FLOPs/速度评估
├── 2dqie.py / 3dqie.py   # 2D / 3D Dice 评估
├── run_*.sh              # 训练/评估运行脚本
├── model/                # 模型定义
├── module/               # 注意力模块
├── utils/                # 数据加载 / 指标
├── scratch/              # 实验性/废弃脚本
└── data/                 # 数据集（留空，见 data/README.md）
```

## 环境

```bash
pip install -r requirements.txt
# 另需 PyTorch（建议 >=1.8）、numpy、scipy、pandas
```

## 运行

```bash
# 训练 ours（META-Unet-my）
python train_seed.py --model ours --seed 42 --data data --out outputs

# 训练基线（微调）
python train_seed.py --model cmunext --seed 42 --data data --out outputs --finetune_from /path/to/cmunext.pth

# 评估
python eval_seed.py ...
python analyze_multiseed.py ...
```

数据集结构见 `data/README.md`。
