# 数据目录

数据集未随代码上传。请把牙齿分割数据集按以下结构放入本目录：

```
data/
├── Training_Images/*.png
├── Training_Labels/*.png
├── Val_Images/*.png
└── Val_Labels/*.png
```

训练时通过 `--data` 参数指定该目录（默认 `D:/wzh1/dataset/tooth`）。
