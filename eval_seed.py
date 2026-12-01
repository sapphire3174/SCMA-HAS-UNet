import os, sys, argparse, glob
import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn

cudnn.benchmark = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build_model(name):
    if name == "ours":
        from model.META_Unet import META_Unet_my
        return META_Unet_my(nIn=1, classes=1)
    if name == "attunet":
        from model.att_unet import AttU_Net
        return AttU_Net(in_channel=1, num_classes=1)
    if name == "metaunet":
        from model.meta import META_Unet
        return META_Unet(nIn=1, classes=1)
    if name == "cmunext":
        from model.CMUNeXt import CMUNeXt
        return CMUNeXt(input_channel=1, num_classes=1)
    raise ValueError(name)


def dice_iou(pred, gt):
    pred = pred.astype(bool); gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    dice = 2 * inter / (pred.sum() + gt.sum() + 1e-6)
    iou = inter / (pred.sum() + gt.sum() - inter + 1e-6)
    return float(dice), float(iou)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default="D:/wzh1/dataset/tooth")
    ap.add_argument("--ckpt_dir", default="D:/wzh1/unet_42-master/X1_multiseed")
    ap.add_argument("--out_dir", default="D:/wzh1/unet_42-master/X1_multiseed")
    ap.add_argument("--max_images", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(args.model).to(device)
    ckpt = os.path.join(args.ckpt_dir, f"best_{args.model}_seed{args.seed}.pth")
    net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    net.eval()

    img_dir = os.path.join(args.data, "Test_Images")
    lbl_dir = os.path.join(args.data, "Test_Labels")
    files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    if args.max_images:
        files = files[:args.max_images]

    rows = []
    with torch.no_grad():
        for fp in files:
            name = os.path.basename(fp)
            img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (512, 512))
            lbl = cv2.imread(os.path.join(lbl_dir, name), cv2.IMREAD_GRAYSCALE)
            lbl = cv2.resize(lbl, (512, 512), interpolation=cv2.INTER_NEAREST)
            lbl = (lbl > 127).astype(np.uint8)

            x = torch.as_tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            logit = net(x)
            if isinstance(logit, tuple):
                logit = logit[0]
            prob = torch.sigmoid(logit).squeeze().cpu().numpy()
            pmask = (prob > 0.5).astype(np.uint8)
            d, i = dice_iou(pmask, lbl)
            rows.append((name, d, i))

    out_csv = os.path.join(args.out_dir, f"{args.model}_seed{args.seed}_test_metrics.csv")
    with open(out_csv, "w") as f:
        f.write("Image,Dice,IoU\n")
        for name, d, i in rows:
            f.write(f"{name},{d:.6f},{i:.6f}\n")
    d_arr = np.array([r[1] for r in rows]); i_arr = np.array([r[2] for r in rows])
    print(f"EVAL {args.model} seed{args.seed}: n={len(rows)} Dice={d_arr.mean():.4f}+/-{d_arr.std(ddof=1):.4f} IoU={i_arr.mean():.4f}+/-{i_arr.std(ddof=1):.4f} -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
