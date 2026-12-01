import os, sys, random, argparse, json, time
from functools import partial
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch import optim
from torch.utils.data import DataLoader

cudnn.benchmark = True

from utils.dataset import ISBI_Loader, ISBI_Loader_val
from model.loss import Combined_Bce_Dice_Loss


def collate_fn(batch):
    images = [torch.as_tensor(b[0], dtype=torch.float32) for b in batch]
    labels = [torch.as_tensor(b[1], dtype=torch.float32) for b in batch]
    return torch.stack(images, 0), torch.stack(labels, 0)


def _worker_init(seed, wid):
    np.random.seed(seed + wid)
    random.seed(seed + wid)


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
    raise ValueError(f"unknown model {name}")


def run(model_name, seed, data_path, out_dir, epochs=40, batch=8, lr=1e-4, workers=4, max_steps=None, finetune_from=None, no_augment=False):
    # ---- seed ----
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = build_model(model_name).to(device)
    if finetune_from:
        sd = torch.load(finetune_from, map_location=device, weights_only=True)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        print(f"[finetune] loaded {len(sd)-len(missing)} keys, {len(missing)} missing (random-init), {len(unexpected)} unexpected", flush=True)
    n_params = sum(p.numel() for p in net.parameters()) / 1e6

    worker_init_fn = partial(_worker_init, seed)

    train_ds = ISBI_Loader(data_path, augment=not no_augment)
    val_ds = ISBI_Loader_val(data_path)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              num_workers=workers, worker_init_fn=worker_init_fn,
                              collate_fn=collate_fn, persistent_workers=(workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False,
                            num_workers=workers, worker_init_fn=worker_init_fn,
                            collate_fn=collate_fn, persistent_workers=(workers > 0))

    opt = optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr*0.01)
    loss_fn = Combined_Bce_Dice_Loss

    ckpt_path = os.path.join(out_dir, f"best_{model_name}_seed{seed}.pth")
    log_path = os.path.join(out_dir, f"{model_name}_seed{seed}_history.json")

    train_losses, val_losses = [], []
    best_val = float("inf")
    per_epoch_num = len(train_ds) / batch

    for epoch in range(epochs):
        net.train()
        t0 = time.time()
        running = 0.0
        for i, (image, label) in enumerate(train_loader):
            if max_steps is not None and i >= max_steps:
                break
            image = image.to(device, dtype=torch.float32)
            label = label.to(device, dtype=torch.float32)
            pred = net(image)
            if isinstance(pred, tuple):
                pred = pred[0]
            loss = loss_fn(pred, label)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()

        net.eval()
        vloss = 0.0
        with torch.no_grad():
            for image, label in val_loader:
                image = image.to(device, dtype=torch.float32)
                label = label.to(device, dtype=torch.float32)
                pred = net(image)
                if isinstance(pred, tuple):
                    pred = pred[0]
                vloss += loss_fn(pred, label).item()
        vloss /= max(1, len(val_loader))

        sched.step()
        train_losses.append(running / max(1, (max_steps or len(train_loader))))
        val_losses.append(vloss)
        is_best = vloss < best_val
        if is_best:
            best_val = vloss
            torch.save(net.state_dict(), ckpt_path)
        print(f"[{model_name} seed{seed}] epoch {epoch+1}/{epochs} "
              f"train={train_losses[-1]:.4f} val={vloss:.4f} best={best_val:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    json.dump({"seed": seed, "model": model_name, "params_M": n_params,
               "train_loss": train_losses, "val_loss": val_losses, "best_val": best_val},
              open(log_path, "w"))
    print(f"DONE {model_name} seed{seed} best_val={best_val:.4f} ckpt={ckpt_path}", flush=True)
    return best_val


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ours", "attunet", "metaunet", "cmunext"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default="D:/wzh1/dataset/tooth")
    ap.add_argument("--out", default="D:/wzh1/unet_42-master/X1_multiseed")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--finetune_from", type=str, default=None)
    ap.add_argument("--no_augment", action="store_true")
    args = ap.parse_args()
    run(args.model, args.seed, args.data, args.out,
        epochs=args.epochs, batch=args.batch, lr=args.lr,
        workers=args.workers, max_steps=args.max_steps, finetune_from=args.finetune_from, no_augment=args.no_augment)
