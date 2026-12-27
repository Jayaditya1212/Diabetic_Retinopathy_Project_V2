"""APTOS 2019: ConvNeXt V2 5-fold ensemble, averaged with the existing B3 predictions.

Run from the repo root on a GPU:
  python train_convnext.py --csv <train.csv> --images <train_images>
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader, Dataset

MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
SIZE, BATCH, EPOCHS, SEED = 384, 16, 20, 42
DEVICE = "cuda"


def load(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    ys, xs = np.where(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 7)
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Fundus(Dataset):
    def __init__(self, x, y, train=False):
        self.x, self.y, self.train = x, y, train
        cfg = timm.get_pretrained_cfg(MODEL)
        self.mean = np.float32(cfg.mean)
        self.std = np.float32(cfg.std)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.train:
            m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), np.random.uniform(-180, 180),
                                        np.random.uniform(0.9, 1.1))
            img = cv2.warpAffine(img, m, (SIZE, SIZE))
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            img = np.clip(img * np.random.uniform(0.85, 1.15), 0, 255)
        img = (img.astype(np.float32) / 255 - self.mean) / self.std
        return torch.from_numpy(img.copy()).permute(2, 0, 1), int(self.y[i])


@torch.no_grad()
def predict(model, x, y):
    model.eval()
    out = []
    for b, _ in DataLoader(Fundus(x, y), batch_size=BATCH, num_workers=2):
        b = b.to(DEVICE)
        views = (b, b.flip(2), b.flip(3), b.flip(2, 3))
        out.append((sum(model(v).softmax(1) for v in views) / 4).cpu().numpy())
    return np.concatenate(out)


def train(x, y):
    model = timm.create_model(MODEL, pretrained=True, num_classes=5, drop_path_rate=0.2).to(DEVICE)
    loader = DataLoader(Fundus(x, y, True), batch_size=BATCH, shuffle=True,
                        drop_last=True, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-5, total_steps=EPOCHS * len(loader),
                                                pct_start=0.15)
    ema = ModelEmaV3(model, decay=0.998, use_warmup=True)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(DEVICE)
    for epoch in range(EPOCHS):
        model.train()
        for b, t in loader:
            b, t = b.to(DEVICE), t.to(DEVICE)
            opt.zero_grad()
            with torch.autocast(DEVICE):
                loss = loss_fn(model(b), t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
        print(f"  epoch {epoch + 1}/{EPOCHS} loss {loss.item():.3f}", flush=True)
    return ema.module


def report(name, y, p):
    pred = p.argmax(1)
    print(f"\n{name}: acc={accuracy_score(y, pred):.4f} "
          f"macroF1={f1_score(y, pred, average='macro'):.4f} "
          f"QWK={cohen_kappa_score(y, pred, weights='quadratic'):.4f}")
    print(classification_report(y, pred, digits=3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(args.csv)
    x = np.stack([load(Path(args.images) / f"{i}.png") for i in df.id_code])
    y = df.diagnosis.to_numpy()

    # same test split as before; drop duplicates, label conflicts and test leaks
    test_ids = pd.read_csv("results/splits/test_split.csv").id_code
    is_test = df.id_code.isin(test_ids).to_numpy()
    df["hash"] = [hashlib.md5(i.tobytes()).hexdigest() for i in x]
    ok = (df.groupby("hash").diagnosis.transform("nunique") == 1) & ~df.duplicated("hash")
    ok &= ~df.hash.isin(df.hash[is_test])
    dev = np.where(ok.to_numpy() & ~is_test)[0]
    test = np.where(is_test)[0]

    out = Path("results/convnext")
    out.mkdir(parents=True, exist_ok=True)
    oof = np.zeros((len(dev), 5))
    test_p = np.zeros((len(test), 5))
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, y[dev])
    for k, (tr, va) in enumerate(folds):
        print(f"Fold {k}", flush=True)
        model = train(x[dev[tr]], y[dev[tr]])
        oof[va] = predict(model, x[dev[va]], y[dev[va]])
        test_p += predict(model, x[test], y[test]) / 5
        torch.save(model.state_dict(), out / f"fold{k}.pt")
        print(f"  fold accuracy {(oof[va].argmax(1) == y[dev[va]]).mean():.4f}")

    cols = [f"prob_{i}" for i in range(5)]
    for name, idx, p in (("oof", dev, oof), ("test", test, test_p)):
        t = df.iloc[idx][["id_code", "diagnosis"]].copy()
        t[cols] = p
        t.to_csv(out / f"{name}_probs.csv", index=False)

    report("ConvNeXt CV", y[dev], oof)
    report("ConvNeXt test", y[test], test_p)

    b3 = pd.read_csv("results/efficientnet_b3/efficientnet_b3_test_predictions.csv")
    b3 = b3.set_index("id_code").loc[df.id_code.iloc[test], cols].to_numpy()
    report("ConvNeXt + B3 average (test)", y[test], (test_p + b3) / 2)


if __name__ == "__main__":
    main()
