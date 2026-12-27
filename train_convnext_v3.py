"""ConvNeXt V2 Tiny on APTOS 2019, using the repo's existing splits.

python train_convnext_v3.py --csv train.csv --images train_images
Run from the repository root on a GPU.
"""
import argparse, hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader, Dataset

MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
SIZE = 384
P = [f"prob_{i}" for i in range(5)]


def load(path):
    """Crop the black border, resize, then apply Ben Graham contrast enhancement."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    ys, xs = np.where(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 7)
    if len(ys):
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), SIZE / 30), -4, 128)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class DS(Dataset):
    def __init__(self, x, y, mean, std, train=False):
        self.x, self.y, self.train = x, y, train
        self.mean, self.std = np.float32(mean), np.float32(std)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i]
        if self.train:
            m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), np.random.uniform(-180, 180),
                                        np.random.uniform(0.9, 1.15))
            img = cv2.warpAffine(img, m, (SIZE, SIZE), borderValue=(128, 128, 128))
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            img = np.clip(img * np.random.uniform(0.9, 1.1), 0, 255)
        img = (np.ascontiguousarray(img, dtype=np.float32) / 255 - self.mean) / self.std
        return torch.from_numpy(img).permute(2, 0, 1), int(self.y[i])


def loss_fn(logits, y):
    """Cross-entropy plus a penalty that grows with the distance between grades."""
    ce = F.cross_entropy(logits, y, label_smoothing=0.05)
    grades = torch.arange(5, device=logits.device).float()
    expected = (logits.float().softmax(1) * grades).sum(1)
    return ce + 0.5 * F.smooth_l1_loss(expected, y.float())


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device)
        views = [x, x.flip(2), x.flip(3), x.flip(2, 3)]
        out.append(torch.stack([model(v).float().softmax(1) for v in views]).mean(0).cpu())
    return torch.cat(out).numpy()


def fit_weights(probs, y):
    """Per-class weights that maximise accuracy on out-of-fold predictions."""
    best = np.ones(5)
    for _ in range(5):
        for c in range(5):
            for v in np.linspace(0.5, 2, 61):
                w = best.copy()
                w[c] = v
                if accuracy_score(y, (probs * w).argmax(1)) > accuracy_score(y, (probs * best).argmax(1)):
                    best = w
    return best


def report(name, y, pred):
    print(f"{name}: acc={accuracy_score(y, pred):.4f} macroF1={f1_score(y, pred, average='macro'):.4f} "
          f"QWK={cohen_kappa_score(y, pred, weights='quadratic'):.4f} "
          f"recall per grade={np.round(recall_score(y, pred, average=None), 2)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="results/convnext_v3")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    images = np.stack([load(Path(args.images) / f"{i}.png") for i in df.id_code])
    idx = {c: i for i, c in enumerate(df.id_code)}
    md5 = {c: hashlib.md5(images[i].tobytes()).hexdigest() for c, i in idx.items()}

    split = lambda n: pd.read_csv(f"results/splits/{n}_split.csv")
    test = split("test")
    test_hashes = {md5[c] for c in test.id_code}
    dev = pd.concat([split("train"), split("val")], ignore_index=True)
    dev["hash"] = dev.id_code.map(md5)
    dev = dev[~dev.hash.isin(test_hashes)].drop_duplicates("hash").reset_index(drop=True)

    cfg = timm.get_pretrained_cfg(MODEL)

    def loader(frame, train=False):
        ds = DS(images[[idx[c] for c in frame.id_code]], frame.diagnosis.to_numpy(), cfg.mean, cfg.std, train)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=train, drop_last=train,
                          num_workers=2, pin_memory=True)

    test_loader = loader(test)
    oof = np.zeros((len(dev), 5))
    test_probs = np.zeros((len(test), 5))

    folds = StratifiedKFold(5, shuffle=True, random_state=42).split(dev, dev.diagnosis)
    for fold, (tr, va) in enumerate(folds):
        model = timm.create_model(MODEL, pretrained=True, num_classes=5, drop_path_rate=0.2).to(device)
        train_loader = loader(dev.iloc[tr], True)
        head = [p for n, p in model.named_parameters() if n.startswith("head")]
        body = [p for n, p in model.named_parameters() if not n.startswith("head")]
        opt = torch.optim.AdamW([{"params": body, "lr": 5e-5}, {"params": head, "lr": 5e-4}], weight_decay=0.05)
        steps = len(train_loader) * args.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[5e-5, 5e-4], total_steps=steps, pct_start=0.1)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        ema = ModelEmaV3(model, decay=0.999, use_warmup=True)

        for epoch in range(args.epochs):
            model.train()
            total = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                with torch.autocast(device, enabled=device == "cuda"):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                ema.update(model)
                total += loss.item()
            print(f"fold {fold} epoch {epoch + 1}: loss {total / len(train_loader):.4f}", flush=True)

        torch.save(ema.module.state_dict(), out / f"fold{fold}.pt")
        oof[va] = predict(ema.module, loader(dev.iloc[va]), device)
        test_probs += predict(ema.module, test_loader, device) / 5

    for frame, probs, name in [(dev, oof, "oof"), (test, test_probs, "test")]:
        res = frame[["id_code", "diagnosis"]].copy()
        res[P] = probs
        res.to_csv(out / f"{name}_probs.csv", index=False)

    w = fit_weights(oof, dev.diagnosis)
    np.save(out / "class_weights.npy", w)
    for name, y, probs in [("OOF", dev.diagnosis, oof), ("TEST", test.diagnosis, test_probs)]:
        report(f"{name} plain", y, probs.argmax(1))
        report(f"{name} weighted", y, (probs * w).argmax(1))


if __name__ == "__main__":
    main()
