import json
import os
import time
from pathlib import Path
from typing import List

# plotting
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from scipy.stats import pearsonr

# metrics
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms

# optional timm
try:
    import timm

    TIMM_AVAILABLE = True
except Exception:
    TIMM_AVAILABLE = False


# ==========================
# Config
# ==========================
class CFG:
    DATA_ROOT = Path("Dataset")  # change if needed
    IMAGES_DIR = DATA_ROOT / "images"
    ANNS_DIR = DATA_ROOT / "annotations"
    IMG_SIZE = 128
    BATCH_SIZE = 24
    NUM_WORKERS = 4
    LR = 1e-4
    EPOCHS = 25
    SEED = 42
    SAVE_DIR = Path("outputs")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PRINT_FREQ = 50


os.makedirs(CFG.SAVE_DIR, exist_ok=True)

# deterministic
torch.manual_seed(CFG.SEED)
np.random.seed(CFG.SEED)

# ==========================
# 2. Utilities: metrics & losses
# ==========================


def concordance_ccc_np(g, p):
    g = np.asarray(g)
    p = np.asarray(p)
    mean_g = g.mean()
    mean_p = p.mean()
    var_g = g.var()
    var_p = p.var()
    cov = ((g - mean_g) * (p - mean_p)).mean()
    ccc = (2 * cov) / (var_g + var_p + (mean_g - mean_p) ** 2 + 1e-8)
    return float(ccc)


def ccc_loss_torch(
    preds: torch.Tensor, targets: torch.Tensor, mask: torch.BoolTensor = None
):
    # preds, targets: (B,)
    if mask is not None:
        preds = preds[mask]
        targets = targets[mask]
    if preds.numel() == 0:
        return preds.new_tensor(0.0)
    vx = preds - preds.mean()
    vy = targets - targets.mean()
    cov = (vx * vy).mean()
    ccc = (
        2.0
        * cov
        / (
            vx.var(unbiased=False)
            + vy.var(unbiased=False)
            + (preds.mean() - targets.mean()) ** 2
            + 1e-8
        )
    )
    return 1.0 - ccc


def sagr_np(preds, targets, mask=None):
    preds = np.array(preds)
    targets = np.array(targets)
    if mask is not None:
        m = np.array(mask)
        preds = preds[m]
        targets = targets[m]
    return float((np.sign(preds) == np.sign(targets)).mean())


def rmse_np(preds, targets, mask=None):
    preds = np.array(preds)
    targets = np.array(targets)
    if mask is not None:
        m = np.array(mask)
        preds = preds[m]
        targets = targets[m]
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


# Krippendorff's alpha simple two-rater nominal version
def krippendorff_alpha_two_raters(r1, r2):
    n = len(r1)
    assert n == len(r2)
    categories = list(set(r1) | set(r2))
    idx = {c: i for i, c in enumerate(categories)}
    O = np.zeros((len(categories), len(categories)))
    for a, b in zip(r1, r2):
        O[idx[a], idx[b]] += 1
    Do = 0.0
    for i in range(len(categories)):
        for j in range(len(categories)):
            if i != j:
                Do += O[i, j]
    Do = Do / n
    marg = O.sum(axis=1)
    De = 0.0
    for i in range(len(categories)):
        for j in range(len(categories)):
            if i != j:
                De += marg[i] * marg[j]
    De = De / (n * n)
    if De == 0:
        return 1.0
    return float(1.0 - Do / De)


# ==========================
# 3. Dataset
# ==========================
class AffectDataset(Dataset):
    def __init__(self, images_dir: Path, anns_dir: Path, transform=None):
        self.images_dir = Path(images_dir)
        self.anns_dir = Path(anns_dir)
        self.transform = transform
        # collect images
        self.image_paths = sorted(
            list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png"))
        )
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {self.images_dir}")
        # verify annotations exist (filter out any missing)
        valid = []
        for p in self.image_paths:
            base = p.stem
            files = [
                self.anns_dir / f"{base}_aro.npy",
                self.anns_dir / f"{base}_val.npy",
                self.anns_dir / f"{base}_exp.npy",
                self.anns_dir / f"{base}_lnd.npy",
            ]
            if all(f.exists() for f in files):
                valid.append(p)
        self.image_paths = valid
        print(f"✅ Found {len(self.image_paths)} valid samples")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        p = self.image_paths[idx]
        img = Image.open(p).convert("RGB")
        if self.transform:
            img = self.transform(img)
        base = p.stem
        aro = np.load(self.anns_dir / f"{base}_aro.npy", allow_pickle=True)
        val = np.load(self.anns_dir / f"{base}_val.npy", allow_pickle=True)
        exp = np.load(self.anns_dir / f"{base}_exp.npy", allow_pickle=True)
        lnd = np.load(self.anns_dir / f"{base}_lnd.npy", allow_pickle=True)
        # convert scalars possibly stored as strings
        try:
            aro = float(aro.item())
        except Exception:
            aro = float(aro)
        try:
            val = float(val.item())
        except Exception:
            val = float(val)
        try:
            exp = int(exp.item())
        except Exception:
            exp = int(exp)
        lnd = lnd.astype(np.float32)
        if lnd.size == 136:
            lnd = lnd.reshape(68, 2)
        return {
            "image": img,
            "exp": exp,
            "val": val,
            "aro": aro,
            "landmarks": lnd,
            "id": base,
        }


# transforms
train_transform = transforms.Compose(
    [
        transforms.RandomResizedCrop(CFG.IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(0.15, 0.15, 0.1, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

val_transform = transforms.Compose(
    [
        transforms.Resize((CFG.IMG_SIZE, CFG.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# ==========================
# 4. Model (MultiTask)
# ==========================
class MultiTaskModel(nn.Module):
    def __init__(
        self,
        backbone_name="resnet50",
        pretrained=True,
        num_classes=8,
        embedding_size=512,
    ):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        # ResNets
        if self.backbone_name in ["resnet18", "resnet34", "resnet50", "resnet101"]:
            fn = getattr(models, self.backbone_name)
            res = fn(pretrained=pretrained)
            in_feat = res.fc.in_features
            modules = list(res.children())[:-2]
            self.feature_extractor = nn.Sequential(*modules)
            self.pool = nn.AdaptiveAvgPool2d(1)
            feat_dim = in_feat
        elif self.backbone_name.startswith("efficientnet"):
            if TIMM_AVAILABLE:
                net = timm.create_model(
                    self.backbone_name, pretrained=pretrained, num_classes=0
                )
                feat_dim = net.num_features if hasattr(net, "num_features") else 1280
                self.feature_extractor = net
                self.pool = nn.AdaptiveAvgPool2d(1)
            else:
                eff = getattr(models, self.backbone_name)
                feat_dim = eff.classifier[1].in_features
                self.feature_extractor = eff.features
                self.pool = nn.AdaptiveAvgPool2d(1)
        elif self.backbone_name == "mobilenet_v2":
            mob = models.mobilenet_v2(pretrained=pretrained)
            feat_dim = mob.classifier[1].in_features
            self.feature_extractor = mob.features
            self.pool = nn.AdaptiveAvgPool2d(1)
        elif self.backbone_name == "densenet121":
            den = models.densenet121(pretrained=pretrained)
            feat_dim = den.classifier.in_features
            self.feature_extractor = den.features
            self.pool = nn.AdaptiveAvgPool2d(1)
        else:
            if TIMM_AVAILABLE:
                net = timm.create_model(
                    self.backbone_name, pretrained=pretrained, num_classes=0
                )
                feat_dim = net.num_features if hasattr(net, "num_features") else 512
                self.feature_extractor = net
                self.pool = nn.AdaptiveAvgPool2d(1)
            else:
                raise RuntimeError(
                    "Backbone not supported; install timm or use a torchvision backbone."
                )

        self.fc_common = nn.Sequential(
            nn.Linear(feat_dim, embedding_size), nn.ReLU(), nn.Dropout(0.3)
        )
        self.classifier = nn.Linear(embedding_size, num_classes)
        self.regressor = nn.Linear(embedding_size, 2)

    def forward(self, x):
        if isinstance(self.feature_extractor, nn.Sequential):
            feats = self.feature_extractor(x)
            pooled = self.pool(feats).flatten(1)
        else:
            try:
                feats = self.feature_extractor.forward_features(x)
                pooled = self.pool(feats).flatten(1)
            except Exception:
                pooled = self.feature_extractor(x)
                if pooled.dim() > 2:
                    pooled = pooled.view(pooled.size(0), -1)
        common = self.fc_common(pooled)
        logits = self.classifier(common)
        reg = self.regressor(common)
        return logits, reg


# ==========================
# 5. Training & Evaluation
# ==========================


def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch])
    exps = torch.tensor([b["exp"] for b in batch], dtype=torch.long)
    vals = torch.tensor([b["val"] for b in batch], dtype=torch.float32)
    aros = torch.tensor([b["aro"] for b in batch], dtype=torch.float32)
    lnds = torch.stack(
        [torch.tensor(b["landmarks"], dtype=torch.float32) for b in batch]
    )
    ids = [b["id"] for b in batch]
    return images, exps, vals, aros, lnds, ids


def train_one_epoch(model, loader, optimizer, device, epoch, max_grad_norm=1.0):
    model.train()
    running_loss = 0.0
    for i, (images, exps, vals, aros, lnds, ids) in enumerate(loader):
        images = images.to(device)
        exps = exps.to(device)
        vals = vals.to(device)
        aros = aros.to(device)
        optimizer.zero_grad()
        logits, reg = model(images)
        cls_loss = F.cross_entropy(logits, exps)
        # regression masks
        val_mask = vals != -2.0
        aro_mask = aros != -2.0
        pred_val = reg[:, 0]
        pred_aro = reg[:, 1]
        mse_val = (
            F.mse_loss(pred_val[val_mask], vals[val_mask])
            if val_mask.any()
            else torch.tensor(0.0, device=device)
        )
        mse_aro = (
            F.mse_loss(pred_aro[aro_mask], aros[aro_mask])
            if aro_mask.any()
            else torch.tensor(0.0, device=device)
        )
        ccc_val = ccc_loss_torch(pred_val, vals, mask=val_mask)
        ccc_aro = ccc_loss_torch(pred_aro, aros, mask=aro_mask)
        reg_loss = 0.5 * (mse_val + mse_aro) + 0.5 * (ccc_val + ccc_aro)
        total_loss = cls_loss + reg_loss
        total_loss.backward()
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        running_loss += total_loss.item() * images.size(0)
        if (i + 1) % CFG.PRINT_FREQ == 0:
            print(
                f"Epoch {epoch} Step {i + 1}/{len(loader)} Loss: {running_loss / ((i + 1) * CFG.BATCH_SIZE):.4f}"
            )
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    all_val_gt = []
    all_aro_gt = []
    all_val_pred = []
    all_aro_pred = []
    ids = []
    for images, exps, vals, aros, lnds, bid in loader:
        images = images.to(device)
        logits, reg = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1).tolist()
        all_preds.extend(preds)
        all_probs.extend(probs.tolist())
        all_labels.extend(exps.numpy().tolist())
        all_val_gt.extend(vals.numpy().tolist())
        all_aro_gt.extend(aros.numpy().tolist())
        all_val_pred.extend(reg[:, 0].cpu().numpy().tolist())
        all_aro_pred.extend(reg[:, 1].cpu().numpy().tolist())
        ids.extend(bid)

    # classification metrics
    acc = accuracy_score(all_labels, all_preds)
    f1m = f1_score(all_labels, all_preds, average="macro")
    kappa = cohen_kappa_score(all_labels, all_preds)
    kr_alpha = krippendorff_alpha_two_raters(all_labels, all_preds)
    # roc & pr auc (ovr)
    try:
        y_true_bin = np.zeros((len(all_labels), 8))
        for i, l in enumerate(all_labels):
            y_true_bin[i, l] = 1
        y_scores = np.array(all_probs)
        aucs = []
        pr_aucs = []
        for c in range(8):
            try:
                aucs.append(roc_auc_score(y_true_bin[:, c], y_scores[:, c]))
                prec, rec, _ = precision_recall_curve(y_true_bin[:, c], y_scores[:, c])
                pr_aucs.append(auc(rec, prec))
            except Exception:
                aucs.append(np.nan)
                pr_aucs.append(np.nan)
        roc_auc = np.nanmean(aucs)
        pr_auc = np.nanmean(pr_aucs)
    except Exception:
        roc_auc = np.nan
        pr_auc = np.nan

    # regression metrics
    val_gt = np.array(all_val_gt)
    val_pred = np.array(all_val_pred)
    val_mask = val_gt != -2.0
    aro_gt = np.array(all_aro_gt)
    aro_pred = np.array(all_aro_pred)
    aro_mask = aro_gt != -2.0

    val_rmse = rmse_np(val_pred, val_gt, mask=val_mask)
    aro_rmse = rmse_np(aro_pred, aro_gt, mask=aro_mask)
    val_corr = (
        pearsonr(val_pred[val_mask], val_gt[val_mask])[0] if val_mask.any() else np.nan
    )
    aro_corr = (
        pearsonr(aro_pred[aro_mask], aro_gt[aro_mask])[0] if aro_mask.any() else np.nan
    )
    val_sagr = sagr_np(val_pred, val_gt, mask=val_mask)
    aro_sagr = sagr_np(aro_pred, aro_gt, mask=aro_mask)
    val_ccc = (
        concordance_ccc_np(val_gt[val_mask], val_pred[val_mask])
        if val_mask.any()
        else np.nan
    )
    aro_ccc = (
        concordance_ccc_np(aro_gt[aro_mask], aro_pred[aro_mask])
        if aro_mask.any()
        else np.nan
    )

    metrics = {
        "acc": acc,
        "f1_macro": f1m,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "kappa": kappa,
        "krippendorff_alpha": kr_alpha,
        "val_rmse": val_rmse,
        "aro_rmse": aro_rmse,
        "val_corr": val_corr,
        "aro_corr": aro_corr,
        "val_sagr": val_sagr,
        "aro_sagr": aro_sagr,
        "val_ccc": val_ccc,
        "aro_ccc": aro_ccc,
    }

    return metrics, {
        "labels": all_labels,
        "preds": all_preds,
        "probs": all_probs,
        "val_gt": all_val_gt,
        "val_pred": all_val_pred,
        "aro_gt": all_aro_gt,
        "aro_pred": all_aro_pred,
        "ids": ids,
    }


# ==========================
# 6. Experiment runner
# ==========================


def run_experiment(
    backbone="resnet50", epochs=CFG.EPOCHS, batch_size=CFG.BATCH_SIZE, save_prefix=None
):
    print(f"\n{'=' * 60}")
    print(f"🚀 Starting experiment: {backbone}")
    print(f"{'=' * 60}")

    # Check if results already exist
    result_path = CFG.SAVE_DIR / f"{backbone}_results.json"
    model_path = CFG.SAVE_DIR / f"best_{backbone}.pth"

    if result_path.exists() and model_path.exists():
        print(f"⚡ Found existing results for {backbone}. Loading cached results...")
        try:
            with open(result_path, "r") as f:
                existing_results = json.load(f)
            print(f"✅ Loaded existing results for {backbone}")
            print("Test metrics summary:")
            test_metrics = existing_results.get("test_metrics", {})
            for k, v in test_metrics.items():
                print(f"  {k}: {v:.4f}")
            return result_path, model_path, existing_results.get("test_predstore", {})
        except Exception as e:
            print(f"⚠️  Error loading existing results: {e}")
            print("Proceeding with new training...")

    ds = AffectDataset(CFG.IMAGES_DIR, CFG.ANNS_DIR, transform=val_transform)
    n = len(ds)
    test_size = int(0.15 * n)
    val_size = test_size
    train_size = n - val_size - test_size

    print(f"📊 Dataset split: Train={train_size}, Val={val_size}, Test={test_size}")

    train_ds, val_ds, test_ds = random_split(
        ds,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(CFG.SEED),
    )
    # apply transforms
    train_ds.dataset.transform = train_transform
    val_ds.dataset.transform = val_transform
    test_ds.dataset.transform = val_transform

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=CFG.NUM_WORKERS,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS,
        collate_fn=collate_fn,
    )

    device = CFG.DEVICE
    print(f"🔧 Using device: {device}")

    model = MultiTaskModel(backbone_name=backbone, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=1e-4)

    history = {"train_loss": [], "val_metrics": []}
    best_comp = -1e9
    best_path = None

    print(f"🏋️  Starting training for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_metrics, _ = evaluate(model, val_loader, device)
        history["train_loss"].append(train_loss)
        history["val_metrics"].append(val_metrics)
        mean_ccc = np.nanmean([val_metrics["val_ccc"], val_metrics["aro_ccc"]])
        comp = val_metrics["acc"] + (mean_ccc if not np.isnan(mean_ccc) else 0.0)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:2d} | Loss: {train_loss:.4f} | Acc: {val_metrics['acc']:.4f} | "
            f"F1: {val_metrics['f1_macro']:.4f} | Val_CCC: {val_metrics['val_ccc']:.4f} | "
            f"Aro_CCC: {val_metrics['aro_ccc']:.4f} | Time: {elapsed:.1f}s"
        )

        if comp > best_comp:
            best_comp = comp
            best_path = CFG.SAVE_DIR / f"best_{backbone}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "metrics": val_metrics,
                },
                best_path,
            )
            print(f"💾 Saved best model (score: {best_comp:.4f})")

    # FIXED: evaluate on test set using best model
    print("\n🔍 Loading best model for final test evaluation...")
    checkpoint = torch.load(
        best_path, map_location=device, weights_only=False
    )  # FIXED LINE
    model.load_state_dict(checkpoint["model_state"])
    test_metrics, test_predstore = evaluate(model, test_loader, device)

    # Save predictions
    preds_out_path = CFG.SAVE_DIR / f"{backbone}_preds.json"
    with open(preds_out_path, "w") as f:
        json.dump(test_predstore, f)

    print("\n📈 Test metrics:")
    print("-" * 50)
    for k, v in test_metrics.items():
        print(f"{k:20s}: {v:.4f}")

    # save history + test metrics
    out = {
        "backbone": backbone,
        "history": history,
        "val_metrics": history["val_metrics"][-1] if history["val_metrics"] else {},
        "test_metrics": test_metrics,
        "test_predstore": test_predstore,  # Include for caching
    }
    out_path = CFG.SAVE_DIR / f"{backbone}_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"💾 Saved results to {out_path}")

    # create plots
    fig_path = CFG.SAVE_DIR / f"{backbone}_training_plots.png"
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="train_loss", linewidth=2)
    plt.title(f"Training Loss - {backbone}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    if history["val_metrics"]:
        accs = [m["acc"] for m in history["val_metrics"]]
        f1s = [m["f1_macro"] for m in history["val_metrics"]]
        plt.plot(accs, label="Validation Accuracy", linewidth=2)
        plt.plot(f1s, label="Validation F1-Macro", linewidth=2)
        plt.title(f"Validation Metrics - {backbone}")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Saved training plots to {fig_path}")

    return out_path, best_path, test_predstore


# ==========================
# 7. Report generation (PDF)
# ==========================


def generate_report(
    result_json_paths: List[Path], report_pdf_path: Path, include_examples=8
):
    """
    Generate a PDF report including metrics, training curves,
    confusion matrix, and qualitative examples.
    """
    print("\n📄 Generating comprehensive report...")
    pdf = PdfPages(report_pdf_path)

    # Cover page
    fig = plt.figure(figsize=(8.5, 11))
    plt.axis("off")
    plt.text(
        0.5,
        0.8,
        "Assignment: Facial Affect Recognition (Multi-task)",
        ha="center",
        fontsize=20,
        fontweight="bold",
    )
    plt.text(0.5, 0.7, "Author: 22i-1979_abdulreman-B-DS", ha="center", fontsize=14)
    plt.text(0.5, 0.65, "Model(s) and Results", ha="center", fontsize=14)
    plt.text(
        0.5,
        0.55,
        f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        ha="center",
        fontsize=10,
        style="italic",
    )

    # Add summary box
    plt.text(0.5, 0.4, "Summary", ha="center", fontsize=16, fontweight="bold")
    summary_text = f"""
    This report presents the results of facial affect recognition experiments
    using multiple CNN architectures. The task involves:
    
    • Expression Classification (8 classes)
    • Valence Regression (-1 to +1)
    • Arousal Regression (-1 to +1)
    
    Models evaluated: {len(result_json_paths)} architectures
    """
    plt.text(
        0.5,
        0.25,
        summary_text,
        ha="center",
        fontsize=11,
        va="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7),
    )

    pdf.savefig(fig)
    plt.close()

    # Summary comparison page
    fig = plt.figure(figsize=(8.5, 11))
    plt.axis("off")
    plt.text(
        0.5,
        0.95,
        "Model Comparison Summary",
        ha="center",
        fontsize=18,
        fontweight="bold",
    )

    # Load all results for comparison
    all_results = []
    for rpath in result_json_paths:
        with open(rpath, "r") as f:
            res = json.load(f)
        all_results.append(res)

    # Create comparison table
    comparison_text = "Model\t\tAccuracy\tF1-Macro\tVal_CCC\tAro_CCC\n"
    comparison_text += "-" * 60 + "\n"

    for res in all_results:
        backbone = res["backbone"]
        testm = res.get("test_metrics", {})
        comparison_text += f"{backbone:12s}\t{testm.get('acc', 0):.4f}\t\t"
        comparison_text += f"{testm.get('f1_macro', 0):.4f}\t\t"
        comparison_text += f"{testm.get('val_ccc', 0):.4f}\t\t"
        comparison_text += f"{testm.get('aro_ccc', 0):.4f}\n"

    plt.text(
        0.05,
        0.85,
        comparison_text,
        va="top",
        family="monospace",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8),
    )

    pdf.savefig(fig)
    plt.close()

    for rpath in result_json_paths:
        with open(rpath, "r") as f:
            res = json.load(f)
        backbone = res["backbone"]
        valm = res.get("val_metrics", {})
        testm = res.get("test_metrics", {})
        hist = res.get("history", {})

        print(f"  📋 Processing {backbone}...")

        # === Metrics page ===
        fig = plt.figure(figsize=(8.5, 11))
        plt.axis("off")

        # Title
        plt.text(
            0.5,
            0.95,
            f"Model: {backbone.upper()}",
            ha="center",
            fontsize=16,
            fontweight="bold",
        )

        # Validation metrics
        val_text = "VALIDATION METRICS (Last Epoch):\n" + "=" * 50 + "\n"
        for k, v in valm.items():
            if isinstance(v, (int, float)):
                val_text += f"{k:20s}: {v:.4f}\n"
            else:
                val_text += f"{k:20s}: {str(v)}\n"

        plt.text(
            0.02,
            0.85,
            val_text,
            va="top",
            family="monospace",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7),
        )

        # Test metrics
        test_text = "TEST METRICS (Final Results):\n" + "=" * 50 + "\n"
        for k, v in testm.items():
            if isinstance(v, (int, float)):
                test_text += f"{k:20s}: {v:.4f}\n"
            else:
                test_text += f"{k:20s}: {str(v)}\n"

        plt.text(
            0.02,
            0.45,
            test_text,
            va="top",
            family="monospace",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7),
        )

        pdf.savefig(fig)
        plt.close()

        # === Training curves ===
        if hist.get("train_loss") and hist.get("val_metrics"):
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(
                f"Training Progress - {backbone}", fontsize=16, fontweight="bold"
            )

            # Loss curve
            axes[0, 0].plot(hist["train_loss"], linewidth=2, color="blue")
            axes[0, 0].set_title("Training Loss")
            axes[0, 0].set_xlabel("Epoch")
            axes[0, 0].set_ylabel("Loss")
            axes[0, 0].grid(True, alpha=0.3)

            # Accuracy curve
            accs = [m["acc"] for m in hist["val_metrics"]]
            axes[0, 1].plot(accs, linewidth=2, color="green")
            axes[0, 1].set_title("Validation Accuracy")
            axes[0, 1].set_xlabel("Epoch")
            axes[0, 1].set_ylabel("Accuracy")
            axes[0, 1].grid(True, alpha=0.3)

            # CCC curves
            val_cccs = [m.get("val_ccc", 0) for m in hist["val_metrics"]]
            aro_cccs = [m.get("aro_ccc", 0) for m in hist["val_metrics"]]
            axes[1, 0].plot(val_cccs, linewidth=2, color="red", label="Valence CCC")
            axes[1, 0].plot(aro_cccs, linewidth=2, color="orange", label="Arousal CCC")
            axes[1, 0].set_title("Concordance Correlation Coefficients")
            axes[1, 0].set_xlabel("Epoch")
            axes[1, 0].set_ylabel("CCC")
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

            # F1 score
            f1s = [m.get("f1_macro", 0) for m in hist["val_metrics"]]
            axes[1, 1].plot(f1s, linewidth=2, color="purple")
            axes[1, 1].set_title("Validation F1-Macro")
            axes[1, 1].set_xlabel("Epoch")
            axes[1, 1].set_ylabel("F1-Macro")
            axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close()

        # === Confusion Matrix ===
        preds_path = CFG.SAVE_DIR / f"{backbone}_preds.json"
        if preds_path.exists():
            with open(preds_path, "r") as f:
                predstore = json.load(f)
            y_true = predstore["labels"]
            y_pred = predstore["preds"]

            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(10, 8))
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
            plt.title(f"Confusion Matrix - {backbone}", fontsize=14, fontweight="bold")
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close()

            # === Regression scatter plots ===
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            fig.suptitle(
                f"Regression Results - {backbone}", fontsize=14, fontweight="bold"
            )

            # Valence
            val_gt = np.array(predstore["val_gt"])
            val_pred = np.array(predstore["val_pred"])
            val_mask = val_gt != -2.0

            if val_mask.any():
                axes[0].scatter(val_gt[val_mask], val_pred[val_mask], alpha=0.6, s=20)
                axes[0].plot([-1, 1], [-1, 1], "r--", linewidth=2)
                axes[0].set_xlabel("Ground Truth Valence")
                axes[0].set_ylabel("Predicted Valence")
                axes[0].set_title(f"Valence (CCC: {testm.get('val_ccc', 0):.3f})")
                axes[0].grid(True, alpha=0.3)
                axes[0].set_xlim(-1.1, 1.1)
                axes[0].set_ylim(-1.1, 1.1)

            # Arousal
            aro_gt = np.array(predstore["aro_gt"])
            aro_pred = np.array(predstore["aro_pred"])
            aro_mask = aro_gt != -2.0

            if aro_mask.any():
                axes[1].scatter(aro_gt[aro_mask], aro_pred[aro_mask], alpha=0.6, s=20)
                axes[1].plot([-1, 1], [-1, 1], "r--", linewidth=2)
                axes[1].set_xlabel("Ground Truth Arousal")
                axes[1].set_ylabel("Predicted Arousal")
                axes[1].set_title(f"Arousal (CCC: {testm.get('aro_ccc', 0):.3f})")
                axes[1].grid(True, alpha=0.3)
                axes[1].set_xlim(-1.1, 1.1)
                axes[1].set_ylim(-1.1, 1.1)

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close()

            # === Example Images ===
            ids = predstore["ids"]
            correct_idx = [
                i for i, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt == yp
            ]
            wrong_idx = [
                i for i, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt != yp
            ]

            def show_examples(idxs, title, max_examples=8):
                if not idxs:
                    return

                n_examples = min(len(idxs), max_examples)
                cols = 4
                rows = (n_examples + cols - 1) // cols

                fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
                if rows == 1:
                    axes = axes.reshape(1, -1)
                axes = axes.flatten()

                for idx, i in enumerate(idxs[:n_examples]):
                    ax = axes[idx]
                    # Try different image extensions
                    img_path = None
                    for ext in [".jpg", ".png", ".jpeg"]:
                        potential_path = CFG.IMAGES_DIR / f"{ids[i]}{ext}"
                        if potential_path.exists():
                            img_path = potential_path
                            break

                    if img_path and img_path.exists():
                        try:
                            img = Image.open(img_path).convert("RGB")
                            ax.imshow(img)
                            ax.set_title(
                                f"GT:{y_true[i]} Pred:{y_pred[i]}\nVal:{val_gt[i]:.2f} Aro:{aro_gt[i]:.2f}"
                            )
                        except Exception:
                            ax.text(
                                0.5,
                                0.5,
                                f"Error loading\n{ids[i]}",
                                ha="center",
                                va="center",
                                transform=ax.transAxes,
                            )
                    else:
                        ax.text(
                            0.5,
                            0.5,
                            f"Image not found\n{ids[i]}",
                            ha="center",
                            va="center",
                            transform=ax.transAxes,
                        )

                    ax.axis("off")

                # Hide unused subplots
                for idx in range(n_examples, len(axes)):
                    axes[idx].axis("off")

                plt.suptitle(f"{title} - {backbone}", fontsize=14, fontweight="bold")
                plt.tight_layout()
                pdf.savefig(fig)
                plt.close()

            if correct_idx:
                show_examples(correct_idx, "Correct Predictions")
            if wrong_idx:
                show_examples(wrong_idx, "Incorrect Predictions")

    pdf.close()
    print(f"✅ Report saved to {report_pdf_path}")


# ==========================
# 8. Main execution
# ==========================
def main():
    """
    Main function to run experiments and generate report
    """
    print("🎯 Facial Affect Recognition - Multi-task Learning")
    print("=" * 60)

    # Define models to test
    models_to_test = ["resnet18", "mobilenet_v2"]
    # You can add more models: ["resnet50", "densenet121", "efficientnet_b0"]

    results_paths = []

    for model_name in models_to_test:
        try:
            print(f"\n🔄 Processing {model_name}...")
            result_path, model_path, _ = run_experiment(
                backbone=model_name,
                epochs=10,  # Reduced for quick testing
                batch_size=CFG.BATCH_SIZE,
            )
            results_paths.append(result_path)
            print(f"✅ Completed {model_name}")

        except Exception as e:
            print(f"❌ Error with {model_name}: {str(e)}")
            continue

    # Generate comprehensive report
    if results_paths:
        report_path = CFG.SAVE_DIR / "22i-1979_abdulreman-B-DS_A1-CS452.pdf"
        try:
            generate_report(results_paths, report_path)
            print("\n🎉 All experiments completed!")
            print(f"📄 Final report: {report_path}")
        except Exception as e:
            print(f"⚠️  Error generating report: {str(e)}")
    else:
        print("❌ No successful experiments to report")


# ==========================
# 9. How to use / example
# ==========================
if __name__ == "__main__":
    # Run the main function
    main()

    # Alternative: Run individual experiments
    # res1, _, _ = run_experiment(backbone="resnet18", epochs=10, batch_size=24)
    # res2, _, _ = run_experiment(backbone="mobilenet_v2", epochs=10, batch_size=24)
    # report_pdf = CFG.SAVE_DIR / "22i-1979_abdulreman-B-DS_A1-CS452.pdf"
    # generate_report([res1, res2], report_pdf)
