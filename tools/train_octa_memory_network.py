import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image, ImageFile
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.5):
        super().__init__()
        self.gamma = gamma
        self.register_buffer(
            "alpha",
            torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None,
        )

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            loss = self.alpha.gather(0, targets.view(-1)) * loss
        return loss.mean()


class EyeDataset(Dataset):
    def __init__(self, dataframe, transform=None, return_patient=False):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.return_patient = return_patient

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["img_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["label"])
        if self.return_patient:
            return image, label, str(row["patient_id"])
        return image, label


class ClassMemoryHead(nn.Module):
    """Learnable class memory queried by the image embedding."""

    def __init__(self, in_features, num_classes, memory_slots=8, dropout=0.3):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.memory_slots = memory_slots

        self.proj = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, in_features),
        )
        self.base_classifier = nn.Linear(in_features, num_classes)
        self.memory = nn.Parameter(torch.randn(num_classes, memory_slots, in_features) * 0.02)
        self.memory_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, features, return_attention=False):
        query = F.normalize(self.proj(features), dim=1)
        memory = F.normalize(self.memory, dim=2)

        slot_scores = torch.einsum("bd,csd->bcs", query, memory) / math.sqrt(self.in_features)
        slot_attention = F.softmax(slot_scores, dim=2)
        class_context = torch.einsum("bcs,csd->bcd", slot_attention, memory)
        memory_logits = torch.einsum("bd,bcd->bc", query, class_context)

        logits = self.base_classifier(query) + self.memory_scale * memory_logits
        if return_attention:
            return logits, slot_attention
        return logits


class EfficientNetMemoryNet(nn.Module):
    def __init__(self, num_classes, memory_slots=8, pretrained=True):
        super().__init__()
        weights = None
        if pretrained:
            try:
                weights = models.EfficientNet_B0_Weights.DEFAULT
            except Exception:
                weights = None
        try:
            backbone = models.efficientnet_b0(weights=weights)
        except Exception as exc:
            print(f"Pretrained weights could not be loaded: {exc}")
            print("Continuing with randomly initialized EfficientNet-B0.")
            backbone = models.efficientnet_b0(weights=None)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_features = backbone.classifier[1].in_features
        self.head = ClassMemoryHead(in_features, num_classes, memory_slots=memory_slots)

    def forward(self, x, return_attention=False):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x, return_attention=return_attention)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def build_dataframe(octa_dir, excel_path, split_path, class_names):
    df = pd.read_excel(excel_path)
    df.columns = df.columns.str.strip()
    df["ID"] = df["ID"].astype(str)
    df = df[df["Disease"].isin(class_names)].reset_index(drop=True)

    label_map = {name: idx for idx, name in enumerate(class_names)}
    df["label"] = df["Disease"].map(label_map)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    records = []
    for _, row in df.iterrows():
        patient_dir = octa_dir / str(row["ID"])
        if not patient_dir.exists():
            continue
        for img_path in sorted(patient_dir.iterdir()):
            if img_path.suffix.lower() in exts:
                records.append(
                    {
                        "img_path": str(img_path),
                        "label": int(row["label"]),
                        "disease": row["Disease"],
                        "patient_id": str(row["ID"]),
                    }
                )

    img_df = pd.DataFrame(records)
    if img_df.empty:
        raise RuntimeError(f"No images found under {octa_dir}")

    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    train_df = img_df[img_df["patient_id"].isin(map(str, split["train"]))].reset_index(drop=True)
    val_df = img_df[img_df["patient_id"].isin(map(str, split["val"]))].reset_index(drop=True)
    test_df = img_df[img_df["patient_id"].isin(map(str, split["test"]))].reset_index(drop=True)
    return train_df, val_df, test_df


def make_transforms(img_size):
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size + 20, img_size + 20)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, amp=False):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    scaler = torch.cuda.amp.GradScaler(enabled=amp and is_train)

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(1) == labels).sum().item()
            total_count += batch_size

    return total_loss / total_count, total_correct / total_count


def predict(model, loader, device, num_classes):
    model.eval()
    probs = []
    labels = []
    patients = []
    with torch.no_grad():
        for images, batch_labels, batch_patients in loader:
            images = images.to(device, non_blocking=True)
            batch_probs = F.softmax(model(images), dim=1).cpu().numpy()
            probs.append(batch_probs)
            labels.extend(batch_labels.numpy().tolist())
            patients.extend(list(batch_patients))
    probs = np.concatenate(probs, axis=0)
    preds = probs.argmax(axis=1)

    patient_rows = []
    for patient_id in sorted(set(patients)):
        idxs = [i for i, pid in enumerate(patients) if pid == patient_id]
        mean_prob = probs[idxs].mean(axis=0)
        patient_rows.append((patient_id, int(labels[idxs[0]]), int(mean_prob.argmax()), mean_prob))

    patient_labels = [row[1] for row in patient_rows]
    patient_preds = [row[2] for row in patient_rows]
    return labels, preds.tolist(), patient_labels, patient_preds


def save_history(path, history):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def parse_args():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 with class-memory attention on OCTA data."
    )
    parser.add_argument("--octa-dir", type=Path, default=root / "data" / "OCTA")
    parser.add_argument("--excel-path", type=Path, default=root / "data" / "Textlabels.xlsx")
    parser.add_argument("--split-path", type=Path, default=root / "data" / "split_3sinif.json")
    parser.add_argument("--save-dir", type=Path, default=root / "outputs" / "octa_memory_effb0_3class")
    parser.add_argument("--classes", nargs="+", default=["NORMAL", "DR", "AMD"])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument("--memory-slots", type=int, default=8)
    parser.add_argument("--focal-gamma", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_df, val_df, test_df = build_dataframe(
        args.octa_dir, args.excel_path, args.split_path, args.classes
    )
    print(f"Train images: {len(train_df)} | patients: {train_df['patient_id'].nunique()}")
    print(f"Val images  : {len(val_df)} | patients: {val_df['patient_id'].nunique()}")
    print(f"Test images : {len(test_df)} | patients: {test_df['patient_id'].nunique()}")
    print("Train class distribution:")
    print(train_df["disease"].value_counts().to_string())

    train_transform, eval_transform = make_transforms(args.img_size)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        EyeDataset(train_df, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        EyeDataset(val_df, eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        EyeDataset(test_df, eval_transform, return_patient=True),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    label_counts = train_df["label"].value_counts().sort_index().reindex(
        range(len(args.classes)), fill_value=0
    )
    class_weights = len(train_df) / (len(args.classes) * np.maximum(label_counts.values, 1))
    print("Class weights:", dict(zip(args.classes, np.round(class_weights, 4))))

    model = EfficientNetMemoryNet(
        num_classes=len(args.classes),
        memory_slots=args.memory_slots,
        pretrained=not args.no_pretrained,
    ).to(device)

    criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma)
    backbone_params = [
        p for name, p in model.named_parameters() if not name.startswith("head.")
    ]
    head_params = [p for name, p in model.named_parameters() if name.startswith("head.")]
    optimizer = optim.AdamW(
        [
            {"params": backbone_params, "lr": args.max_lr / 20.0},
            {"params": head_params, "lr": args.max_lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.max_lr / 20.0, args.max_lr],
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=0.2,
        anneal_strategy="cos",
    )

    best_val_loss = float("inf")
    patience_counter = 0
    checkpoint_path = args.save_dir / "efficientnet_b0_memory_best.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, scheduler, amp=args.amp
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, amp=args.amp)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
        }
        history.append(row)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": args.classes,
                    "args": vars(args),
                    "best_val_loss": best_val_loss,
                },
                checkpoint_path,
            )
            status = "saved"
        else:
            patience_counter += 1
            status = f"patience {patience_counter}/{args.patience}"

        print(
            f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc*100:.2f}% "
            f"| val loss {val_loss:.4f} acc {val_acc*100:.2f}% | {status}"
        )

        if patience_counter >= args.patience:
            print("Early stopping.")
            break

    save_history(args.save_dir / "history.csv", history)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    img_labels, img_preds, patient_labels, patient_preds = predict(
        model, test_loader, device, len(args.classes)
    )

    image_report = classification_report(
        img_labels, img_preds, target_names=args.classes, digits=4
    )
    patient_report = classification_report(
        patient_labels, patient_preds, target_names=args.classes, digits=4
    )
    cm = confusion_matrix(patient_labels, patient_preds)

    report_path = args.save_dir / "test_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("IMAGE-LEVEL REPORT\n")
        f.write(image_report)
        f.write("\n\nPATIENT-LEVEL REPORT\n")
        f.write(patient_report)
        f.write("\n\nPATIENT-LEVEL CONFUSION MATRIX\n")
        f.write(np.array2string(cm))

    print("\nIMAGE-LEVEL REPORT")
    print(image_report)
    print("\nPATIENT-LEVEL REPORT")
    print(patient_report)
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved report    : {report_path}")


if __name__ == "__main__":
    main()
