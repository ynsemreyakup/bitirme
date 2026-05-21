from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image, ImageFile
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer(
            "alpha",
            torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None,
        )

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            loss = alpha.gather(0, targets.view(-1)) * loss
        if self.reduction == "sum":
            return loss.sum()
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


class BalancedPairDataset(Dataset):
    """Class-balanced online pair sampler for Siamese contrastive training."""

    def __init__(self, dataframe, transform=None, pairs_per_epoch=16000, positive_prob=0.5):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.pairs_per_epoch = pairs_per_epoch
        self.positive_prob = positive_prob
        self.labels = sorted(self.df["label"].unique().tolist())
        self.indices_by_label = {
            label: self.df.index[self.df["label"] == label].tolist() for label in self.labels
        }
        self.indices_by_label_patient = {}
        for label in self.labels:
            label_df = self.df[self.df["label"] == label]
            by_patient = {}
            for patient_id, patient_df in label_df.groupby("patient_id"):
                by_patient[str(patient_id)] = patient_df.index.tolist()
            self.indices_by_label_patient[label] = by_patient

    def __len__(self):
        return self.pairs_per_epoch

    def _load_image(self, idx):
        image = Image.open(self.df.loc[idx, "img_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image

    def _sample_same_label_index(self, label, anchor_idx):
        anchor_patient = str(self.df.loc[anchor_idx, "patient_id"])
        candidates_by_patient = self.indices_by_label_patient[label]
        other_patients = [pid for pid in candidates_by_patient if pid != anchor_patient]
        if other_patients:
            patient_id = random.choice(other_patients)
            return random.choice(candidates_by_patient[patient_id])

        candidates = [idx for idx in self.indices_by_label[label] if idx != anchor_idx]
        if candidates:
            return random.choice(candidates)
        return anchor_idx

    def __getitem__(self, _):
        anchor_label = random.choice(self.labels)
        anchor_idx = random.choice(self.indices_by_label[anchor_label])
        make_positive = random.random() < self.positive_prob

        if make_positive:
            pair_label = anchor_label
            pair_idx = self._sample_same_label_index(pair_label, anchor_idx)
            same = 1.0
        else:
            negative_labels = [label for label in self.labels if label != anchor_label]
            pair_label = random.choice(negative_labels)
            pair_idx = random.choice(self.indices_by_label[pair_label])
            same = 0.0

        image_a = self._load_image(anchor_idx)
        image_b = self._load_image(pair_idx)
        return (
            image_a,
            image_b,
            int(anchor_label),
            int(pair_label),
            torch.tensor(same, dtype=torch.float32),
        )


class SiameseEfficientNetB0(nn.Module):
    def __init__(self, num_classes, embedding_dim=256, dropout=0.3, pretrained=True):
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
            print(f"Pretrained EfficientNet-B0 weights could not be loaded: {exc}")
            print("Continuing with randomly initialized EfficientNet-B0.")
            backbone = models.efficientnet_b0(weights=None)

        in_features = backbone.classifier[1].in_features
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embedding = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward_one(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        embedding = F.normalize(self.embedding(x), dim=1)
        logits = self.classifier(embedding)
        return embedding, logits

    def forward(self, image_a, image_b):
        emb_a, logits_a = self.forward_one(image_a)
        emb_b, logits_b = self.forward_one(image_b)
        return emb_a, emb_b, logits_a, logits_b


def contrastive_loss(emb_a, emb_b, same, margin=1.0):
    distances = F.pairwise_distance(emb_a, emb_b)
    positive_loss = same * distances.pow(2)
    negative_loss = (1.0 - same) * F.relu(margin - distances).pow(2)
    return (positive_loss + negative_loss).mean()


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

    train_ids = set(map(str, split["train"]))
    val_ids = set(map(str, split["val"]))
    test_ids = set(map(str, split["test"]))
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Patient leakage detected in split_3sinif.json")

    train_df = img_df[img_df["patient_id"].isin(train_ids)].reset_index(drop=True)
    val_df = img_df[img_df["patient_id"].isin(val_ids)].reset_index(drop=True)
    test_df = img_df[img_df["patient_id"].isin(test_ids)].reset_index(drop=True)
    if train_df.empty or val_df.empty or test_df.empty:
        raise RuntimeError("One of train/val/test sets is empty after split filtering")
    return train_df, val_df, test_df


def make_transforms(img_size):
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size + 20, img_size + 20)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.06),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.08, scale=(0.02, 0.08)),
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


def train_epoch(
    model,
    loader,
    class_criterion,
    optimizer,
    scheduler,
    device,
    contrastive_weight,
    classification_weight,
    margin,
    amp,
):
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    total_loss = 0.0
    total_class_correct = 0
    total_class_count = 0
    total_pair_correct = 0
    total_pair_count = 0

    for image_a, image_b, label_a, label_b, same in loader:
        image_a = image_a.to(device, non_blocking=True)
        image_b = image_b.to(device, non_blocking=True)
        label_a = label_a.to(device, non_blocking=True)
        label_b = label_b.to(device, non_blocking=True)
        same = same.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            emb_a, emb_b, logits_a, logits_b = model(image_a, image_b)
            metric_loss = contrastive_loss(emb_a, emb_b, same, margin=margin)
            cls_loss = 0.5 * (
                class_criterion(logits_a, label_a) + class_criterion(logits_b, label_b)
            )
            loss = contrastive_weight * metric_loss + classification_weight * cls_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        batch_size = image_a.size(0)
        total_loss += loss.item() * batch_size
        total_class_correct += (logits_a.argmax(1) == label_a).sum().item()
        total_class_correct += (logits_b.argmax(1) == label_b).sum().item()
        total_class_count += 2 * batch_size

        distances = F.pairwise_distance(emb_a, emb_b)
        pair_preds = (distances < (margin / 2.0)).float()
        total_pair_correct += (pair_preds == same).sum().item()
        total_pair_count += batch_size

    return {
        "loss": total_loss / len(loader.dataset),
        "class_acc": total_class_correct / total_class_count,
        "pair_acc": total_pair_correct / total_pair_count,
    }


def predict_classifier(model, loader, device):
    model.eval()
    probs = []
    labels = []
    patients = []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, batch_labels, batch_patients = batch
                patients.extend(list(batch_patients))
            else:
                images, batch_labels = batch
            images = images.to(device, non_blocking=True)
            _, logits = model.forward_one(images)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
            labels.extend(batch_labels.numpy().tolist())
    return np.concatenate(probs, axis=0), np.array(labels), patients


def evaluate_classifier(model, loader, device, num_classes, criterion=None):
    model.eval()
    probs = []
    labels = []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, batch_labels, _ = batch
            else:
                images, batch_labels = batch
            images = images.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            _, logits = model.forward_one(images)
            if criterion is not None:
                loss = criterion(logits, batch_labels)
                total_loss += loss.item() * images.size(0)
                total_count += images.size(0)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
            labels.extend(batch_labels.cpu().numpy().tolist())

    probs = np.concatenate(probs, axis=0)
    labels = np.array(labels)
    preds = probs.argmax(axis=1)
    val_loss = total_loss / total_count if total_count > 0 else float("nan")
    acc = (preds == labels).mean()
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(labels, preds)
    dr_recall = recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0]
    amd_recall = 0.0
    if num_classes > 2:
        amd_recall = recall_score(labels, preds, labels=[2], average=None, zero_division=0)[0]
    return {
        "loss": val_loss,
        "acc": acc,
        "macro_f1": macro_f1,
        "bal_acc": bal_acc,
        "dr_recall": dr_recall,
        "amd_recall": amd_recall,
        "score": macro_f1 + 0.10 * bal_acc + 0.05 * dr_recall + 0.05 * amd_recall,
    }


def compute_embeddings(model, loader, device):
    model.eval()
    embeddings = []
    labels = []
    patients = []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, batch_labels, batch_patients = batch
                patients.extend(list(batch_patients))
            else:
                images, batch_labels = batch
            images = images.to(device, non_blocking=True)
            batch_embeddings, _ = model.forward_one(images)
            embeddings.append(batch_embeddings.cpu().numpy())
            labels.extend(batch_labels.numpy().tolist())
    return np.concatenate(embeddings, axis=0), np.array(labels), patients


def compute_prototypes(model, train_loader, device, num_classes):
    embeddings, labels, _ = compute_embeddings(model, train_loader, device)
    prototypes = []
    for label in range(num_classes):
        class_embeddings = embeddings[labels == label]
        if len(class_embeddings) == 0:
            raise RuntimeError(f"No embeddings found for class index {label}")
        prototype = class_embeddings.mean(axis=0)
        prototype = prototype / np.linalg.norm(prototype)
        prototypes.append(prototype)
    return np.stack(prototypes, axis=0)


def predict_with_prototypes(model, loader, prototypes, device, temperature=0.10):
    embeddings, labels, patients = compute_embeddings(model, loader, device)
    logits = embeddings @ prototypes.T / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return probs, labels, patients


def threshold_predict(probs, thresholds):
    preds = []
    for p in probs:
        if len(p) > 2 and p[2] >= thresholds[2]:
            preds.append(2)
        elif len(p) > 1 and p[1] >= thresholds[1]:
            preds.append(1)
        else:
            preds.append(0)
    return np.array(preds)


def search_thresholds(labels, probs):
    best_thresholds = [0.50, 0.50, 0.50]
    best_score = -1.0
    for thr_dr in np.arange(0.35, 0.81, 0.05):
        for thr_amd in np.arange(0.55, 0.96, 0.05):
            thresholds = [0.50, float(thr_dr), float(thr_amd)]
            preds = threshold_predict(probs, thresholds)
            macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
            bal_acc = balanced_accuracy_score(labels, preds)
            dr_recall = recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0]
            amd_recall = recall_score(labels, preds, labels=[2], average=None, zero_division=0)[0]
            dr_precision = precision_score(
                labels, preds, labels=[1], average=None, zero_division=0
            )[0]
            amd_precision = precision_score(
                labels, preds, labels=[2], average=None, zero_division=0
            )[0]
            score = (
                macro_f1
                + 0.10 * bal_acc
                + 0.10 * dr_recall
                + 0.08 * amd_recall
                + 0.12 * dr_precision
                + 0.18 * amd_precision
            )
            if score > best_score:
                best_score = score
                best_thresholds = thresholds
    return best_thresholds, best_score


def patient_level_frame(dataframe, probs):
    probs_df = dataframe.copy().reset_index(drop=True)
    probs_df["p_normal"] = probs[:, 0]
    probs_df["p_dr"] = probs[:, 1]
    probs_df["p_amd"] = probs[:, 2]
    return (
        probs_df.groupby("patient_id")
        .agg(
            {
                "label": "first",
                "disease": "first",
                "p_normal": "mean",
                "p_dr": "mean",
                "p_amd": "mean",
                "img_path": "count",
            }
        )
        .rename(columns={"img_path": "image_count"})
        .reset_index()
    )


def safe_macro_auc(labels, probs, num_classes):
    try:
        labels_bin = label_binarize(labels, classes=list(range(num_classes)))
        return roc_auc_score(labels_bin, probs, multi_class="ovr", average="macro")
    except Exception:
        return float("nan")


def summarize_metrics(labels, preds, class_names, prefix, level, decision, auc=None):
    row = {
        "model": prefix,
        "level": level,
        "decision": decision,
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_precision": float(
            precision_score(labels, preds, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }
    for idx, class_name in enumerate(class_names):
        row[f"{class_name.lower()}_recall"] = float(
            recall_score(labels, preds, labels=[idx], average=None, zero_division=0)[0]
        )
        row[f"{class_name.lower()}_f1"] = float(
            f1_score(labels, preds, labels=[idx], average=None, zero_division=0)[0]
        )
    if auc is not None:
        row["macro_auc_ovr"] = float(auc)
    return row


def plot_confusion(cm, class_names, title, path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def write_reports(
    report_path,
    class_names,
    classifier_results,
    prototype_results,
):
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("EfficientNet-B0 Siamese Contrastive | OCTA 3-Class\n")
        f.write("=" * 72 + "\n\n")
        for title, result in [
            ("CLASSIFIER HEAD", classifier_results),
            ("PROTOTYPE METRIC", prototype_results),
        ]:
            f.write(title + "\n")
            f.write("-" * 72 + "\n")
            image_thresholds = result["image_thresholds"]
            patient_thresholds = result["patient_thresholds"]
            f.write(
                "Image validation thresholds: "
                f"NORMAL={image_thresholds[0]:.2f}, "
                f"DR={image_thresholds[1]:.2f}, AMD={image_thresholds[2]:.2f}\n"
            )
            f.write(
                "Patient validation thresholds: "
                f"NORMAL={patient_thresholds[0]:.2f}, "
                f"DR={patient_thresholds[1]:.2f}, AMD={patient_thresholds[2]:.2f}\n\n"
            )
            f.write("Image-level argmax report\n")
            f.write(result["image_argmax_report"] + "\n")
            f.write(f"Image-level argmax balanced acc: {result['image_argmax_bal_acc']:.4f}\n")
            f.write(f"Image-level macro AUC: {result['image_auc']:.4f}\n\n")
            f.write("Image-level threshold report\n")
            f.write(result["image_threshold_report"] + "\n")
            f.write(f"Image-level threshold balanced acc: {result['image_threshold_bal_acc']:.4f}\n\n")
            f.write("Patient-level argmax report\n")
            f.write(result["patient_argmax_report"] + "\n")
            f.write(f"Patient-level argmax balanced acc: {result['patient_argmax_bal_acc']:.4f}\n\n")
            f.write("Patient-level threshold report\n")
            f.write(result["patient_threshold_report"] + "\n")
            f.write(f"Patient-level threshold balanced acc: {result['patient_threshold_bal_acc']:.4f}\n\n")
            f.write("Patient-level threshold confusion matrix\n")
            f.write(np.array2string(result["patient_threshold_cm"]) + "\n\n")


def evaluate_probs(
    val_df,
    test_df,
    val_probs,
    val_labels,
    test_probs,
    test_labels,
    class_names,
    save_dir,
    prefix,
):
    num_classes = len(class_names)
    thresholds, _ = search_thresholds(val_labels, val_probs)

    image_argmax = test_probs.argmax(axis=1)
    image_threshold = threshold_predict(test_probs, thresholds)
    image_argmax_cm = confusion_matrix(test_labels, image_argmax)
    image_threshold_cm = confusion_matrix(test_labels, image_threshold)

    val_patient_df = patient_level_frame(val_df, val_probs)
    test_patient_df = patient_level_frame(test_df, test_probs)
    val_patient_labels = val_patient_df["label"].values
    val_patient_probs = val_patient_df[["p_normal", "p_dr", "p_amd"]].values
    patient_thresholds, _ = search_thresholds(val_patient_labels, val_patient_probs)

    test_patient_labels = test_patient_df["label"].values
    test_patient_probs = test_patient_df[["p_normal", "p_dr", "p_amd"]].values
    patient_argmax = test_patient_probs.argmax(axis=1)
    patient_threshold = threshold_predict(test_patient_probs, patient_thresholds)
    patient_threshold_cm = confusion_matrix(test_patient_labels, patient_threshold)

    test_patient_df["pred_argmax"] = [class_names[idx] for idx in patient_argmax]
    test_patient_df["pred_threshold"] = [class_names[idx] for idx in patient_threshold]
    test_patient_df.to_csv(save_dir / f"{prefix}_patient_predictions.csv", index=False)

    plot_confusion(
        image_threshold_cm,
        class_names,
        f"EfficientNet-B0 Siamese {prefix} - Image Level",
        save_dir / f"{prefix}_confusion_matrix_image.png",
    )
    plot_confusion(
        patient_threshold_cm,
        class_names,
        f"EfficientNet-B0 Siamese {prefix} - Patient Level",
        save_dir / f"{prefix}_confusion_matrix_patient.png",
    )
    image_auc = safe_macro_auc(test_labels, test_probs, num_classes)
    metrics_rows = [
        summarize_metrics(
            test_labels,
            image_argmax,
            class_names,
            prefix,
            level="image",
            decision="argmax",
            auc=image_auc,
        ),
        summarize_metrics(
            test_labels,
            image_threshold,
            class_names,
            prefix,
            level="image",
            decision="threshold",
            auc=image_auc,
        ),
        summarize_metrics(
            test_patient_labels,
            patient_argmax,
            class_names,
            prefix,
            level="patient",
            decision="argmax",
        ),
        summarize_metrics(
            test_patient_labels,
            patient_threshold,
            class_names,
            prefix,
            level="patient",
            decision="threshold",
        ),
    ]

    return {
        "image_argmax_report": classification_report(
            test_labels, image_argmax, target_names=class_names, digits=4, zero_division=0
        ),
        "image_threshold_report": classification_report(
            test_labels, image_threshold, target_names=class_names, digits=4, zero_division=0
        ),
        "patient_argmax_report": classification_report(
            test_patient_labels,
            patient_argmax,
            target_names=class_names,
            digits=4,
            zero_division=0,
        ),
        "patient_threshold_report": classification_report(
            test_patient_labels,
            patient_threshold,
            target_names=class_names,
            digits=4,
            zero_division=0,
        ),
        "image_argmax_bal_acc": balanced_accuracy_score(test_labels, image_argmax),
        "image_threshold_bal_acc": balanced_accuracy_score(test_labels, image_threshold),
        "patient_argmax_bal_acc": balanced_accuracy_score(test_patient_labels, patient_argmax),
        "patient_threshold_bal_acc": balanced_accuracy_score(test_patient_labels, patient_threshold),
        "image_auc": image_auc,
        "metrics_rows": metrics_rows,
        "image_argmax_cm": image_argmax_cm,
        "image_threshold_cm": image_threshold_cm,
        "patient_threshold_cm": patient_threshold_cm,
        "image_thresholds": thresholds,
        "patient_thresholds": patient_thresholds,
    }, thresholds, patient_thresholds


def save_history(path, history):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def parse_args():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 Siamese contrastive network on OCTA 3-class data."
    )
    parser.add_argument("--octa-dir", type=Path, default=root / "data" / "OCTA")
    parser.add_argument("--excel-path", type=Path, default=root / "data" / "Textlabels.xlsx")
    parser.add_argument("--split-path", type=Path, default=root / "data" / "split_3sinif.json")
    parser.add_argument("--save-dir", type=Path, default=root / "outputs" / "efficientnet_b0_siamese_3sinif")
    parser.add_argument("--classes", nargs="+", default=["NORMAL", "DR", "AMD"])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--max-lr", type=float, default=8e-4)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--pairs-per-epoch", type=int, default=16000)
    parser.add_argument("--positive-prob", type=float, default=0.5)
    parser.add_argument("--contrastive-weight", type=float, default=1.0)
    parser.add_argument("--classification-weight", type=float, default=0.7)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--freeze-epochs", type=int, default=2)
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
    print(f"Split file : {args.split_path}")
    print(f"Train     : {len(train_df):>6} images | {train_df['patient_id'].nunique()} patients")
    print(f"Val       : {len(val_df):>6} images | {val_df['patient_id'].nunique()} patients")
    print(f"Test      : {len(test_df):>6} images | {test_df['patient_id'].nunique()} patients")
    print("\nTrain patient distribution:")
    print(train_df.drop_duplicates("patient_id")["disease"].value_counts().reindex(args.classes, fill_value=0))

    train_transform, eval_transform = make_transforms(args.img_size)
    pin_memory = device.type == "cuda"

    pair_loader = DataLoader(
        BalancedPairDataset(
            train_df,
            transform=train_transform,
            pairs_per_epoch=args.pairs_per_epoch,
            positive_prob=args.positive_prob,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    train_eval_loader = DataLoader(
        EyeDataset(train_df, transform=eval_transform),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        EyeDataset(val_df, transform=eval_transform),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_patient_loader = DataLoader(
        EyeDataset(val_df, transform=eval_transform, return_patient=True),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_patient_loader = DataLoader(
        EyeDataset(test_df, transform=eval_transform, return_patient=True),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    label_counts = train_df["label"].value_counts().sort_index().reindex(
        range(len(args.classes)), fill_value=0
    )
    class_weights = len(train_df) / (len(args.classes) * np.maximum(label_counts.values, 1))
    if len(class_weights) > 1:
        class_weights[1] *= 1.35
    if len(class_weights) > 2:
        class_weights[2] *= 1.15
    print("\nClass weights:")
    for name, weight in zip(args.classes, class_weights):
        print(f"  {name}: {weight:.4f}")

    model = SiameseEfficientNetB0(
        num_classes=len(args.classes),
        embedding_dim=args.embedding_dim,
        pretrained=not args.no_pretrained,
    ).to(device)

    class_criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma).to(device)

    def freeze_backbone():
        for name, param in model.named_parameters():
            if not (name.startswith("embedding.") or name.startswith("classifier.")):
                param.requires_grad = False

    def unfreeze_backbone():
        for param in model.parameters():
            param.requires_grad = True

    freeze_backbone()
    backbone_params = [
        p
        for name, p in model.named_parameters()
        if not (name.startswith("embedding.") or name.startswith("classifier."))
    ]
    head_params = [
        p
        for name, p in model.named_parameters()
        if name.startswith("embedding.") or name.startswith("classifier.")
    ]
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
        steps_per_epoch=len(pair_loader),
        epochs=args.epochs,
        pct_start=0.18,
        anneal_strategy="cos",
    )

    checkpoint_path = args.save_dir / "efficientnet_b0_siamese_best.pth"
    history = []
    best_score = -1.0
    best_val_macro_f1 = 0.0
    patience_counter = 0

    print("\nTraining EfficientNet-B0 Siamese contrastive model...")
    print(
        f"{'Epoch':>5} | {'Loss':>8} | {'ClsAcc':>7} | {'PairAcc':>7} | "
        f"{'ValF1':>7} | {'ValBal':>7} | Status"
    )
    print("-" * 82)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            unfreeze_backbone()
            print(f"  Epoch {epoch}: backbone unfrozen, fine-tuning starts.")

        train_metrics = train_epoch(
            model=model,
            loader=pair_loader,
            class_criterion=class_criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            contrastive_weight=args.contrastive_weight,
            classification_weight=args.classification_weight,
            margin=args.margin,
            amp=args.amp,
        )
        val_metrics = evaluate_classifier(
            model, val_loader, device, len(args.classes), criterion=class_criterion
        )
        improved = val_metrics["score"] > best_score or (
            np.isclose(val_metrics["score"], best_score)
            and val_metrics["macro_f1"] > best_val_macro_f1
        )

        if improved:
            best_score = val_metrics["score"]
            best_val_macro_f1 = val_metrics["macro_f1"]
            patience_counter = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": args.classes,
                    "args": vars(args),
                    "best_score": best_score,
                    "best_val_macro_f1": best_val_macro_f1,
                },
                checkpoint_path,
            )
            status = "BEST"
        else:
            patience_counter += 1
            status = f"wait {patience_counter}/{args.patience}"

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_metrics["loss"], 6),
                "train_class_acc": round(train_metrics["class_acc"], 6),
                "train_pair_acc": round(train_metrics["pair_acc"], 6),
                "val_loss": round(val_metrics["loss"], 6),
                "val_acc": round(val_metrics["acc"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
                "val_bal_acc": round(val_metrics["bal_acc"], 6),
                "val_dr_recall": round(val_metrics["dr_recall"], 6),
                "val_amd_recall": round(val_metrics["amd_recall"], 6),
                "val_score": round(val_metrics["score"], 6),
            }
        )

        print(
            f"{epoch:5d} | {train_metrics['loss']:8.4f} | "
            f"{train_metrics['class_acc']*100:6.2f}% | {train_metrics['pair_acc']*100:6.2f}% | "
            f"{val_metrics['macro_f1']:7.4f} | {val_metrics['bal_acc']:7.4f} | {status}"
        )

        if patience_counter >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    save_history(args.save_dir / "history.csv", history)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print("\nEvaluating classifier head...")
    val_classifier_probs, val_classifier_labels, _ = predict_classifier(model, val_patient_loader, device)
    test_classifier_probs, test_labels, _ = predict_classifier(model, test_patient_loader, device)
    classifier_results, _, _ = evaluate_probs(
        val_df,
        test_df,
        val_classifier_probs,
        val_classifier_labels,
        test_classifier_probs,
        test_labels,
        args.classes,
        args.save_dir,
        prefix="classifier",
    )

    print("Computing train class prototypes and evaluating metric classifier...")
    prototypes = compute_prototypes(model, train_eval_loader, device, len(args.classes))
    np.save(args.save_dir / "class_prototypes.npy", prototypes)
    val_proto_probs, val_proto_labels, _ = predict_with_prototypes(
        model, val_patient_loader, prototypes, device
    )
    test_proto_probs, test_proto_labels, _ = predict_with_prototypes(
        model, test_patient_loader, prototypes, device
    )
    prototype_results, _, _ = evaluate_probs(
        val_df,
        test_df,
        val_proto_probs,
        val_proto_labels,
        test_proto_probs,
        test_proto_labels,
        args.classes,
        args.save_dir,
        prefix="prototype",
    )

    report_path = args.save_dir / "test_report.txt"
    write_reports(
        report_path,
        args.classes,
        classifier_results,
        prototype_results,
    )

    print("\nCLASSIFIER HEAD - PATIENT THRESHOLD REPORT")
    print(classifier_results["patient_threshold_report"])
    print("PROTOTYPE METRIC - PATIENT THRESHOLD REPORT")
    print(prototype_results["patient_threshold_report"])
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved report    : {report_path}")


if __name__ == "__main__":
    main()
