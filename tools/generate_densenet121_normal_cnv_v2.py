import json
import textwrap
from pathlib import Path


def src(code: str):
    code = textwrap.dedent(code).strip("\n")
    return [line + "\n" for line in code.splitlines()]


def main():
    out_path = Path(
        r"C:\Users\yunus\Desktop\bitirmep\OCTA-2CLASS\OCTA_DenseNet121_NORMAL_CNV_v2.ipynb"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cells = [
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-01",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 1: Kutuphaneler ve Yardimci Loss --------------------------
                import os, random, warnings, json, sys
                import numpy as np
                import pandas as pd
                import matplotlib.pyplot as plt
                import seaborn as sns
                from pathlib import Path
                from PIL import Image, ImageFile
                ImageFile.LOAD_TRUNCATED_IMAGES = True

                from sklearn.model_selection import train_test_split
                from sklearn.metrics import (
                    classification_report,
                    confusion_matrix,
                    balanced_accuracy_score,
                    roc_auc_score,
                    average_precision_score,
                    f1_score,
                    recall_score,
                    precision_score,
                )

                import torch
                import torch.nn as nn
                import torch.optim as optim
                import torch.nn.functional as F
                from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
                from torchvision import transforms, models

                warnings.filterwarnings('ignore')

                class FocalLoss(nn.Module):
                    def __init__(self, alpha=None, gamma=1.5, reduction='mean'):
                        super().__init__()
                        self.gamma = gamma
                        self.reduction = reduction
                        self.alpha = torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None

                    def forward(self, inputs, targets):
                        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
                        pt = torch.exp(-ce_loss)
                        loss = ((1 - pt) ** self.gamma) * ce_loss
                        if self.alpha is not None:
                            alpha = self.alpha.to(inputs.device)
                            loss = alpha.gather(0, targets.view(-1)) * loss
                        if self.reduction == 'sum':
                            return loss.sum()
                        return loss.mean()

                def predict_with_threshold(probs, threshold):
                    return (probs[:, 1] >= threshold).astype(int)

                def safe_roc_auc(labels, probs_pos):
                    if len(np.unique(labels)) < 2:
                        return float('nan')
                    return roc_auc_score(labels, probs_pos)

                def safe_pr_auc(labels, probs_pos):
                    if len(np.unique(labels)) < 2:
                        return float('nan')
                    return average_precision_score(labels, probs_pos)

                def search_best_threshold(labels, probs_pos, thresholds=None):
                    if thresholds is None:
                        thresholds = np.arange(0.10, 0.91, 0.01)

                    best = {
                        'threshold': 0.50,
                        'score': -1.0,
                        'macro_f1': 0.0,
                        'bal_acc': 0.0,
                        'cnv_recall': 0.0,
                        'cnv_precision': 0.0,
                    }

                    for thr in thresholds:
                        preds = (probs_pos >= thr).astype(int)
                        macro_f1 = f1_score(labels, preds, average='macro', zero_division=0)
                        bal_acc = balanced_accuracy_score(labels, preds)
                        cnv_recall = recall_score(labels, preds, pos_label=1, zero_division=0)
                        cnv_precision = precision_score(labels, preds, pos_label=1, zero_division=0)
                        score = macro_f1 + 0.20 * bal_acc + 0.35 * cnv_recall + 0.10 * cnv_precision

                        if score > best['score']:
                            best = {
                                'threshold': float(thr),
                                'score': float(score),
                                'macro_f1': float(macro_f1),
                                'bal_acc': float(bal_acc),
                                'cnv_recall': float(cnv_recall),
                                'cnv_precision': float(cnv_precision),
                            }
                    return best

                print('Kutuphaneler, FocalLoss ve threshold yardimcilari hazir.')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-02",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 2: Cihaz ve Sabitler --------------------------------------
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                if device.type == 'cuda':
                    torch.backends.cudnn.benchmark = True
                    print(f'GPU: {torch.cuda.get_device_name(0)}')
                else:
                    print('UYARI: CPU kullaniliyor; egitim yavas olabilir.')

                OCTA_DIR   = Path(r'C:\\users\\yunus\\desktop\\bitirmep\\data\\OCTA')
                EXCEL_PATH = Path(r'C:\\users\\yunus\\desktop\\bitirmep\\data\\Textlabels.xlsx')
                SPLIT_PATH = Path(r'C:\\users\\yunus\\desktop\\bitirmep\\data\\split_normal_cnv.json')
                SAVE_DIR   = Path(r'C:\\users\\yunus\\desktop\\bitirmep\\outputs\\densenet121_normal_cnv_v2')
                SAVE_DIR.mkdir(parents=True, exist_ok=True)

                CLASS_NAMES = ['NORMAL', 'CNV']
                NUM_CLASSES = len(CLASS_NAMES)
                IMG_SIZE    = 224
                BATCH_SIZE  = 16
                NUM_EPOCHS  = 35
                MAX_LR      = 8e-4
                VAL_SIZE    = 0.15
                TEST_SIZE   = 0.20
                SEED        = 42
                PATIENCE    = 10
                FREEZE_EPOCHS = 3
                MIXUP_ALPHA = 0.15

                random.seed(SEED)
                np.random.seed(SEED)
                torch.manual_seed(SEED)
                if device.type == 'cuda':
                    torch.cuda.manual_seed_all(SEED)

                print(f'Siniflar: {CLASS_NAMES}')
                print(f'Ortak split JSON yolu: {SPLIT_PATH}')
                print(f'Cikti klasoru: {SAVE_DIR}')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-03",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 3: Veri Yukleme ve Binary Etiketleme ----------------------
                df = pd.read_excel(EXCEL_PATH)
                df.columns = df.columns.str.strip()
                df['ID'] = df['ID'].astype(str)

                df = df[df['Disease'].isin(CLASS_NAMES)].reset_index(drop=True)
                label_map = {name: i for i, name in enumerate(CLASS_NAMES)}
                df['label'] = df['Disease'].map(label_map)

                print(f'Kullanilan hasta sayisi: {len(df)}')
                print(df['Disease'].value_counts())

                exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
                records = []
                for _, row in df.iterrows():
                    patient_dir = OCTA_DIR / str(row['ID'])
                    if not patient_dir.exists():
                        continue
                    for img_file in patient_dir.iterdir():
                        if img_file.suffix.lower() in exts:
                            records.append({
                                'img_path': str(img_file),
                                'label': int(row['label']),
                                'disease': row['Disease'],
                                'patient_id': row['ID'],
                            })

                img_df = pd.DataFrame(records)
                print(f'\\nToplam goruntu: {len(img_df)}')
                print(f"Toplam hasta  : {img_df['patient_id'].nunique()}")
                print(img_df['disease'].value_counts())
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-04",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 4: Hasta Bazli Split - Ortak JSON -------------------------
                if SPLIT_PATH.exists():
                    with open(SPLIT_PATH, 'r', encoding='utf-8') as f:
                        split = json.load(f)
                    train_ids = list(map(str, split['train']))
                    val_ids   = list(map(str, split['val']))
                    test_ids  = list(map(str, split['test']))
                    print(f'Split JSON yuklendi: {SPLIT_PATH}')
                else:
                    patient_ids = img_df['patient_id'].unique()
                    patient_labels = (
                        img_df.drop_duplicates('patient_id')
                              .set_index('patient_id')
                              .loc[patient_ids, 'label']
                    )

                    train_val_ids, test_ids = train_test_split(
                        patient_ids,
                        test_size=TEST_SIZE,
                        stratify=patient_labels,
                        random_state=SEED,
                    )

                    train_val_labels = (
                        img_df.drop_duplicates('patient_id')
                              .set_index('patient_id')
                              .loc[train_val_ids, 'label']
                    )

                    train_ids, val_ids = train_test_split(
                        train_val_ids,
                        test_size=VAL_SIZE,
                        stratify=train_val_labels,
                        random_state=SEED,
                    )

                    split = {
                        'train': list(map(str, train_ids)),
                        'val': list(map(str, val_ids)),
                        'test': list(map(str, test_ids)),
                    }
                    with open(SPLIT_PATH, 'w', encoding='utf-8') as f:
                        json.dump(split, f, ensure_ascii=False, indent=2)
                    print(f'Yeni split olusturuldu ve kaydedildi: {SPLIT_PATH}')

                train_df = img_df[img_df['patient_id'].isin(train_ids)].reset_index(drop=True)
                val_df   = img_df[img_df['patient_id'].isin(val_ids)].reset_index(drop=True)
                test_df  = img_df[img_df['patient_id'].isin(test_ids)].reset_index(drop=True)

                print(f'Train : {len(train_df):>6} goruntu | {len(train_ids)} hasta')
                print(f'Val   : {len(val_df):>6} goruntu | {len(val_ids)} hasta')
                print(f'Test  : {len(test_df):>6} goruntu | {len(test_ids)} hasta')
                print('\\nTrain sinif dagilimi:')
                print(train_df['disease'].value_counts())
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-05",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 5: Augmentation, Dataset ve Weighted Sampler --------------
                train_transform = transforms.Compose([
                    transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
                    transforms.RandomCrop(IMG_SIZE),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    transforms.RandomErasing(p=0.10, scale=(0.02, 0.10)),
                ])

                val_test_transform = transforms.Compose([
                    transforms.Resize((IMG_SIZE, IMG_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])

                class EyeDataset(Dataset):
                    def __init__(self, dataframe, transform=None):
                        self.df = dataframe.reset_index(drop=True)
                        self.transform = transform

                    def __len__(self):
                        return len(self.df)

                    def __getitem__(self, idx):
                        row = self.df.iloc[idx]
                        image = Image.open(row['img_path']).convert('RGB')
                        if self.transform:
                            image = self.transform(image)
                        if isinstance(image, torch.Tensor) and image.shape[0] > 3:
                            image = image[:3, :, :]
                        return image, int(row['label'])

                def mixup_data(x, y, alpha=0.15):
                    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
                    index = torch.randperm(x.size(0), device=x.device)
                    mixed_x = lam * x + (1 - lam) * x[index]
                    y_a, y_b = y, y[index]
                    return mixed_x, y_a, y_b, lam

                def mixup_criterion(criterion, pred, y_a, y_b, lam):
                    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

                label_counts = train_df['label'].value_counts().sort_index().values.astype(np.float32)
                class_weights = len(train_df) / (NUM_CLASSES * label_counts)
                class_weights[1] *= 1.75

                print('Sinif agirliklari:')
                for name, weight in zip(CLASS_NAMES, class_weights):
                    print(f'  {name}: {weight:.3f}')

                train_dataset = EyeDataset(train_df, transform=train_transform)
                val_dataset   = EyeDataset(val_df, transform=val_test_transform)
                test_dataset  = EyeDataset(test_df, transform=val_test_transform)

                sample_weight_map = {0: class_weights[0], 1: class_weights[1] * 1.25}
                sample_weights = train_df['label'].map(sample_weight_map).values.astype(np.float32)
                sampler = WeightedRandomSampler(
                    weights=torch.DoubleTensor(sample_weights),
                    num_samples=len(sample_weights),
                    replacement=True,
                )

                pin = (device.type == 'cuda')
                train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0, pin_memory=pin)
                val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin)
                test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin)

                print('DataLoader, sampler ve MixUp hazir.')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-06",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 6: DenseNet121 Model, Loss, Optimizer ---------------------
                weights = models.DenseNet121_Weights.DEFAULT
                model = models.densenet121(weights=weights)
                num_features = model.classifier.in_features
                model.classifier = nn.Sequential(
                    nn.Dropout(p=0.40),
                    nn.Linear(num_features, 256),
                    nn.ReLU(),
                    nn.BatchNorm1d(256),
                    nn.Dropout(p=0.25),
                    nn.Linear(256, NUM_CLASSES),
                )
                model = model.to(device)

                focal_criterion = FocalLoss(alpha=class_weights, gamma=1.5)
                label_smoothing_loss = nn.CrossEntropyLoss(
                    weight=torch.tensor(class_weights, dtype=torch.float32).to(device),
                    label_smoothing=0.06,
                )

                def combined_loss(outputs, labels):
                    return 0.60 * focal_criterion(outputs, labels) + 0.40 * label_smoothing_loss(outputs, labels)

                def freeze_backbone(m):
                    for name, param in m.named_parameters():
                        if 'classifier' not in name:
                            param.requires_grad = False

                def unfreeze_backbone(m):
                    for param in m.parameters():
                        param.requires_grad = True

                freeze_backbone(model)

                backbone_params = [p for n, p in model.named_parameters() if 'classifier' not in n]
                head_params = list(model.classifier.parameters())

                optimizer = optim.AdamW([
                    {'params': backbone_params, 'lr': MAX_LR / 20},
                    {'params': head_params, 'lr': MAX_LR},
                ], weight_decay=1e-4)

                scheduler = optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=[MAX_LR / 20, MAX_LR],
                    steps_per_epoch=len(train_loader),
                    epochs=NUM_EPOCHS,
                    pct_start=0.20,
                    anneal_strategy='cos',
                )

                CHECKPOINT = SAVE_DIR / 'densenet121_normal_cnv_v2_best.pth'
                THRESHOLD_JSON = SAVE_DIR / 'densenet121_normal_cnv_v2_thresholds.json'

                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f'Toplam parametre   : {total_params:,}')
                print(f'Egitilebilir param : {trainable_params:,}')
                print('DenseNet121, birlesik loss, optimizer ve scheduler hazir.')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-07",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 7: Egitim Dongusu - Threshold Odakli ----------------------
                history = {
                    'train_loss': [],
                    'val_loss': [],
                    'train_acc': [],
                    'val_acc_argmax': [],
                    'val_macro_f1_thr': [],
                    'val_bal_acc_thr': [],
                    'val_cnv_recall_thr': [],
                    'val_pr_auc': [],
                    'best_threshold': [],
                }

                best_score = -1.0
                best_val_loss = float('inf')
                best_threshold = 0.50
                patience_counter = 0

                def evaluate_loader(loader):
                    model.eval()
                    total_loss, correct, total = 0.0, 0, 0
                    probs_all, labels_all = [], []
                    with torch.no_grad():
                        for images, labels in loader:
                            images, labels = images.to(device), labels.to(device)
                            outputs = model(images)
                            loss = combined_loss(outputs, labels)
                            probs = F.softmax(outputs, dim=1)
                            preds_argmax = outputs.argmax(1)

                            total_loss += loss.item() * images.size(0)
                            correct += (preds_argmax == labels).sum().item()
                            total += images.size(0)
                            probs_all.extend(probs.cpu().numpy())
                            labels_all.extend(labels.cpu().numpy())

                    probs_all = np.array(probs_all)
                    labels_all = np.array(labels_all)
                    avg_loss = total_loss / total
                    acc_argmax = correct / total * 100
                    threshold_info = search_best_threshold(labels_all, probs_all[:, 1])
                    preds_thr = predict_with_threshold(probs_all, threshold_info['threshold'])
                    pr_auc = safe_pr_auc(labels_all, probs_all[:, 1])
                    roc_auc = safe_roc_auc(labels_all, probs_all[:, 1])

                    return {
                        'loss': avg_loss,
                        'acc_argmax': acc_argmax,
                        'macro_f1_thr': f1_score(labels_all, preds_thr, average='macro', zero_division=0),
                        'bal_acc_thr': balanced_accuracy_score(labels_all, preds_thr),
                        'cnv_recall_thr': recall_score(labels_all, preds_thr, pos_label=1, zero_division=0),
                        'cnv_precision_thr': precision_score(labels_all, preds_thr, pos_label=1, zero_division=0),
                        'pr_auc': pr_auc,
                        'roc_auc': roc_auc,
                        'threshold': threshold_info['threshold'],
                    }

                print('EGITIM BASLIYOR...')
                print(f'{"Epoch":>5} | {"TrLoss":>8} | {"TrAcc":>7} | {"ValLoss":>8} | {"ValAcc":>7} | {"MacroF1":>8} | {"BalAcc":>7} | {"CNVRec":>7} | {"Thr":>5} | Durum')
                print('-' * 132)

                for epoch in range(1, NUM_EPOCHS + 1):
                    if epoch == FREEZE_EPOCHS + 1:
                        unfreeze_backbone(model)
                        print(f'  Epoch {epoch}: backbone acildi, fine-tuning basliyor.')

                    model.train()
                    tr_loss, tr_correct, tr_total = 0.0, 0, 0
                    counted_total = 0

                    for batch_idx, (images, labels) in enumerate(train_loader):
                        images, labels = images.to(device), labels.to(device)
                        optimizer.zero_grad()

                        use_mixup = (np.random.rand() < 0.30)
                        if use_mixup:
                            images_m, labels_a, labels_b, lam = mixup_data(images, labels, alpha=MIXUP_ALPHA)
                            outputs = model(images_m)
                            loss = mixup_criterion(combined_loss, outputs, labels_a, labels_b, lam)
                        else:
                            outputs = model(images)
                            loss = combined_loss(outputs, labels)
                            tr_correct += (outputs.argmax(1) == labels).sum().item()
                            counted_total += images.size(0)

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        scheduler.step()

                        tr_loss += loss.item() * images.size(0)
                        tr_total += images.size(0)

                        if (batch_idx + 1) % max(1, len(train_loader) // 3) == 0:
                            sys.stdout.write(f'\\r  Epoch {epoch:02d} batch {batch_idx + 1}/{len(train_loader)} | loss {tr_loss / tr_total:.4f}')
                            sys.stdout.flush()

                    sys.stdout.write('\\r' + ' ' * 90 + '\\r')
                    epoch_tr_loss = tr_loss / tr_total
                    epoch_tr_acc = (tr_correct / counted_total * 100) if counted_total > 0 else 0.0
                    val_metrics = evaluate_loader(val_loader)

                    history['train_loss'].append(epoch_tr_loss)
                    history['val_loss'].append(val_metrics['loss'])
                    history['train_acc'].append(epoch_tr_acc)
                    history['val_acc_argmax'].append(val_metrics['acc_argmax'])
                    history['val_macro_f1_thr'].append(val_metrics['macro_f1_thr'])
                    history['val_bal_acc_thr'].append(val_metrics['bal_acc_thr'])
                    history['val_cnv_recall_thr'].append(val_metrics['cnv_recall_thr'])
                    history['val_pr_auc'].append(val_metrics['pr_auc'])
                    history['best_threshold'].append(val_metrics['threshold'])

                    score = (
                        val_metrics['macro_f1_thr']
                        + 0.15 * val_metrics['bal_acc_thr']
                        + 0.30 * val_metrics['cnv_recall_thr']
                        + 0.10 * (0.0 if np.isnan(val_metrics['pr_auc']) else val_metrics['pr_auc'])
                    )
                    improved = score > best_score or (np.isclose(score, best_score) and val_metrics['loss'] < best_val_loss)

                    if improved:
                        best_score = score
                        best_val_loss = val_metrics['loss']
                        best_threshold = val_metrics['threshold']
                        torch.save(model.state_dict(), CHECKPOINT)
                        with open(THRESHOLD_JSON, 'w', encoding='utf-8') as f:
                            json.dump({'image_threshold': best_threshold}, f, indent=2)
                        patience_counter = 0
                        status = 'BEST'
                    else:
                        patience_counter += 1
                        status = f'wait {patience_counter}/{PATIENCE}'

                    print(
                        f\"{epoch:5d} | {epoch_tr_loss:8.4f} | {epoch_tr_acc:6.2f}% | {val_metrics['loss']:8.4f} | \"
                        f\"{val_metrics['acc_argmax']:6.2f}% | {val_metrics['macro_f1_thr']:8.4f} | {val_metrics['bal_acc_thr']:7.4f} | \"
                        f\"{val_metrics['cnv_recall_thr']:7.4f} | {val_metrics['threshold']:5.2f} | {status}\"
                    )

                    if patience_counter >= PATIENCE:
                        print(f'Erken durdurma: {PATIENCE} epoch iyilesme yok.')
                        break

                print(f'\\nEn iyi model kaydedildi: {CHECKPOINT}')
                print(f'Kaydedilen image-level threshold: {best_threshold:.2f}')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-08",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 8: Egitim Grafikleri --------------------------------------
                actual_epochs = len(history['train_loss'])
                epochs_x = range(1, actual_epochs + 1)

                fig, axes = plt.subplots(2, 2, figsize=(16, 10))
                fig.suptitle('DenseNet121 v2 | OCTA NORMAL vs CNV Egitim Sureci', fontsize=14, fontweight='bold')

                axes[0, 0].plot(epochs_x, history['train_loss'], label='Train Loss', color='steelblue', linewidth=2)
                axes[0, 0].plot(epochs_x, history['val_loss'], label='Val Loss', color='coral', linestyle='--', linewidth=2)
                axes[0, 0].set_title('Loss')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)

                axes[0, 1].plot(epochs_x, history['train_acc'], label='Train Acc', color='steelblue', linewidth=2)
                axes[0, 1].plot(epochs_x, history['val_acc_argmax'], label='Val Acc Argmax', color='coral', linestyle='--', linewidth=2)
                axes[0, 1].set_title('Accuracy')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)

                axes[1, 0].plot(epochs_x, history['val_macro_f1_thr'], label='Val Macro-F1 Thr', color='darkgreen', linewidth=2)
                axes[1, 0].plot(epochs_x, history['val_bal_acc_thr'], label='Val Bal Acc Thr', color='darkorange', linestyle='--', linewidth=2)
                axes[1, 0].set_title('Threshold Metrics')
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)

                axes[1, 1].plot(epochs_x, history['val_cnv_recall_thr'], label='Val CNV Recall Thr', color='purple', linewidth=2)
                axes[1, 1].plot(epochs_x, history['best_threshold'], label='Best Threshold', color='black', linestyle='--', linewidth=2)
                axes[1, 1].set_title('CNV Recall ve Threshold')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)

                for ax in axes.ravel():
                    ax.set_xlabel('Epoch')

                plt.tight_layout()
                plt.savefig(SAVE_DIR / 'densenet121_normal_cnv_v2_training_curves.png', dpi=150, bbox_inches='tight')
                plt.show()
                print('Grafikler kaydedildi.')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-09",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 9: TTA + Image-Level Degerlendirme ------------------------
                tta_transforms = [
                    val_test_transform,
                    transforms.Compose([
                        transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        transforms.RandomHorizontalFlip(p=1.0),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ]),
                    transforms.Compose([
                        transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
                        transforms.CenterCrop(IMG_SIZE),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ]),
                    transforms.Compose([
                        transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        transforms.RandomRotation(degrees=(8, 8)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ]),
                ]

                model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
                model.eval()

                def get_tta_probs(dataframe):
                    all_probs_list = []
                    labels_out = None
                    with torch.no_grad():
                        for tfm in tta_transforms:
                            dataset = EyeDataset(dataframe, transform=tfm)
                            loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))
                            probs, labels = [], []
                            for images, batch_labels in loader:
                                images = images.to(device)
                                outputs = F.softmax(model(images), dim=1)
                                probs.extend(outputs.cpu().numpy())
                                labels.extend(batch_labels.numpy())
                            all_probs_list.append(np.array(probs))
                            labels_out = np.array(labels)
                    return np.mean(all_probs_list, axis=0), labels_out

                print('Validation ve test icin TTA olasiliklari hesaplaniyor...')
                val_probs, val_labels = get_tta_probs(val_df)
                test_probs, test_labels = get_tta_probs(test_df)

                image_thr_info = search_best_threshold(val_labels, val_probs[:, 1])
                image_threshold = image_thr_info['threshold']
                image_preds_argmax = np.argmax(test_probs, axis=1)
                image_preds_thr = predict_with_threshold(test_probs, image_threshold)

                print('\\nIMAGE-LEVEL RAPOR - ARGMAX')
                print('=' * 72)
                print(classification_report(test_labels, image_preds_argmax, target_names=CLASS_NAMES, digits=4))
                print(f'Balanced Accuracy: {balanced_accuracy_score(test_labels, image_preds_argmax):.4f}')
                print(f'ROC-AUC         : {safe_roc_auc(test_labels, test_probs[:, 1]):.4f}')
                print(f'PR-AUC          : {safe_pr_auc(test_labels, test_probs[:, 1]):.4f}')

                print('\\nIMAGE-LEVEL RAPOR - THRESHOLD + TTA')
                print('=' * 72)
                print(f\"Validation ile secilen threshold: {image_threshold:.2f}\")
                print(classification_report(test_labels, image_preds_thr, target_names=CLASS_NAMES, digits=4))
                print(f'Balanced Accuracy: {balanced_accuracy_score(test_labels, image_preds_thr):.4f}')
                print(f'ROC-AUC         : {safe_roc_auc(test_labels, test_probs[:, 1]):.4f}')
                print(f'PR-AUC          : {safe_pr_auc(test_labels, test_probs[:, 1]):.4f}')

                with open(THRESHOLD_JSON, 'w', encoding='utf-8') as f:
                    json.dump({'image_threshold': image_threshold}, f, indent=2)
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-10",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 10: Image-Level Confusion Matrix --------------------------
                cm = confusion_matrix(test_labels, image_preds_thr)

                plt.figure(figsize=(6, 5))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.title('DenseNet121 v2 Confusion Matrix - Image Level (Threshold + TTA)')
                plt.tight_layout()
                plt.savefig(SAVE_DIR / 'densenet121_normal_cnv_v2_confusion_image.png', dpi=150, bbox_inches='tight')
                plt.show()
                print('Image-level confusion matrix kaydedildi.')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v2-cell-11",
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 11: Patient-Level Degerlendirme ---------------------------
                def build_patient_frame(dataframe, probs):
                    probs_df = dataframe.copy().reset_index(drop=True)
                    probs_df['p_normal'] = probs[:, 0]
                    probs_df['p_cnv'] = probs[:, 1]
                    return (
                        probs_df
                        .groupby('patient_id')
                        .agg({
                            'label': 'first',
                            'disease': 'first',
                            'p_normal': 'mean',
                            'p_cnv': 'mean',
                            'img_path': 'count',
                        })
                        .rename(columns={'img_path': 'image_count'})
                        .reset_index()
                    )

                val_patient_df = build_patient_frame(val_df, val_probs)
                test_patient_df = build_patient_frame(test_df, test_probs)

                patient_thr_info = search_best_threshold(val_patient_df['label'].values, val_patient_df['p_cnv'].values)
                patient_threshold = patient_thr_info['threshold']

                patient_true = test_patient_df['label'].values
                patient_probs = test_patient_df[['p_normal', 'p_cnv']].values
                patient_preds_argmax = np.argmax(patient_probs, axis=1)
                patient_preds_thr = (patient_probs[:, 1] >= patient_threshold).astype(int)

                print('\\nPATIENT-LEVEL RAPOR - ARGMAX')
                print('=' * 72)
                print(classification_report(patient_true, patient_preds_argmax, target_names=CLASS_NAMES, digits=4))
                print(f'Patient Balanced Accuracy: {balanced_accuracy_score(patient_true, patient_preds_argmax):.4f}')
                print(f'Patient ROC-AUC         : {safe_roc_auc(patient_true, patient_probs[:, 1]):.4f}')
                print(f'Patient PR-AUC          : {safe_pr_auc(patient_true, patient_probs[:, 1]):.4f}')

                print('\\nPATIENT-LEVEL RAPOR - THRESHOLD + TTA')
                print('=' * 72)
                print(f\"Validation patient threshold: {patient_threshold:.2f}\")
                print(classification_report(patient_true, patient_preds_thr, target_names=CLASS_NAMES, digits=4))
                print(f'Patient Balanced Accuracy: {balanced_accuracy_score(patient_true, patient_preds_thr):.4f}')
                print(f'Patient ROC-AUC         : {safe_roc_auc(patient_true, patient_probs[:, 1]):.4f}')
                print(f'Patient PR-AUC          : {safe_pr_auc(patient_true, patient_probs[:, 1]):.4f}')

                cm_patient = confusion_matrix(patient_true, patient_preds_thr)
                plt.figure(figsize=(6, 5))
                sns.heatmap(cm_patient, annot=True, fmt='d', cmap='Greens', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.title('DenseNet121 v2 Confusion Matrix - Patient Level (Threshold + TTA)')
                plt.tight_layout()
                plt.savefig(SAVE_DIR / 'densenet121_normal_cnv_v2_confusion_patient.png', dpi=150, bbox_inches='tight')
                plt.show()

                test_patient_df['pred_argmax'] = [CLASS_NAMES[i] for i in patient_preds_argmax]
                test_patient_df['pred_threshold'] = [CLASS_NAMES[i] for i in patient_preds_thr]
                test_patient_df.to_csv(SAVE_DIR / 'densenet121_normal_cnv_v2_patient_predictions.csv', index=False)

                with open(THRESHOLD_JSON, 'w', encoding='utf-8') as f:
                    json.dump({
                        'image_threshold': float(image_threshold),
                        'patient_threshold': float(patient_threshold),
                    }, f, indent=2)

                print('Patient-level ozet kaydedildi.')
                """
            ),
        },
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.19",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
