import json
import textwrap
from pathlib import Path


def src(code: str):
    code = textwrap.dedent(code).strip("\n")
    return [line + "\n" for line in code.splitlines()]


def md(text: str):
    text = textwrap.dedent(text).strip("\n")
    return [line + "\n" for line in text.splitlines()]


def main():
    root = Path(r"C:\Users\yunus\Desktop\bitirmep")
    out_path = root / "OCTA-3CLASS" / "OCTA_EfficientNetB0_Siamese_3sinif.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    helper_path = root / "tools" / "train_octa_siamese_effnetb0.py"
    helper_source = helper_path.read_text(encoding="utf-8")
    marker = "\ndef parse_args():"
    if marker not in helper_source:
        raise RuntimeError(f"Could not find parse_args marker in {helper_path}")
    helper_source = helper_source[: helper_source.index(marker)].rstrip()
    helper_source = (
        helper_source
        + "\n\nprint('Siamese helper siniflari ve fonksiyonlari notebook icinde hazir.')\n"
    )

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": md(
                """
                # OCTA - EfficientNet-B0 Siamese Contrastive | 3 Sinif

                Bu notebook `NORMAL / DR / AMD` siniflari icin EfficientNet-B0 tabanli Siamese/metric-learning deneyidir.

                Amac: ayni siniftaki OCTA goruntulerini embedding uzayinda yakin, farkli siniftakileri uzak konumlandirmak. Ozellikle az hasta bulunan `DR` ve `AMD` siniflari icin class-balanced pair sampling kullanilir.

                Karsilastirmanin adil kalmasi icin mevcut `data/split_3sinif.json` dosyasi okunur; yeni split olusturulmaz.

                Colab'da beklenen Drive yapisi:

                ```text
                MyDrive/bitirme/data/OCTA
                MyDrive/bitirme/data/OCTA.zip  # varsa local cache icin daha hizli kullanilir
                MyDrive/bitirme/data/Textlabels.xlsx
                MyDrive/bitirme/data/split_3sinif.json
                ```

                Colab kullanilirsa veri once `/content/bitirme/data` local cache klasorune kopyalanir. Egitim veriyi local cache'den okur, sonuclar Drive'daki `MyDrive/bitirme/outputs` altina yazilir.

                Notebook tek dosyaliktir; ayrica `.py` dosyasi import etmez.
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(helper_source),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 2: Cihaz, yollar ve sabitler -----------------------------
                from pathlib import Path
                import shutil
                import zipfile
                import torch.optim as optim
                from torch.utils.data import DataLoader

                try:
                    import google.colab  # type: ignore
                    IN_COLAB = True
                except ImportError:
                    IN_COLAB = False

                if IN_COLAB:
                    from google.colab import drive
                    drive.mount('/content/drive')

                    DRIVE_ROOT = Path('/content/drive/MyDrive/bitirme')
                    LOCAL_ROOT = Path('/content/bitirme')
                    DRIVE_DATA = DRIVE_ROOT / 'data'
                    LOCAL_DATA = LOCAL_ROOT / 'data'

                    required_paths = [
                        DRIVE_DATA / 'OCTA',
                        DRIVE_DATA / 'Textlabels.xlsx',
                        DRIVE_DATA / 'split_3sinif.json',
                    ]
                    missing_paths = [path for path in required_paths if not path.exists()]
                    if missing_paths:
                        raise FileNotFoundError(
                            'Drive veri yolu eksik. Beklenen yapi: '
                            'MyDrive/bitirme/data/OCTA, Textlabels.xlsx, split_3sinif.json. '
                            f'Eksik: {missing_paths}'
                        )

                    LOCAL_DATA.mkdir(parents=True, exist_ok=True)

                    FORCE_RECACHE = False
                    local_octa = LOCAL_DATA / 'OCTA'
                    cache_marker = LOCAL_DATA / '.octa_cache_complete'
                    drive_octa_zip = DRIVE_DATA / 'OCTA.zip'

                    if FORCE_RECACHE and local_octa.exists():
                        print('FORCE_RECACHE=True, eski local OCTA cache siliniyor...')
                        shutil.rmtree(local_octa)
                    if FORCE_RECACHE and cache_marker.exists():
                        cache_marker.unlink()

                    if not local_octa.exists() or not cache_marker.exists():
                        if local_octa.exists():
                            print('Eksik/yarim kalmis local OCTA cache temizleniyor...')
                            shutil.rmtree(local_octa)

                        if drive_octa_zip.exists():
                            print('OCTA.zip bulundu; Drive arsivi Colab local cache icine aciliyor...')
                            LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
                            with zipfile.ZipFile(drive_octa_zip, 'r') as zip_ref:
                                zip_ref.extractall(LOCAL_DATA)

                            if not local_octa.exists():
                                nested_octa = LOCAL_DATA / 'data' / 'OCTA'
                                if nested_octa.exists():
                                    shutil.move(str(nested_octa), str(local_octa))
                                    shutil.rmtree(LOCAL_DATA / 'data', ignore_errors=True)

                            if not local_octa.exists():
                                raise FileNotFoundError(
                                    'OCTA.zip acildi ama /content/bitirme/data/OCTA bulunamadi. '
                                    'Zip dosyasinin icinde OCTA klasoru olmali.'
                                )
                        else:
                            print('OCTA.zip bulunamadi; klasor Drive -> Colab local cache kopyalaniyor...')
                            print('Not: cok sayida kucuk dosyada bu islem uzun surebilir.')
                            shutil.copytree(DRIVE_DATA / 'OCTA', local_octa)

                        cache_marker.write_text('complete', encoding='utf-8')
                    else:
                        print('Local OCTA cache zaten var, tekrar kopyalanmadi:', local_octa)

                    for filename in ['Textlabels.xlsx', 'split_3sinif.json']:
                        shutil.copy2(DRIVE_DATA / filename, LOCAL_DATA / filename)

                    ROOT = LOCAL_ROOT
                    OUTPUT_ROOT = DRIVE_ROOT
                else:
                    ROOT = Path(r'C:\\Users\\yunus\\Desktop\\bitirmep')
                    OUTPUT_ROOT = ROOT

                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                if device.type == 'cuda':
                    torch.backends.cudnn.benchmark = True
                    print(f'GPU: {torch.cuda.get_device_name(0)}')
                else:
                    print('UYARI: CPU kullaniliyor; egitim yavas olabilir.')

                OCTA_DIR = ROOT / 'data' / 'OCTA'
                EXCEL_PATH = ROOT / 'data' / 'Textlabels.xlsx'
                SPLIT_PATH = ROOT / 'data' / 'split_3sinif.json'
                SAVE_DIR = OUTPUT_ROOT / 'outputs' / 'efficientnet_b0_siamese_3sinif'
                SAVE_DIR.mkdir(parents=True, exist_ok=True)

                CLASS_NAMES = ['NORMAL', 'DR', 'AMD']
                NUM_CLASSES = len(CLASS_NAMES)
                IMG_SIZE = 224
                BATCH_SIZE = 8
                EVAL_BATCH_SIZE = 16
                NUM_EPOCHS = 30
                PATIENCE = 8
                MAX_LR = 8e-4
                EMBEDDING_DIM = 256
                PAIRS_PER_EPOCH = 16000
                POSITIVE_PROB = 0.5
                CONTRASTIVE_WEIGHT = 1.0
                CLASSIFICATION_WEIGHT = 0.7
                MARGIN = 1.0
                FOCAL_GAMMA = 2.0
                FREEZE_EPOCHS = 2
                SEED = 42
                AMP = (device.type == 'cuda')

                set_seed(SEED)

                print(f'Siniflar: {CLASS_NAMES}')
                print(f'Veri klasoru: {ROOT / "data"}')
                print(f'Ortak split: {SPLIT_PATH}')
                print(f'Cikti klasoru: {SAVE_DIR}')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 3: Veri yukleme - ayni split JSON kullanilir -------------
                train_df, val_df, test_df = build_dataframe(
                    OCTA_DIR,
                    EXCEL_PATH,
                    SPLIT_PATH,
                    CLASS_NAMES,
                )

                print(f'Train: {len(train_df):>6} goruntu | {train_df["patient_id"].nunique()} hasta')
                print(f'Val  : {len(val_df):>6} goruntu | {val_df["patient_id"].nunique()} hasta')
                print(f'Test : {len(test_df):>6} goruntu | {test_df["patient_id"].nunique()} hasta')

                for name, part in [('TRAIN', train_df), ('VAL', val_df), ('TEST', test_df)]:
                    patient_counts = (
                        part.drop_duplicates('patient_id')['disease']
                        .value_counts()
                        .reindex(CLASS_NAMES, fill_value=0)
                    )
                    image_counts = part['disease'].value_counts().reindex(CLASS_NAMES, fill_value=0)
                    print(f'\\n{name} hasta dagilimi:')
                    print(patient_counts)
                    print(f'{name} goruntu dagilimi:')
                    print(image_counts)
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 4: Transform, pair dataset ve dataloader -----------------
                train_transform, eval_transform = make_transforms(IMG_SIZE)
                pin_memory = (device.type == 'cuda')

                pair_dataset = BalancedPairDataset(
                    train_df,
                    transform=train_transform,
                    pairs_per_epoch=PAIRS_PER_EPOCH,
                    positive_prob=POSITIVE_PROB,
                )
                pair_loader = DataLoader(
                    pair_dataset,
                    batch_size=BATCH_SIZE,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=pin_memory,
                )

                train_eval_loader = DataLoader(
                    EyeDataset(train_df, transform=eval_transform),
                    batch_size=EVAL_BATCH_SIZE,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=pin_memory,
                )
                val_loader = DataLoader(
                    EyeDataset(val_df, transform=eval_transform),
                    batch_size=EVAL_BATCH_SIZE,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=pin_memory,
                )
                val_patient_loader = DataLoader(
                    EyeDataset(val_df, transform=eval_transform, return_patient=True),
                    batch_size=EVAL_BATCH_SIZE,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=pin_memory,
                )
                test_patient_loader = DataLoader(
                    EyeDataset(test_df, transform=eval_transform, return_patient=True),
                    batch_size=EVAL_BATCH_SIZE,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=pin_memory,
                )

                print(f'Pair sayisi / epoch: {len(pair_dataset)}')
                print('DataLoader hazir.')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 5: Model, loss, optimizer ve scheduler -------------------
                label_counts = (
                    train_df['label']
                    .value_counts()
                    .sort_index()
                    .reindex(range(NUM_CLASSES), fill_value=0)
                )
                raw_class_weights = len(train_df) / (NUM_CLASSES * np.maximum(label_counts.values, 1))

                # Pair sampler zaten siniflari dengeli ornekliyor. Bu nedenle burada
                # ters frekans agirligini dogrudan kullanmak NORMAL sinifini fazla bastirir.
                # Daha stabil bir classifier yardimci kaybi icin yumusak agirlik kullaniyoruz.
                class_weights = np.array([1.0, 1.20, 1.40], dtype=np.float32)

                print('Ham ters frekans agirliklari (bilgi amacli):')
                for name, weight in zip(CLASS_NAMES, raw_class_weights):
                    print(f'  {name}: {weight:.4f}')
                print('Kullanilan yumusak loss agirliklari:')
                for name, weight in zip(CLASS_NAMES, class_weights):
                    print(f'  {name}: {weight:.4f}')

                model = SiameseEfficientNetB0(
                    num_classes=NUM_CLASSES,
                    embedding_dim=EMBEDDING_DIM,
                    pretrained=True,
                ).to(device)

                class_criterion = FocalLoss(alpha=class_weights, gamma=FOCAL_GAMMA).to(device)

                def freeze_backbone():
                    for name, param in model.named_parameters():
                        if not (name.startswith('embedding.') or name.startswith('classifier.')):
                            param.requires_grad = False

                def unfreeze_backbone():
                    for param in model.parameters():
                        param.requires_grad = True

                freeze_backbone()

                backbone_params = [
                    p for name, p in model.named_parameters()
                    if not (name.startswith('embedding.') or name.startswith('classifier.'))
                ]
                head_params = [
                    p for name, p in model.named_parameters()
                    if name.startswith('embedding.') or name.startswith('classifier.')
                ]

                optimizer = optim.AdamW(
                    [
                        {'params': backbone_params, 'lr': MAX_LR / 20.0},
                        {'params': head_params, 'lr': MAX_LR},
                    ],
                    weight_decay=1e-4,
                )

                scheduler = optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=[MAX_LR / 20.0, MAX_LR],
                    steps_per_epoch=len(pair_loader),
                    epochs=NUM_EPOCHS,
                    pct_start=0.18,
                    anneal_strategy='cos',
                )

                checkpoint_path = SAVE_DIR / 'efficientnet_b0_siamese_best.pth'

                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f'Toplam parametre  : {total_params:,}')
                print(f'Egitilebilir param: {trainable_params:,} (ilk {FREEZE_EPOCHS} epoch backbone donuk)')
                print(f'Checkpoint        : {checkpoint_path}')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 6: Siamese contrastive egitim dongusu --------------------
                history = []
                best_score = -1.0
                best_val_macro_f1 = 0.0
                patience_counter = 0

                print('EGITIM BASLIYOR...')
                print(f'{"Epoch":>5} | {"TrLoss":>8} | {"ValLoss":>8} | {"TrAcc":>7} | {"ValAcc":>7} | {"ValF1":>7} | {"ValBal":>7} | Durum')
                print('-' * 104)

                for epoch in range(1, NUM_EPOCHS + 1):
                    if epoch == FREEZE_EPOCHS + 1:
                        unfreeze_backbone()
                        print(f'  Epoch {epoch}: backbone acildi, fine-tuning basliyor.')

                    train_metrics = train_epoch(
                        model=model,
                        loader=pair_loader,
                        class_criterion=class_criterion,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        device=device,
                        contrastive_weight=CONTRASTIVE_WEIGHT,
                        classification_weight=CLASSIFICATION_WEIGHT,
                        margin=MARGIN,
                        amp=AMP,
                    )

                    val_metrics = evaluate_classifier(
                        model,
                        val_loader,
                        device,
                        NUM_CLASSES,
                        criterion=class_criterion,
                    )
                    improved = val_metrics['score'] > best_score or (
                        np.isclose(val_metrics['score'], best_score)
                        and val_metrics['macro_f1'] > best_val_macro_f1
                    )

                    if improved:
                        best_score = val_metrics['score']
                        best_val_macro_f1 = val_metrics['macro_f1']
                        patience_counter = 0
                        torch.save(
                            {
                                'model_state': model.state_dict(),
                                'classes': CLASS_NAMES,
                                'best_score': best_score,
                                'best_val_macro_f1': best_val_macro_f1,
                            },
                            checkpoint_path,
                        )
                        status = 'BEST'
                    else:
                        patience_counter += 1
                        status = f'wait {patience_counter}/{PATIENCE}'

                    history.append(
                        {
                            'epoch': epoch,
                            'train_loss': round(train_metrics['loss'], 6),
                            'train_class_acc': round(train_metrics['class_acc'], 6),
                            'train_pair_acc': round(train_metrics['pair_acc'], 6),
                            'val_loss': round(val_metrics['loss'], 6),
                            'val_acc': round(val_metrics['acc'], 6),
                            'val_macro_f1': round(val_metrics['macro_f1'], 6),
                            'val_bal_acc': round(val_metrics['bal_acc'], 6),
                            'val_dr_recall': round(val_metrics['dr_recall'], 6),
                            'val_amd_recall': round(val_metrics['amd_recall'], 6),
                            'val_score': round(val_metrics['score'], 6),
                        }
                    )

                    print(
                        f'{epoch:5d} | {train_metrics["loss"]:8.4f} | {val_metrics["loss"]:8.4f} | '
                        f'{train_metrics["class_acc"]*100:6.2f}% | {val_metrics["acc"]*100:6.2f}% | '
                        f'{val_metrics["macro_f1"]:7.4f} | {val_metrics["bal_acc"]:7.4f} | {status}'
                    )

                    if patience_counter >= PATIENCE:
                        print(f'Erken durdurma: {PATIENCE} epoch iyilesme yok.')
                        break

                save_history(SAVE_DIR / 'history.csv', history)
                print('Egitim gecmisi kaydedildi:', SAVE_DIR / 'history.csv')
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 7: Egitim grafikleri ------------------------------------
                import matplotlib.pyplot as plt

                history_df = pd.DataFrame(history)
                epochs_x = history_df['epoch']

                fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                fig.suptitle('EfficientNet-B0 Siamese Contrastive | OCTA 3-Sinif Egitim Sureci', fontsize=14, fontweight='bold')

                axes[0].plot(epochs_x, history_df['train_loss'], label='Train Loss', color='steelblue', linewidth=2)
                axes[0].plot(epochs_x, history_df['val_loss'], label='Val Loss', color='coral', linestyle='--', linewidth=2)
                axes[0].set_title('Loss')
                axes[0].set_xlabel('Epoch')
                axes[0].grid(True, alpha=0.3)
                axes[0].legend()

                axes[1].plot(epochs_x, history_df['train_class_acc'] * 100, label='Train Acc', color='steelblue', linewidth=2)
                axes[1].plot(epochs_x, history_df['val_acc'] * 100, label='Val Acc', color='coral', linestyle='--', linewidth=2)
                axes[1].plot(epochs_x, history_df['train_pair_acc'] * 100, label='Pair Acc', color='slategray', linestyle=':', linewidth=2)
                axes[1].set_title('Accuracy')
                axes[1].set_xlabel('Epoch')
                axes[1].set_ylabel('%')
                axes[1].grid(True, alpha=0.3)
                axes[1].legend()

                axes[2].plot(epochs_x, history_df['val_macro_f1'], label='Val Macro F1', color='seagreen', linewidth=2)
                axes[2].plot(epochs_x, history_df['val_bal_acc'], label='Val Balanced Acc', color='purple', linestyle='--', linewidth=2)
                axes[2].plot(epochs_x, history_df['val_dr_recall'], label='Val DR Recall', color='darkorange', linestyle=':', linewidth=2)
                axes[2].plot(epochs_x, history_df['val_amd_recall'], label='Val AMD Recall', color='crimson', linestyle='-.', linewidth=2)
                axes[2].set_title('Validation Macro Metrikler')
                axes[2].set_xlabel('Epoch')
                axes[2].grid(True, alpha=0.3)
                axes[2].legend()

                plt.tight_layout()
                training_curve_path = SAVE_DIR / 'siamese_training_curves.png'
                plt.savefig(training_curve_path, dpi=150, bbox_inches='tight')
                plt.show()
                print('Egitim grafikleri kaydedildi:', training_curve_path)
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 8: Classifier head ile degerlendirme ---------------------
                checkpoint = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(checkpoint['model_state'])
                model.eval()

                val_classifier_probs, val_classifier_labels, _ = predict_classifier(
                    model,
                    val_patient_loader,
                    device,
                )
                test_classifier_probs, test_labels, _ = predict_classifier(
                    model,
                    test_patient_loader,
                    device,
                )

                classifier_results, _, _ = evaluate_probs(
                    val_df,
                    test_df,
                    val_classifier_probs,
                    val_classifier_labels,
                    test_classifier_probs,
                    test_labels,
                    CLASS_NAMES,
                    SAVE_DIR,
                    prefix='classifier',
                )

                print('CLASSIFIER HEAD - HASTA BAZLI THRESHOLD RAPORU')
                print(classifier_results['patient_threshold_report'])
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 9: Prototype / metric classifier ile degerlendirme -------
                prototypes = compute_prototypes(model, train_eval_loader, device, NUM_CLASSES)
                np.save(SAVE_DIR / 'class_prototypes.npy', prototypes)

                val_proto_probs, val_proto_labels, _ = predict_with_prototypes(
                    model,
                    val_patient_loader,
                    prototypes,
                    device,
                )
                test_proto_probs, test_proto_labels, _ = predict_with_prototypes(
                    model,
                    test_patient_loader,
                    prototypes,
                    device,
                )

                prototype_results, _, _ = evaluate_probs(
                    val_df,
                    test_df,
                    val_proto_probs,
                    val_proto_labels,
                    test_proto_probs,
                    test_proto_labels,
                    CLASS_NAMES,
                    SAVE_DIR,
                    prefix='prototype',
                )

                print('PROTOTYPE METRIC - HASTA BAZLI THRESHOLD RAPORU')
                print(prototype_results['patient_threshold_report'])
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 10: Performans metrik tablosu ---------------------------
                metrics_summary = pd.DataFrame(
                    classifier_results['metrics_rows'] + prototype_results['metrics_rows']
                )

                preferred_cols = [
                    'model',
                    'level',
                    'decision',
                    'accuracy',
                    'balanced_accuracy',
                    'macro_precision',
                    'macro_recall',
                    'macro_f1',
                    'macro_auc_ovr',
                    'normal_recall',
                    'dr_recall',
                    'amd_recall',
                    'normal_f1',
                    'dr_f1',
                    'amd_f1',
                ]
                existing_cols = [col for col in preferred_cols if col in metrics_summary.columns]
                metrics_summary = metrics_summary[existing_cols]

                metrics_summary_path = SAVE_DIR / 'metrics_summary.csv'
                metrics_summary.to_csv(metrics_summary_path, index=False)

                print('Performans metrik tablosu kaydedildi:', metrics_summary_path)
                display(metrics_summary.round(4))
                """
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src(
                """
                # -- HUCRE 11: Rapor dosyasi ve kisa ozet ---------------------------
                report_path = SAVE_DIR / 'test_report.txt'
                write_reports(
                    report_path,
                    CLASS_NAMES,
                    classifier_results,
                    prototype_results,
                )

                print('Rapor kaydedildi:', report_path)
                print('Classifier image confusion matrix:', SAVE_DIR / 'classifier_confusion_matrix_image.png')
                print('Classifier patient confusion matrix:', SAVE_DIR / 'classifier_confusion_matrix_patient.png')
                print('Prototype image confusion matrix:', SAVE_DIR / 'prototype_confusion_matrix_image.png')
                print('Prototype patient confusion matrix:', SAVE_DIR / 'prototype_confusion_matrix_patient.png')
                print('Hasta tahmin CSV dosyalari:')
                print(' -', SAVE_DIR / 'classifier_patient_predictions.csv')
                print(' -', SAVE_DIR / 'prototype_patient_predictions.csv')

                from IPython.display import Image as IPyImage, display

                print('\\nClassifier head - image-level CM')
                display(IPyImage(filename=str(SAVE_DIR / 'classifier_confusion_matrix_image.png')))
                print('Classifier head - patient-level CM')
                display(IPyImage(filename=str(SAVE_DIR / 'classifier_confusion_matrix_patient.png')))
                print('Prototype metric - image-level CM')
                display(IPyImage(filename=str(SAVE_DIR / 'prototype_confusion_matrix_image.png')))
                print('Prototype metric - patient-level CM')
                display(IPyImage(filename=str(SAVE_DIR / 'prototype_confusion_matrix_patient.png')))
                """
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": md(
                """
                ## Raporda Kullanilabilecek Kisa Aciklama

                Bu deneyde EfficientNet-B0 omurgasi Siamese/contrastive learning yapisinda egitildi. Ayni sinifa ait OCTA goruntulerinin embedding uzayinda yakin, farkli siniflara ait goruntulerin uzak olmasi hedeflendi. Sinif dengesizliginin etkisini azaltmak icin her epoch'ta class-balanced pozitif ve negatif goruntu ciftleri uretildi. Model, mevcut calismalarla adil karsilastirma yapilabilmesi icin ayni hasta bazli `split_3sinif.json` ayrimi uzerinde degerlendirildi. Nihai sonuclar hem goruntu bazli hem hasta bazli olarak, classifier head ve prototype metric karar mekanizmalari ile raporlandi.
                """
            ),
        },
    ]

    notebook = {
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
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
