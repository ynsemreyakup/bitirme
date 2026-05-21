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
    source_path = root / "OCTA-3CLASS" / "OCTA_EfficientNetB0_Siamese_3sinif.ipynb"
    out_path = root / "OCTA-3CLASS" / "OCTA_EfficientNetB0_Siamese_3sinif_VSCode.ipynb"

    notebook = json.loads(source_path.read_text(encoding="utf-8"))

    notebook["cells"][0]["source"] = md(
        """
        # OCTA - EfficientNet-B0 Siamese Contrastive | 3 Sinif | VS Code Local

        Bu notebook VS Code / lokal Jupyter icin hazirlanmistir.

        Veri dogrudan lokal proje klasorunden okunur:

        ```text
        C:\\Users\\yunus\\Desktop\\bitirmep\\data\\OCTA
        C:\\Users\\yunus\\Desktop\\bitirmep\\data\\Textlabels.xlsx
        C:\\Users\\yunus\\Desktop\\bitirmep\\data\\split_3sinif.json
        ```

        Sonuclar lokal `outputs/efficientnet_b0_siamese_3sinif_vscode_stable` klasorune yazilir.

        Colab/Drive/cache kodu yoktur. Notebook tek dosyaliktir; ayrica `.py` dosyasi import etmez.
        """
    )

    notebook["cells"][2]["source"] = src(
        """
        # -- HUCRE 2: Cihaz, lokal yollar ve GTX 1650 icin sabitler ----------
        from pathlib import Path
        import torch.optim as optim
        from torch.utils.data import DataLoader

        ROOT = Path(r'C:\\Users\\yunus\\Desktop\\bitirmep')
        OUTPUT_ROOT = ROOT

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            print(f'GPU: {torch.cuda.get_device_name(0)}')
            try:
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                print(f'GPU VRAM: {total_vram_gb:.1f} GB')
            except Exception:
                pass
        else:
            print('UYARI: CPU kullaniliyor; egitim cok yavas olur.')

        OCTA_DIR = ROOT / 'data' / 'OCTA'
        EXCEL_PATH = ROOT / 'data' / 'Textlabels.xlsx'
        SPLIT_PATH = ROOT / 'data' / 'split_3sinif.json'
        SAVE_DIR = OUTPUT_ROOT / 'outputs' / 'efficientnet_b0_siamese_3sinif_vscode_stable'
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

        required_paths = [OCTA_DIR, EXCEL_PATH, SPLIT_PATH]
        missing_paths = [path for path in required_paths if not path.exists()]
        if missing_paths:
            raise FileNotFoundError(f'Eksik veri yolu/dosyasi: {missing_paths}')

        CLASS_NAMES = ['NORMAL', 'DR', 'AMD']
        NUM_CLASSES = len(CLASS_NAMES)
        IMG_SIZE = 224

        # Daha guclu lokal deneme ayarlari.
        # CUDA out of memory alirsan BATCH_SIZE=4 ve EVAL_BATCH_SIZE=8 yap.
        BATCH_SIZE = 8
        EVAL_BATCH_SIZE = 16
        NUM_EPOCHS = 30
        PATIENCE = 8
        MAX_LR = 5e-4
        EMBEDDING_DIM = 256
        PAIRS_PER_EPOCH = 16000
        POSITIVE_PROB = 0.5
        CONTRASTIVE_WEIGHT = 0.5
        CLASSIFICATION_WEIGHT = 1.0
        MARGIN = 1.0
        FOCAL_GAMMA = 1.5
        FREEZE_EPOCHS = 2
        SEED = 42
        AMP = (device.type == 'cuda')

        set_seed(SEED)

        print(f'Siniflar: {CLASS_NAMES}')
        print(f'Veri klasoru: {ROOT / "data"}')
        print(f'Ortak split: {SPLIT_PATH}')
        print(f'Cikti klasoru: {SAVE_DIR}')
        print(f'Batch: {BATCH_SIZE} | Eval batch: {EVAL_BATCH_SIZE} | Pairs/epoch: {PAIRS_PER_EPOCH}')
        """
    )

    out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
