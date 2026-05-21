from __future__ import annotations

import base64
import json
import math
import shutil
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"C:\Users\yunus\Desktop\bitirmep")
ASSET_DIR = ROOT / "report_assets"
BUILD_DIR = ROOT / "_docx_build"
DOCX_PATH = ROOT / "OCT_OCTA_3sinif_rapor.docx"

EMU_PER_INCH = 914400


NOTEBOOK_IMAGE_MAP = [
    {
        "path": ROOT / "OCTA-densenet-3class.ipynb",
        "cell_index": 9,
        "output_name": "octa_densenet121_confusion_matrix.png",
    },
    {
        "path": ROOT / "OCTA-effnetb0-3classv3.ipynb",
        "cell_index": 9,
        "output_name": "octa_efficientnetb0_confusion_matrix.png",
    },
    {
        "path": ROOT / "OCTA_ResNet18_3sinif_final.ipynb",
        "cell_index": 11,
        "output_name": "octa_resnet18_image_confusion_matrix.png",
    },
    {
        "path": ROOT / "OCTA_ResNet18_3sinif_final.ipynb",
        "cell_index": 12,
        "output_name": "octa_resnet18_patient_confusion_matrix.png",
    },
    {
        "path": ROOT / "OCT_DenseNet121_3sinif.ipynb",
        "cell_index": 10,
        "output_name": "oct_densenet121_confusion_matrix.png",
    },
    {
        "path": ROOT / "OCT_EfficientNetB3_3sinif_v4.ipynb",
        "cell_index": 10,
        "output_name": "oct_efficientnetb3_confusion_matrix.png",
    },
    {
        "path": ROOT / "OCT_ResNet18_3sinif.ipynb",
        "cell_index": 10,
        "output_name": "oct_resnet18_confusion_matrix.png",
    },
]


DATA_SUMMARY = [
    ["Alan", "Deger"],
    ["Toplam hasta", "195"],
    ["NORMAL", "160"],
    ["DR", "29"],
    ["AMD", "6"],
    ["Train hasta", "132"],
    ["Val hasta", "24"],
    ["Test hasta", "39"],
    ["Train goruntu", "40,128"],
    ["Val goruntu", "7,296"],
    ["Test goruntu", "11,856"],
]


OCTA_SUMMARY = [
    [
        "Model",
        "Image Acc",
        "Image Macro-F1",
        "Image Bal Acc",
        "Macro AUC",
        "Patient Acc",
        "Patient Macro-F1",
        "Patient Bal Acc",
    ],
    ["DenseNet121", "0.9231", "0.8329", "0.8890", "-", "0.9744", "0.9646", "0.9444"],
    ["EfficientNetB0", "0.9250", "0.8068", "0.9101", "-", "0.9487", "0.8482", "0.9340"],
    ["ResNet18", "0.9100", "0.7834", "0.8550", "0.9143", "0.9231", "0.8068", "0.8785"],
]


OCT_SUMMARY = [
    ["Model", "Overall Acc", "Balanced Acc", "Macro AUC", "Not"],
    ["DenseNet121", "0.9303", "0.8505", "0.9361", "Threshold + TTA"],
    ["EfficientNetB3", "0.9320", "0.8950", "0.9791", "En guclu OCT sonucu"],
    ["ResNet18", "0.9303", "0.8505", "0.9361", "DenseNet ile ayni kayit"],
]


def ensure_dirs() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    (BUILD_DIR / "_rels").mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "docProps").mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "word" / "_rels").mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "word" / "media").mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\DejaVuSans-Bold.ttf" if bold else r"C:\Windows\Fonts\DejaVuSans.ttf",
    ]
    for path in candidates:
        p = Path(path)
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def extract_notebook_png(notebook_path: Path, cell_index: int, output_name: str) -> Path:
    with notebook_path.open("r", encoding="utf-8") as fh:
        nb = json.load(fh)

    cell = nb["cells"][cell_index]
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        png = data.get("image/png")
        if png:
            payload = "".join(png) if isinstance(png, list) else png
            out_path = ASSET_DIR / output_name
            out_path.write_bytes(base64.b64decode(payload))
            return out_path

    raise RuntimeError(f"PNG output not found: {notebook_path.name} cell {cell_index}")


def wrap_cell(text: str, width: int) -> list[str]:
    if not text:
        return [""]
    wrapped = textwrap.wrap(text, width=width, break_long_words=False, replace_whitespace=False)
    return wrapped or [text]


def render_table_image(rows: list[list[str]], title: str, filename: str) -> Path:
    title_font = load_font(30, bold=True)
    header_font = load_font(20, bold=True)
    body_font = load_font(18, bold=False)

    padding_x = 20
    padding_y = 16
    title_h = 70
    line_gap = 8
    border = 2

    col_count = len(rows[0])
    col_wrap = []
    for c in range(col_count):
        max_len = max(len(str(row[c])) for row in rows)
        wrap_w = 12 if max_len < 12 else min(max_len, 24)
        col_wrap.append(wrap_w)

    wrapped_rows = []
    col_widths = [0] * col_count
    row_heights = []

    for r, row in enumerate(rows):
        wrapped_row = []
        max_height = 0
        for c, cell in enumerate(row):
            lines = wrap_cell(str(cell), col_wrap[c])
            wrapped_row.append(lines)
            font = header_font if r == 0 else body_font
            widths = []
            heights = []
            for line in lines:
                bbox = font.getbbox(line or " ")
                widths.append(bbox[2] - bbox[0])
                heights.append(bbox[3] - bbox[1])
            content_w = max(widths) if widths else 0
            content_h = sum(heights) + max(0, len(lines) - 1) * line_gap
            col_widths[c] = max(col_widths[c], content_w + 2 * padding_x)
            max_height = max(max_height, content_h + 2 * padding_y)
        wrapped_rows.append(wrapped_row)
        row_heights.append(max_height)

    img_w = sum(col_widths) + border * (col_count + 1)
    img_h = title_h + sum(row_heights) + border * (len(rows) + 1) + 30

    image = Image.new("RGB", (img_w, img_h), "white")
    draw = ImageDraw.Draw(image)

    title_bbox = title_font.getbbox(title)
    title_w = title_bbox[2] - title_bbox[0]
    draw.text(((img_w - title_w) / 2, 15), title, fill="#111827", font=title_font)

    y = title_h
    for r, row in enumerate(wrapped_rows):
        x = 0
        for c, lines in enumerate(row):
            cell_w = col_widths[c]
            cell_h = row_heights[r]
            fill = "#dbeafe" if r == 0 else ("#f8fafc" if r % 2 else "#eef2ff")
            draw.rectangle([x, y, x + cell_w + border, y + cell_h + border], fill=fill, outline="#475569", width=border)
            font = header_font if r == 0 else body_font

            line_heights = []
            line_widths = []
            for line in lines:
                bbox = font.getbbox(line or " ")
                line_widths.append(bbox[2] - bbox[0])
                line_heights.append(bbox[3] - bbox[1])

            content_h = sum(line_heights) + max(0, len(lines) - 1) * line_gap
            current_y = y + (cell_h - content_h) / 2
            for idx, line in enumerate(lines):
                current_x = x + (cell_w - line_widths[idx]) / 2
                draw.text((current_x, current_y), line, fill="#111827", font=font)
                current_y += line_heights[idx] + line_gap
            x += cell_w + border
        y += row_heights[r] + border

    out_path = ASSET_DIR / filename
    image.save(out_path)
    return out_path


def paragraph_xml(text: str, bold: bool = False, size_half_points: int = 22, center: bool = False) -> str:
    ppr = "<w:pPr><w:jc w:val=\"center\"/></w:pPr>" if center else ""
    rpr = f"<w:rPr>{'<w:b/>' if bold else ''}<w:sz w:val=\"{size_half_points}\"/></w:rPr>"
    return f"<w:p>{ppr}<w:r>{rpr}<w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r></w:p>"


def image_paragraph_xml(rid: str, name: str, cx: int, cy: int, docpr_id: int) -> str:
    return (
        "<w:p><w:r><w:drawing>"
        "<wp:inline distT=\"0\" distB=\"0\" distL=\"0\" distR=\"0\" "
        "xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\">"
        f"<wp:extent cx=\"{cx}\" cy=\"{cy}\"/>"
        f"<wp:docPr id=\"{docpr_id}\" name=\"{escape(name)}\"/>"
        "<a:graphic xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\">"
        "<a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">"
        "<pic:pic xmlns:pic=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">"
        "<pic:nvPicPr>"
        f"<pic:cNvPr id=\"0\" name=\"{escape(name)}\"/>"
        "<pic:cNvPicPr/>"
        "</pic:nvPicPr>"
        "<pic:blipFill>"
        f"<a:blip r:embed=\"{rid}\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"/>"
        "<a:stretch><a:fillRect/></a:stretch>"
        "</pic:blipFill>"
        "<pic:spPr>"
        f"<a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"{cx}\" cy=\"{cy}\"/></a:xfrm>"
        "<a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom>"
        "</pic:spPr>"
        "</pic:pic>"
        "</a:graphicData>"
        "</a:graphic>"
        "</wp:inline>"
        "</w:drawing></w:r></w:p>"
    )


def page_break_xml() -> str:
    return "<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>"


def image_size_emu(image_path: Path, width_inches: float) -> tuple[int, int]:
    with Image.open(image_path) as img:
        width_px, height_px = img.size
    cx = int(width_inches * EMU_PER_INCH)
    cy = int(cx * (height_px / width_px))
    return cx, cy


def write_static_docx_files() -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""
    (BUILD_DIR / "[Content_Types].xml").write_text(content_types, encoding="utf-8")

    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""
    (BUILD_DIR / "_rels" / ".rels").write_text(rels, encoding="utf-8")

    now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    core = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>OCT ve OCTA 3 Sinifli Siniflandirma Raporu</dc:title>
  <dc:creator>Codex</dc:creator>
  <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>"""
    (BUILD_DIR / "docProps" / "core.xml").write_text(core, encoding="utf-8")

    app = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft Office Word</Application>
</Properties>"""
    (BUILD_DIR / "docProps" / "app.xml").write_text(app, encoding="utf-8")


def build_document(images: list[dict[str, object]]) -> None:
    rel_entries = []
    body_parts = []

    body_parts.append(paragraph_xml("OCT ve OCTA 3 Sinifli Siniflandirma Raporu", bold=True, size_half_points=32, center=True))
    body_parts.append(paragraph_xml("Hazirlama tarihi: 17.04.2026", size_half_points=20, center=True))
    body_parts.append(paragraph_xml(""))

    body_parts.append(paragraph_xml("1. Calisma Kapsami", bold=True, size_half_points=28))
    body_parts.append(
        paragraph_xml(
            "Bu belge, NORMAL, DR ve AMD siniflari icin yapilan OCTA ve OCT deneylerinin mevcut sonuc ozetini, "
            "metric tablolarini ve confusion matrix gorsellerini icerir."
        )
    )

    body_parts.append(paragraph_xml("2. Veri Ozeti", bold=True, size_half_points=28))

    docpr_id = 1
    for idx, item in enumerate(images, start=1):
        image_path = Path(item["path"])
        rid = f"rId{idx}"
        target_name = f"image{idx}{image_path.suffix.lower()}"
        shutil.copyfile(image_path, BUILD_DIR / "word" / "media" / target_name)
        rel_entries.append(
            f"<Relationship Id=\"{rid}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" Target=\"media/{target_name}\"/>"
        )

        cx, cy = image_size_emu(image_path, float(item["width_inches"]))
        if item.get("page_break_before"):
            body_parts.append(page_break_xml())
        body_parts.append(paragraph_xml(str(item["heading"]), bold=True, size_half_points=28))
        if item.get("intro"):
            body_parts.append(paragraph_xml(str(item["intro"])))
        body_parts.append(image_paragraph_xml(rid, image_path.name, cx, cy, docpr_id))
        body_parts.append(paragraph_xml(str(item["caption"]), size_half_points=18, center=True))
        docpr_id += 1

    body_parts.append(paragraph_xml("5. Genel Degerlendirme", bold=True, size_half_points=28))
    for line in [
        "- OCTA icin en guclu aday: DenseNet121",
        "- OCT icin en guclu aday: EfficientNetB3",
        "- Ana sinirlilik: ciddi sinif dengesizligi ve AMD hasta sayisinin dusuk olmasi",
        "- Sunumda accuracy ile birlikte macro-F1 ve balanced accuracy verilmelidir",
        "- DenseNet121 ve ResNet18 OCT notebooklarindaki ayni nihai skorlar tekrar kontrol edilmelidir",
    ]:
        body_parts.append(paragraph_xml(line))

    sect_pr = (
        "<w:sectPr>"
        "<w:pgSz w:w=\"12240\" w:h=\"15840\"/>"
        "<w:pgMar w:top=\"1440\" w:right=\"1440\" w:bottom=\"1440\" w:left=\"1440\" w:header=\"708\" w:footer=\"708\" w:gutter=\"0\"/>"
        "</w:sectPr>"
    )

    document_xml = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<w:document xmlns:wpc=\"http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas\" "
        "xmlns:mc=\"http://schemas.openxmlformats.org/markup-compatibility/2006\" "
        "xmlns:o=\"urn:schemas-microsoft-com:office:office\" "
        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" "
        "xmlns:m=\"http://schemas.openxmlformats.org/officeDocument/2006/math\" "
        "xmlns:v=\"urn:schemas-microsoft-com:vml\" "
        "xmlns:wp14=\"http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing\" "
        "xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\" "
        "xmlns:w10=\"urn:schemas-microsoft-com:office:word\" "
        "xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\" "
        "xmlns:w14=\"http://schemas.microsoft.com/office/word/2010/wordml\" "
        "xmlns:wpg=\"http://schemas.microsoft.com/office/word/2010/wordprocessingGroup\" "
        "xmlns:wpi=\"http://schemas.microsoft.com/office/word/2010/wordprocessingInk\" "
        "xmlns:wne=\"http://schemas.microsoft.com/office/2006/wordml\" "
        "xmlns:wps=\"http://schemas.microsoft.com/office/word/2010/wordprocessingShape\" "
        "mc:Ignorable=\"w14 wp14\">"
        "<w:body>"
        + "".join(body_parts)
        + sect_pr
        + "</w:body></w:document>"
    )
    (BUILD_DIR / "word" / "document.xml").write_text(document_xml, encoding="utf-8")

    doc_rels = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        + "".join(rel_entries)
        + "</Relationships>"
    )
    (BUILD_DIR / "word" / "_rels" / "document.xml.rels").write_text(doc_rels, encoding="utf-8")


def package_docx() -> None:
    if DOCX_PATH.exists():
        DOCX_PATH.unlink()
    with zipfile.ZipFile(DOCX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in BUILD_DIR.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(BUILD_DIR).as_posix()
                zf.write(file_path, arcname)


def main() -> None:
    ensure_dirs()

    extracted = {}
    for item in NOTEBOOK_IMAGE_MAP:
        extracted[item["output_name"]] = extract_notebook_png(
            notebook_path=item["path"],
            cell_index=item["cell_index"],
            output_name=item["output_name"],
        )

    data_summary_path = render_table_image(DATA_SUMMARY, "Veri ve Split Ozeti", "data_summary_table.png")
    octa_summary_path = render_table_image(OCTA_SUMMARY, "OCTA Ozet Metric Tablosu", "octa_summary_metrics.png")
    oct_summary_path = render_table_image(OCT_SUMMARY, "OCT Ozet Metric Tablosu", "oct_summary_metrics.png")

    write_static_docx_files()
    image_sequence = [
        {
            "heading": "2.1 Veri ve Split Tablosu",
            "intro": "Tum 3 sinifli deneylerde ayni hasta bazli split yapisi kullanilmistir.",
            "path": data_summary_path,
            "caption": "Sekil 1. Veri ve split ozeti.",
            "width_inches": 4.9,
        },
        {
            "heading": "3. OCTA Sonuclari",
            "intro": "OCTA tarafinda hasta bazli en guclu sonuc DenseNet121 ile elde edilmistir.",
            "path": octa_summary_path,
            "caption": "Sekil 2. OCTA ozet metric tablosu.",
            "width_inches": 7.0,
        },
        {
            "heading": "3.1 OCTA DenseNet121",
            "path": extracted["octa_densenet121_confusion_matrix.png"],
            "caption": "Sekil 3. OCTA DenseNet121 image-level confusion matrix.",
            "width_inches": 6.0,
        },
        {
            "heading": "3.2 OCTA EfficientNetB0",
            "path": extracted["octa_efficientnetb0_confusion_matrix.png"],
            "caption": "Sekil 4. OCTA EfficientNetB0 image-level confusion matrix.",
            "width_inches": 6.0,
        },
        {
            "heading": "3.3 OCTA ResNet18 Image-Level",
            "path": extracted["octa_resnet18_image_confusion_matrix.png"],
            "caption": "Sekil 5. OCTA ResNet18 image-level confusion matrix.",
            "width_inches": 6.0,
        },
        {
            "heading": "3.4 OCTA ResNet18 Patient-Level",
            "path": extracted["octa_resnet18_patient_confusion_matrix.png"],
            "caption": "Sekil 6. OCTA ResNet18 patient-level confusion matrix.",
            "width_inches": 6.0,
        },
        {
            "heading": "4. OCT Sonuclari",
            "intro": "Mevcut kayitlara gore OCT modalitesinde en iyi sonuc EfficientNetB3 ile alinmistir.",
            "path": oct_summary_path,
            "caption": "Sekil 7. OCT ozet metric tablosu.",
            "width_inches": 6.6,
            "page_break_before": True,
        },
        {
            "heading": "4.1 OCT DenseNet121",
            "path": extracted["oct_densenet121_confusion_matrix.png"],
            "caption": "Sekil 8. OCT DenseNet121 confusion matrix.",
            "width_inches": 6.0,
        },
        {
            "heading": "4.2 OCT EfficientNetB3",
            "path": extracted["oct_efficientnetb3_confusion_matrix.png"],
            "caption": "Sekil 9. OCT EfficientNetB3 confusion matrix.",
            "width_inches": 6.0,
        },
        {
            "heading": "4.3 OCT ResNet18",
            "path": extracted["oct_resnet18_confusion_matrix.png"],
            "caption": "Sekil 10. OCT ResNet18 confusion matrix.",
            "width_inches": 6.0,
        },
    ]

    build_document(image_sequence)
    package_docx()
    print(f"Created: {DOCX_PATH}")
    print(f"Assets: {ASSET_DIR}")


if __name__ == "__main__":
    main()
