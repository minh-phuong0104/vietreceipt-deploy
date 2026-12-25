"""Stage only the private, offline runtime for Modal. Never copy an input or report."""

import argparse
import shutil
from pathlib import Path

TERMINAL = "models/footer-integration/output/vietreceipt-terminal"
KIE = "models/kie/header/kie/models"
RULES = (
    "deploy/vie.traineddata",
    "models/header/checkpoint-ocr/**/*.py",
    "models/header/pp-layout-adapter/region_rules.py",
    "models/kie/run_header_kie.py",
    "models/kie/header/kie/*.py",
    "models/kie/header/ocr_recovery/*.py",
    f"{KIE}/**/*.safetensors",
    f"{KIE}/**/*.npz",
    f"{KIE}/pretrained/*.json",
    f"{KIE}/header-*/adaptation.json",
    f"{KIE}/header-*/**/training.json",
    f"{KIE}/header-*/**/context.json",
    f"{KIE}/header-*/lexical.json",
    f"{KIE}/header-*/*calibration.json",
    "models/table/table_ocr/*.py",
    "models/table/table_ocr/runs/official_to_table/best.pth",
    "models/table/models/finetuned/tatr/best_model/*.json",
    "models/table/models/finetuned/tatr/best_model/*.safetensors",
    "models/table/models/text_detection/*.onnx",
    "models/table/models/ocr/**/*.py",
    "models/table/models/ocr/**/*.yml",
    f"{TERMINAL}/*.py",
    f"{TERMINAL}/bundles/**/*.py",
    f"{TERMINAL}/bundles/footer_classifier/model*.json",
    f"{TERMINAL}/bundles/footer_vietocr/*decoder.pth",
    f"{TERMINAL}/bundles/footer_vietocr/*decoder.json",
    f"{TERMINAL}/bundles/HEADER-CHECKPOINT-TICH-HOP/models/vietocr-pos/checkpoint.*",
    f"{TERMINAL}/bundles/HEADER-CHECKPOINT-TICH-HOP/models/vietocr-pos/*.yml",
    f"{TERMINAL}/footer-paddle-cache/official_models/*/inference.*",
    f"{TERMINAL}/footer-paddle-cache/official_models/*/config.json",
)
ALLOWED = {
    ".py",
    ".json",
    ".npz",
    ".onnx",
    ".safetensors",
    ".pth",
    ".yml",
    ".pdiparams",
    ".traineddata",
}


def stage(source, target):
    if target.exists():
        raise FileExistsError(
            "Choose a new empty staging path to avoid including unrelated files"
        )
    files = set()
    for rule in RULES:
        matches = list(source.glob(rule))
        if not matches:
            raise FileNotFoundError(rule)
        for path in matches:
            if not path.resolve().is_relative_to(source) or path.suffix not in ALLOWED:
                raise ValueError(path)
            files.add(path)
    for path in sorted(files):
        dest = target / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    print(len(files), "files,", sum(p.stat().st_size for p in files), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.source.resolve(), args.target.resolve())
