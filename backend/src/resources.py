from .config import path, CFG


def missing():
    groups = {
        "reader": [path("header") / "pipeline/schemas/ocr-result.schema.json"],
        "layout": [
            path("layout") / f
            for f in ("model.safetensors", "config.json", "preprocessor_config.json")
        ],
        "header_ocr": [
            path("header_ocr") / f
            for f in ("checkpoint.pth", "checkpoint.json", "base.yml", "vgg-seq2seq.yml")
        ],
        "footer_ocr": [path("footer_python")],
    }
    for key, root, names in [
        ("reader", path("reader_models"), [CFG["reader_det"], CFG["reader_rec"]]),
        (
            "footer_ocr",
            path("footer_models"),
            ["PP-OCRv5_server_det", "latin_PP-OCRv5_mobile_rec"],
        ),
    ]:
        for name in names:
            files = ["inference.yml", "inference.pdiparams"]
            if not (root / name / "inference.pdmodel").exists():
                files.append("inference.json")
            groups[key].extend(root / name / f for f in files)
    return {
        k: [str(f) for f in v if not f.is_file()]
        for k, v in groups.items()
        if any(not f.is_file() for f in v)
    }
