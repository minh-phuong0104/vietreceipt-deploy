"""Optional local Paddle environments, with explicit model directories only."""

import json
import os
from pathlib import Path
import sys
import traceback
from functools import lru_cache
from uuid import uuid4
from .config import CFG, path

FAST = False


@lru_cache
def reader():
    sys.path.insert(0, str(path("header") / "pipeline"))
    from ai.document_reader import DocumentReader, ReaderConfig
    from ai.ocr.pipeline import verify_runtime_versions, OCRPipeline

    verify_runtime_versions()
    from paddleocr import PaddleOCR

    root = path("reader_models")

    def engine():
        return PaddleOCR(
            lang="vi",
            ocr_version="PP-OCRv3",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            device="cpu",
            text_detection_model_dir=str(root / CFG["reader_det"]),
            text_recognition_model_dir=str(root / CFG["reader_rec"]),
        )

    return DocumentReader(
        config=ReaderConfig(orientation="none", max_bytes=128 * 1024**2),
        ocr=OCRPipeline(engine_factory=engine),
    )


@lru_cache
def footer_engine(accelerated=True):
    from paddle_runtime import DETECTION_MODEL, RECOGNITION_MODEL

    if os.name == "nt":
        import torch  # noqa: F401 - load Windows runtime DLLs before PaddleX
    from paddleocr import PaddleOCR

    root = path("footer_models")
    return PaddleOCR(
        device="cpu",
        cpu_threads=CFG["paddle_threads"],
        enable_mkldnn=accelerated,
        mkldnn_cache_capacity=4,
        text_detection_model_name=DETECTION_MODEL,
        text_recognition_model_name=RECOGNITION_MODEL,
        text_detection_model_dir=str(root / DETECTION_MODEL),
        text_recognition_model_dir=str(root / RECOGNITION_MODEL),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def configure_footer():
    root = path("footer")
    sys.path[:0] = [str(root), str(root / "bundles/footer"), str(root / "vietocr-base")]
    os.environ["OMP_NUM_THREADS"] = str(CFG["paddle_threads"])


def dispatch(action, image=None, **kwargs):
    if action == "ready":
        footer_engine(FAST)
        return True
    if action == "reader":
        return reader().process(
            Path(image), content_type="image/png", receipt_id=uuid4(), ocr_run_id=uuid4()
        )
    if action == "footer":
        engine = footer_engine(FAST)
        from paddle_footer import read_footer

        from footer_layout import group_rows, line_box

        from tempfile import TemporaryDirectory
        from PIL import Image

        with Image.open(image) as source:
            width, height = source.size
            max_side = CFG.get("footer_max_side", 1800)
            roi = kwargs.get("roi")
            if roi is not None:
                import numpy as np
                from paddle_runtime import predict_region
                from footer_layout import locate_footer, merge_footer_lines

                crop = source.crop(roi).convert("RGB")
                crop.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                prediction = predict_region(engine, np.asarray(crop)[:, :, ::-1].copy(), roi)
                full_lines = prediction["lines"]
                region = locate_footer(full_lines, (height, width))
                lines = merge_footer_lines(full_lines, [], region) if region else []
                result = dict(
                    box=None if region is None else region.box,
                    method=None if region is None else region.method,
                    row_geometry=group_rows(lines)[1:],
                    lines=lines,
                    full_lines=full_lines,
                    layout_input_shape=prediction["ocr_input_shape"],
                    footer_seconds=prediction["wall_s"],
                    text="",
                )
            elif max(width, height) <= max_side:
                result = read_footer(engine, Path(image), show_full=True)
            else:
                with TemporaryDirectory() as folder:
                    source.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                    scan = Path(folder) / "footer-scan.png"
                    source.save(scan, compress_level=1)
                    result = read_footer(engine, scan, show_full=True)
                    sx, sy = width / source.width, height / source.height
                for section in ("lines", "full_lines"):
                    result[section] = [
                        {**line, "poly": [[x * sx, y * sy] for x, y in line["poly"]]}
                        for line in result[section]
                    ]
                if result["box"] is not None:
                    x, y, right, bottom = result["box"]
                    result["box"] = [x * sx, y * sy, right * sx, bottom * sy]
                if result["row_geometry"] is not None:
                    row_height, slope = result["row_geometry"]
                    result["row_geometry"] = [row_height * sy, slope * sy / sx]
        result["backend"] = "onednn" if FAST else "paddle"
        result["threads"] = CFG["paddle_threads"]
        result["coordinate_system"] = "page_pixels_xyxy"
        result["page_rows"] = []
        for row in group_rows(result["full_lines"])[0]:
            bounds = [line_box(line) for line in row["members"]]
            box = [float(fn(b[i] for b in bounds)) for i, fn in enumerate((min, min, max, max))]
            result["page_rows"].append({"bbox": box, "text": row["text"]})
        return result
    raise ValueError(action)


if __name__ == "__main__":
    pipe = sys.stdout
    sys.stdout = sys.stderr
    FAST = sys.argv[1] == "onednn"
    if sys.argv[1] in ("onednn", "plain"):
        configure_footer()
        try:
            footer_engine(FAST)
        except Exception:
            traceback.print_exc()  # Actual request will report the failure via IPC.
    for msg in sys.stdin:
        try:
            response = json.dumps(dict(result=dispatch(**json.loads(msg))), allow_nan=False)
        except Exception as e:
            traceback.print_exc()
            response = json.dumps(dict(error=str(e)))
        print(response, file=pipe, flush=True)
