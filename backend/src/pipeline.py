from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from PIL import Image
from . import layout, footer, schema, table
from .config import CFG
from .model_manager import Manager
from .preprocessing import prepare
from .resources import missing
from .foreign_receipt import read_foreign_footer, read_fuel_items
from .preprocessing import corners
from .reader import read_page
from .validation import validate


class Pipeline:
    def __init__(self, device=None):
        self.models = Manager(device)

    def predict(self, data, name):
        queued = perf_counter()
        with self.models.lock:
            delay = perf_counter() - queued
            with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=2) as pool:
                result = self._run(data, Path(name).name, Path(folder), pool)
            result["queue_time_ms"] = round(delay * 1000, 2)
            result["total_time_ms"] = round((perf_counter() - queued) * 1000, 2)
            return result

    def preload(self):
        with self.models.lock:
            gaps = missing()
            required = {"header_kie", "table", "footer_kie"} & gaps.keys()
            if required:
                raise FileNotFoundError({key: gaps[key] for key in sorted(required)})
            self.models.get("worker")
            if "footer_ocr" not in gaps:
                self.models.get("native_footer")
            # Load libtesseract before PyTorch binds its own OpenMP runtime.
            if CFG["allow_local_reader_fallback"]:
                self.models.get("reader")
            self.models.get("table")
            self.models.get("footer")
            # Wait for model initialization, without running any invoice through OCR.
            self.models.call("ready")
            if "footer_ocr" not in gaps:
                self.models.call("ready", worker_key="native_footer")

    def _run(self, data, name, folder, pool):
        start = perf_counter()
        manager = self.models
        gaps = missing()
        out = dict(image_name=name, device=manager.device, missing_resources=gaps, **schema.empty())
        debug = out["debug"]
        warnings = out["warnings"]

        def error(module, message):
            out["errors"].append(dict(module=module, message=message))

        def attempt(key, fn, default=None):
            t = perf_counter()
            try:
                return fn()
            except Exception as e:
                error(key, f"{type(e).__name__}: {e}")
                return default
            finally:
                out["timings_ms"][key] = round((perf_counter() - t) * 1000, 2)

        def finish():
            out["validation"] = validate(out["items"], out["footer"], CFG["vat_included"])
            out["processing_time_ms"] = round((perf_counter() - start) * 1000, 2)
            out["status"] = "partial" if gaps or out["errors"] else "success"
            return out

        def decode():
            original = Image.open(BytesIO(data))
            if (
                original.format not in ("JPEG", "PNG")
                or original.width * original.height > 40_000_000
            ):
                raise ValueError("Chỉ nhận JPEG, PNG tối đa 40 triệu pixel")
            original.load()
            return original

        original = attempt("decode", decode)
        if not original:
            return finish()
        # Both subprocesses initialize independently while the page is oriented.
        if "worker" not in manager.cache:
            attempt("header_start", lambda: manager.get("worker"))
        if "footer_ocr" not in gaps and "native_footer" not in manager.cache:
            attempt("paddle_start", lambda: manager.get("native_footer"))
        source = hashlib.sha256(data).hexdigest()
        out["image_sha256"] = source
        reader = (
            attempt("reader_init", lambda: manager.get("reader"))
            if CFG["allow_local_reader_fallback"]
            else None
        )
        table_load = None
        if "table" not in gaps and "table" not in manager.cache:
            table_load = pool.submit(manager.get, "table")
        pair = attempt("preprocessing", lambda: prepare(original, reader))
        if pair is None:
            pair = attempt("preprocessing_basic", lambda: prepare(original, None))
        if pair is None:
            return finish()
        im, meta = pair
        out["transform"] = meta
        file = folder / "footer-upright.png"
        img = str(file)
        requires_file = any(k not in gaps for k in ("layout", "reader", "header_ocr", "footer_ocr"))
        if requires_file:
            attempt("prepare_png", lambda: im.save(file, compress_level=1))

        paddle_job = None
        crop_mode = os.getenv("VIETRECEIPT_FOOTER_SCAN") == "roi"
        if "footer_ocr" not in gaps and not crop_mode:
            paddle_job = pool.submit(
                attempt,
                "paddle_footer",
                lambda: manager.call("footer", worker_key="native_footer", image=img),
            )

        def native_reader():
            doc = manager.call("reader", worker_key="native_reader", image=img)
            debug["reader_document"] = doc
            return [
                dict(
                    ocr_id=b["block_id"],
                    text=b["text"],
                    confidence=b["confidence"],
                    polygon=[[p["x"] * im.width, p["y"] * im.height] for p in b["polygon"]],
                )
                for b in doc["pages"][0]["evidence"]["blocks"]
            ]

        lines = attempt("reader", native_reader) if "reader" not in gaps else None
        out["reader"] = "PaddleOCR PP-OCRv3" if lines else None
        if not lines and reader:
            warnings.append(
                "Reader dự phòng Tesseract vie+eng. Kiểm tra lại chữ và vùng nhận diện."
            )
            out["reader"] = "Tesseract vie+eng"
            debug["reader_words"] = attempt(
                "reader_fallback", lambda: read_page(reader, im, debug), []
            )
            lines = attempt("group_words", lambda: layout.group_words(debug["reader_words"]), [])
        if not lines:
            error("reader", "Không có OCR trang.")
            lines = []
        debug["lines"] = lines
        native = paddle_job.result() if paddle_job is not None else None
        out["footer_scan"] = "full" if paddle_job is not None else None
        if crop_mode and "footer_ocr" not in gaps:
            plan = attempt(
                "footer_crop_plan",
                lambda: footer.crop_plan(layout.fallback(lines, {}, im.size), im.size),
            )
            if plan is not None:
                roi, expected, has_paid_check = plan
                scanned = attempt(
                    "paddle_footer_roi",
                    lambda: manager.call("footer", worker_key="native_footer", image=img, roi=roi),
                )
                # Foreign receipts use Paddle evidence from the whole receipt
                # to preserve currency and specialized item extraction.
                verified_roi = (
                    footer.crop_agrees(scanned, expected, has_paid_check)
                    and not read_foreign_footer(scanned["page_rows"])
                )
                if verified_roi:
                    native = scanned
                    out["footer_scan"] = "roi"
            if native is None:
                native = attempt(
                    "paddle_footer",
                    lambda: manager.call("footer", worker_key="native_footer", image=img),
                )
                out["footer_scan"] = "full"
        if manager.fallback_reason:
            debug["paddle_fallback"] = manager.fallback_reason
            warnings.append("oneDNN không khả dụng. PaddleOCR dùng CPU ở chế độ tương thích.")
        if native:
            debug["paddle_footer"] = native

        foreign = None
        if native:
            foreign = attempt("currency", lambda: read_foreign_footer(native["page_rows"]))
        fuel = []
        if foreign and native:
            fuel = attempt(
                "fuel_items",
                lambda: read_fuel_items(native["page_rows"], foreign["start"], meta),
                [],
            )

        # TATR reads the complete page for the general case.
        # A complete, explicitly labeled fuel section already has all item evidence.
        def predict_table():
            predictor = table_load.result() if table_load is not None else manager.get("table")
            return predictor.predict(im)

        raw = {"rows": []}
        if fuel:
            raw["source"] = "PaddleOCR_footer_page"
        elif "table" not in gaps:
            raw = attempt("table", predict_table, raw)
        debug["table"] = raw
        zones = None
        if "layout" not in gaps:
            zones = attempt(
                "layout",
                lambda: manager.call("layout", image=img, lines=lines, engine=out["reader"]),
            )
        if not zones or not zones.get("regions"):
            warnings.append("Phân vùng dự phòng bằng region_rules và hình học dòng hàng.")
            zones = attempt(
                "layout_fallback",
                lambda: layout.fallback(lines, raw, im.size),
                dict(rows=[], regions=[], warnings=[]),
            )
            if native and not foreign:
                attempt("table_boundary", lambda: layout.reconcile_table(zones, native))
        if foreign and foreign["start"] is not None:
            zones["payment_start"] = foreign["start"]
            boxes = [
                row["bbox"] for row in native["page_rows"] if row["bbox"][3] >= foreign["start"]
            ]
            if boxes:
                box = layout.union(boxes)
                zones["regions"] = [r for r in zones["regions"] if r["label"] != "footer"]
                zones["regions"].append(dict(label="footer", bbox=box, polygon=corners(box)))
        debug["layout"] = zones
        warnings.extend(zones.get("warnings", []))
        if "width" in raw:
            trace = debug["table_retry"] = {}
            raw = attempt(
                "table_retry",
                lambda: table.recover(manager.get("table"), im, zones, raw, trace, warnings),
                raw,
            )
            if trace.get("added"):
                trace["merged_page_rows"] = raw["rows"]
        out["items"], debug["filtered"] = attempt(
            "table_mapping", lambda: table.normalize(raw, zones, meta, warnings), ([], [])
        )
        if fuel:
            out["items"] = fuel
        if not out["items"]:
            warnings.append("Không trích xuất được dòng sản phẩm.")
            if any(r["label"] == "table" for r in zones["regions"]):
                error("table", "Có vùng bảng nhưng không có dòng hàng.")
        out["regions"] = attempt(
            "coordinates", lambda: layout.regions(zones, out["items"], meta), []
        )
        if "header_ocr" in gaps:
            warnings.append("Thiếu VietOCR Header. KIE dùng chữ Reader trong vùng Header.")

        def read_header():
            blocks = layout.header_blocks(zones, lines, im.size)
            if not blocks:
                raise ValueError("Không có vùng Header có chữ.")
            payload = manager.call("header", blocks=blocks, image=img)
            debug["header"] = payload
            out["header"].update(schema.header(payload["prediction"]))
            recovery_keys = (
                "phone",
                "contact_phone",
                "contact_email",
                "date",
                "invoice_date",
                "time",
                "receipt_id",
                "invoice_number",
                "seller_tax_id",
                "buyer_tax_id",
            )
            if payload["changes"] and any(out["header"].get(key) is None for key in recovery_keys):
                secondary = attempt(
                    "header_reader_retry", lambda: manager.call("header_reader", blocks=blocks)
                )
                if secondary:
                    fallback = schema.header(secondary["prediction"])
                    debug["header_reader_retry"] = secondary
                    fills = {
                        key: fallback[key]
                        for key in recovery_keys
                        if out["header"].get(key) is None and fallback.get(key) is not None
                    }
                    if out["header"].get("date") and fallback.get("date") != out["header"]["date"]:
                        fills.pop("time", None)
                    out["header"].update(fills)
                    secondary["selected_fields"] = sorted(fills)
            h = out["header"]
            if h.get("phone") and h.get("cashier_name") and h["phone"] in h["cashier_name"]:
                warnings.append("Tên thu ngân trùng số điện thoại. Xem bản KIE gốc ở debug.header.")
                h["cashier_name"] = None

        if "header_kie" not in gaps:
            attempt("header", read_header)

        def read_footer():
            if foreign:
                debug["footer"] = foreign
                for field in (
                    "currency",
                    "total_amount",
                    "payment_method",
                    "paid_amount",
                    "vat",
                    "tax_rate",
                ):
                    out["footer"][field] = foreign.get(field)
                out["footer"]["tax_amount"] = foreign.get("vat")
                if foreign["conflict"]:
                    warnings.append("Các dòng thanh toán có đơn vị hoặc số tiền mâu thuẫn.")
                out["footer_status"] = (
                    "READ" if foreign["total_amount"] is not None else "NEEDS_REVIEW"
                )
                return
            if "footer_kie" in gaps:
                return
            classifier = manager.get("footer")
            reader_rows = footer.read_lines(zones, lines, name, source)
            paddle_rows = []
            if native:
                from footer_kie import read_paddle_footer_lines

                paddle_rows = read_paddle_footer_lines(native, file, source)
            rows = paddle_rows or reader_rows
            neighbors = footer.adjacent_payment_rows(native)
            if not rows and not neighbors:
                has_region = any(region["label"] == "footer" for region in zones["regions"])
                if has_region:
                    out["footer_status"] = "NEEDS_REVIEW"
                elif lines or (native and native.get("page_rows")):
                    out["footer_status"] = "NO_FOOTER"
                return
            mode = CFG["footer_ocr_mode"]
            if "footer_tuned" in gaps and mode == "tuned":
                mode = "base"
            if rows and mode != "reader" and "header_ocr" not in gaps:
                # Original rereader uses the Reader's normalized coordinates and unrotated PNG.
                import json

                blocks = [
                    dict(
                        block_id=l["ocr_id"],
                        text=l["text"],
                        polygon=[dict(x=x / im.width, y=y / im.height) for x, y in l["polygon"]],
                    )
                    for l in lines
                ]
                docs = {
                    "reader-document": dict(
                        pages=[
                            dict(
                                evidence=dict(
                                    blocks=blocks,
                                    image=dict(width_px=im.width, height_px=im.height),
                                )
                            )
                        ]
                    ),
                    "reader-metadata": dict(pages=[dict(orientation_clockwise=0)]),
                }
                for key, value in docs.items():
                    (folder / (key + ".json")).write_text(json.dumps(value), encoding="utf8")
                rows = attempt(
                    "reread_footer",
                    lambda: manager.call(
                        "reread", image=img, lines=rows, footer=native, mode=mode
                    ),
                    rows,
                )
            # Neighbor rows have page-level evidence only. Do not feed them to
            # VietOCR, which expects exact component boxes from one OCR source.
            values, trace = footer.classify(classifier, neighbors + rows)
            other = (
                "original_reader_words"
                if debug.get("reader_selection") == "local_contrast"
                else "refined_reader_words"
            )
            if debug.get(other):
                footer.verify_punctuation(classifier, trace, debug[other], values)
            if reader_rows and rows is not reader_rows:
                fallback, source_trace = footer.classify(classifier, reader_rows)
                trace["reader_comparison"] = source_trace
                for key, field in trace["fields"].items():
                    value = fallback[key]
                    if values[key] is None and (
                        field["status"] != "AMBIGUOUS"
                        and field.get("reason") != "UNSUPPORTED_CURRENCY"
                        and not (key == "total_amount" and trace["payment"]["status"] == "AMBIGUOUS")
                    ):
                        values[key] = value
                        if value is not None:
                            trace.setdefault("reader_fills", []).append(key)
                    elif value is not None and value != values[key]:
                        trace.setdefault("reader_conflicts", {})[key] = value
                if trace.get("reader_conflicts"):
                    warnings.append("Hai lượt OCR đọc trường thanh toán khác nhau. Kiểm tra ảnh gốc.")
            footer.synchronize_aliases(values)
            trace["paddle_source_lines"] = paddle_rows
            debug["footer"] = trace
            warnings.extend(trace["notes"])
            out["footer"].update(values)
            out["footer_field_status"] = {
                key: (
                    "CONFLICT" if key in trace.get("reader_conflicts", {})
                    else field["status"] if values[key] is None
                    else "PRESENT"
                )
                for key, field in trace["fields"].items()
            }
            disputed = any(
                trace["fields"][key]["status"] == "AMBIGUOUS"
                for key in ("subtotal", "pre_tax_amount", "tax_amount", "tax_rate", "discount", "payment_method")
            )
            needs_review = values["total_amount"] is None or disputed or trace.get("reader_conflicts")
            out["footer_status"] = "NEEDS_REVIEW" if needs_review else "READ"

        attempt("footer", read_footer)
        return finish()
