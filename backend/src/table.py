import re
import numpy as np
from .layout import rules
from .schema import number
from .preprocessing import corners, project


def normalize(raw, layout, meta, warnings):
    items = []
    filtered = []
    bands = [r["bbox"] for r in layout.get("regions", []) if r["label"] == "table"]
    for row in raw["rows"]:
        f = row["fields"]
        label = rules.norm(f["ten_dich_vu"])
        y = (row["bbox"][1] + row["bbox"][3]) / 2
        footer = any(
            r["label"] == "footer" and r["bbox"][1] <= y <= r["bbox"][3] and r.get("footer_reason")
            for r in layout.get("rows", [])
        )
        outside = (
            bands
            and row.get("origin") != "TATR_crop"
            and not any(b[1] <= y <= b[3] for b in bands)
            and not (f["ten_dich_vu"] and f["thanh_tien"] and f["so_luong"] and f["don_gia"])
        )
        payment_start = layout.get("payment_start")
        if (
            (payment_start is not None and y >= payment_start)
            or outside
            or rules.footer_reason(label)
            or (footer and not (f["stt"] or f["so_luong"]))
            or re.match(
                r"^(?:tong cong|tong tien|tien thua|khach dua|thanh toan|tam tinh)\b", label
            )
        ):
            filtered.append(row)
            continue
        text = " ".join(b["prediction"] for b in row["blocks"])
        code = re.search(r"(?i)\b(?:mã\s*(?:sp|hàng|sản phẩm)|sku)\s*[:#]\s*([\w.-]+)", text)
        sale = re.search(
            r"(?i)\b(?:chiết khấu|giảm giá|CK)\s*[:=]\s*([-\d.,]+)(?=\s|$)(?!\s*%)", text
        )
        quantity = number(f["so_luong"])
        index = number(f["stt"])
        product_code = code[1] if code else None
        ordered = sorted(row["blocks"], key=lambda x: x["polygon"][0][0])
        # Preserve leading zeros in printed barcodes, including split leftmost glyphs.
        left, top, right, bottom = row["bbox"]
        if not product_code and bottom > top:
            top_blocks = [
                v["prediction"]
                for v in ordered
                if np.mean([pt[1] for pt in v["polygon"]]) < top + 0.56 * (bottom - top)
            ]
            if top_blocks:
                prefix = re.match(r"^(\d{8,14})(?:\s|$)", top_blocks[0])
                if prefix:
                    product_code = prefix[1]
                elif len(top_blocks) > 1 and re.fullmatch(r"\d", top_blocks[0]):
                    part = re.match(r"^(\d{11,12})(?:\s|$)", top_blocks[1])
                    if part:
                        product_code = top_blocks[0] + part[1]
                        index = None
        for j, block in enumerate(ordered):
            m = re.fullmatch(
                r"(?i)vat\s*\d+(?:[.,]\d+)?\s*%\s*(\d+(?:[.,]\d+)?)?", block["prediction"]
            )
            if not m:
                continue
            cy = np.mean([pt[1] for pt in block["polygon"]])
            same = [
                x["prediction"]
                for x in ordered[j + 1 :]
                if abs(np.mean([pt[1] for pt in x["polygon"]]) - cy) < 0.2 * (bottom - top)
            ]
            q = m[1] or (same[0] if len(same) >= 3 else None)
            if q and re.fullmatch(r"\d{1,3}(?:[.,]\d{1,3})?", q):
                quantity = float(q.replace(",", "."))
        discount = number(sale[1]) if sale else None
        for column in raw.get("discount_columns", []):
            near = [
                v
                for v in ordered
                if abs(np.mean([pt[0] for pt in v["polygon"]]) - column) < 0.055 * (right - left)
            ]
            if len(near) == 1 and number(near[0]["prediction"]) is not None:
                discount = number(near[0]["prediction"])
                if (
                    quantity == discount
                    and len([v for v in ordered if number(v["prediction"]) == quantity]) == 1
                ):
                    quantity = None
        if (
            product_code
            and any(rules.norm(v["prediction"]).startswith("vat ") for v in ordered)
            and quantity == number(f["so_luong"])
        ):
            # A digit in the description line cannot serve as a quantity on the VAT line.
            if not any(
                number(v["prediction"]) == quantity
                and np.mean([pt[1] for pt in v["polygon"]]) > top + 0.55 * (bottom - top)
                for v in ordered
            ):
                quantity = None
        evidence = row.get("quantity_evidence", {}).get("reads", [])
        digits = [
            r["prediction"]
            for r in evidence
            if (r["mean_token_prob"] or 0) >= 0.85 and re.fullmatch(r"\d{1,3}", r["prediction"])
        ]
        if len(digits) >= 2 and len(set(digits)) == 1:
            if quantity is None:
                quantity = int(digits[0])
            elif quantity != int(digits[0]):
                # Only the dedicated SL column can supersede a generic row parser.
                # No prices, discounts, totals or arithmetic enter this decision.
                if len(digits) == 3 and all(r["mean_token_prob"] >= 0.95 for r in evidence):
                    row["quantity_evidence"]["selection"] = "isolated_column_consensus"
                    row["quantity_evidence"]["previous_quantity"] = quantity
                    quantity = int(digits[0])
                warnings.append(f"Dòng {len(items) + 1} có hai cách đọc số lượng. Kiểm tra cột SL.")
        unit = f["don_vi_tinh"] or None
        if product_code and not unit:
            suffix = re.search(r"(?i)\s(kg|g|ml|l)$", f["ten_dich_vu"])
            if suffix:
                unit = suffix[1]
        items.append(
            dict(
                index=index,
                product_name=f["ten_dich_vu"] or None,
                product_code=product_code,
                unit=unit,
                quantity=quantity,
                unit_price=number(f["don_gia"]),
                discount=discount,
                amount=number(f["thanh_tien"]),
                bbox=row["bbox"],
                original_polygon=project(corners(row["bbox"]), np.array(meta["page_to_raw"])),
                row_score=row.get("score"),
                origin=row.get("origin", "TATR"),
            )
        )
    if filtered:
        warnings.append(
            f"{len(filtered)} dòng ngoài vùng bảng hoặc dòng thanh toán đã được tách khỏi sản phẩm. Xem debug.filtered."
        )
    ids = [r["index"] for r in items if r["index"] is not None]
    if ids and (ids[0] != 1 or any(b != a + 1 for a, b in zip(ids, ids[1:]))):
        warnings.append("STT không liên tục. Kiểm tra dòng thiếu hoặc lặp.")
    return items, filtered


def _covered(probe, rows):
    y = (probe["bbox"][1] + probe["bbox"][3]) / 2
    return any(r["bbox"][1] <= y <= r["bbox"][3] for r in rows)


def recover(model, im, zones, primary, trace, warnings):
    """Keep full-page rows. Use the original network again on an evidence-based crop."""
    from copy import deepcopy
    from .layout import union
    import statistics

    evidence = [r for r in zones["rows"] if r["label"] == "table"]
    probes = []
    for i, r in enumerate(evidence):
        text = r["normalized_text"]
        if r.get("footer_reason") or r["is_meta"] or r["column_hits"] >= 2:
            continue
        quantity = re.search(r"\b\d{1,3}(?:[.,]\d{1,3})?\s+[- ]*\d[\d.,]{3,}", text)
        if not quantity:
            continue
        if text.startswith("vat") and i and not evidence[i - 1].get("footer_reason"):
            probes.append(dict(bbox=union([evidence[i - 1]["bbox"], r["bbox"]])))
        elif re.search(r"[a-z]{2}", text) or i and not evidence[i - 1]["is_meta"]:
            probes.append(dict(bbox=r["bbox"]))
    missing = [p for p in probes if not _covered(p, primary["rows"])]
    if not missing:
        return primary
    pad = statistics.median(r["bbox"][3] - r["bbox"][1] for r in evidence)
    x, y, a, b = union([r["bbox"] for r in evidence])
    # Use natural whitespace until the next region, without clipping either edge row.
    top = max(
        [r["bbox"][3] for r in zones["rows"] if r["label"] == "header" and r["bbox"][3] <= y],
        default=0,
    )
    bot = min(
        [r["bbox"][1] for r in zones["rows"] if r["label"] == "footer" and r["bbox"][1] >= b],
        default=im.height,
    )
    crop = [
        max(0, int(x - pad)),
        max(0, int(max((top + y) / 2, y - pad))),
        min(im.width, int(a + pad)),
        min(im.height, int(min(bot, b + pad))),
    ]
    if evidence[0]["decision"] == "paddle_columns":
        # A payment row may overlap the lower margin of the last item.
        import math

        crop[1] = math.ceil(max(0, (top + y) / 2, y - pad))
        crop[3] = min(
            crop[3],
            min(
                (
                    int(r["bbox"][1])
                    for r in zones["rows"]
                    if r["label"] == "footer" and r["bbox"][1] > sum(evidence[-1]["bbox"][1::2]) / 2
                ),
                default=im.height,
            ),
        )
    if crop[2] - crop[0] < 32 or crop[3] - crop[1] < 32:
        return primary
    second = model.predict(im.crop(crop))
    trace.update(crop=crop, crop_prediction=second, uncovered=missing)
    rows = primary["rows"].copy()
    focused = []
    for item in second["rows"]:
        row = deepcopy(item)
        row["bbox"] = [v + crop[i % 2] for i, v in enumerate(row["bbox"])]
        if not row["fields"]["ten_dich_vu"] and not row["fields"]["thanh_tien"]:
            continue
        for block in row["blocks"] + ([row["unsplit_block"]] if "unsplit_block" in row else []):
            block["polygon"] = [[x + crop[0], y + crop[1]] for x, y in block["polygon"]]
        row["origin"] = "TATR_crop"
        focused.append(row)
    credible = [r for r in focused if r["fields"]["ten_dich_vu"] and r["fields"]["thanh_tien"]]
    if credible and all(_covered(p, credible) for p in probes):
        # Prefer a coherent second pass over fragmented detections. Retain isolated page rows.
        rows = [
            r
            for r in primary["rows"]
            if not _covered(r, credible) and not any(_covered(c, [r]) for c in credible)
        ]
        rows.extend(credible)
        added = len(credible)
        trace["selection"] = "focused_table"
    else:
        added = 0
        for row in focused:
            if not _covered(row, rows) and any(
                _covered(p, [row]) and not _covered(p, rows) for p in missing
            ):
                rows.append(row)
                added += 1
    discount_columns = []
    if focused:
        from table_ocr.pipeline import polygons, crop_polygon

        panel = im.crop(crop)
        areas = [
            q
            for q in polygons(model.detector, panel)
            if q[:, 1].mean() + crop[1] < min(r["bbox"][1] for r in focused)
        ]
        reads = model.ocr.recognize([crop_polygon(panel, q) for q in areas])
        trace["column_headers"] = [dict(polygon=q.tolist(), **v) for q, v in zip(areas, reads)]
        discount_columns = [
            float(q[:, 0].mean() + crop[0])
            for q, v in zip(areas, reads)
            if rules.norm(v["prediction"]) in ("ck", "chiet khau", "giam gia", "discount")
        ]
    if added:
        read_quantity_cells(model, im, rows, trace["column_headers"], crop)
        warnings.append(f"TATR chọn {added} dòng khi đọc lại vùng bảng.")
    remaining = [p for p in missing if not _covered(p, rows)]
    trace.update(remaining=remaining, added=added)
    if remaining:
        warnings.append(f"Còn {len(remaining)} dòng nghi là hàng hóa chưa được TATR xác nhận.")
    return dict(
        primary,
        discount_columns=discount_columns,
        rows=sorted(rows, key=lambda row: row["bbox"][1]),
    )


def read_quantity_cells(model, im, rows, headers, offset):
    """Inspect the SL column independently of price or arithmetic. Only return OCR evidence."""
    from PIL import ImageOps
    import cv2

    columns = [
        c for c in headers if rules.norm(c["prediction"]) in ("sl", "s.luong", "so luong", "qty")
    ]
    if len(columns) != 1:
        return
    heading = np.array(columns[0]["polygon"])
    x = heading[:, 0].mean() + offset[0]
    for row in rows:
        if row.get("origin") != "TATR_crop":
            continue
        left, top, right, bottom = row["bbox"]
        blocks = [
            np.array(b["polygon"])
            for b in row["blocks"]
            if np.mean([pt[0] for pt in b["polygon"]]) > left + 0.7 * (right - left)
            and number(b["prediction"]) is not None
        ]
        if not blocks:
            continue
        price = max(blocks, key=lambda p: p[:, 0].mean())
        y = price[:, 1].mean()
        h = max(6, np.linalg.norm(price[0] - price[3]))
        half = max(0.8 * h, np.ptp(heading[:, 0]) * 0.6)
        box = [
            max(0, int(x - half)),
            max(0, int(y - h * 0.52)),
            min(im.width, int(x + half)),
            min(im.height, int(y + h * 0.52)),
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        panel = im.crop(box)
        gray = np.asarray(panel.convert("L"))
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        stats = cv2.connectedComponentsWithStats(ink)[2][1:]
        glyphs = [
            (a, b, a + w, b + d)
            for a, b, w, d, pixels in stats
            if d > 0.35 * h and pixels >= 4 and w < 1.1 * h
        ]
        if not 1 <= len(glyphs) <= 3:
            continue
        from .layout import union

        bounds = union(glyphs)
        glyph = panel.crop(bounds)
        trials = [
            ImageOps.expand(glyph, max(1, round(glyph.height * ratio)), fill="white")
            for ratio in (0.15, 0.25, 0.35)
        ]
        reads = model.ocr.recognize(trials)
        row["quantity_evidence"] = dict(panel=box, glyph_in_panel=bounds, reads=reads)
