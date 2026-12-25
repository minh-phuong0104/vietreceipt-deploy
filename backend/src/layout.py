import sys
import re
from collections import defaultdict
import numpy as np
from .config import path
from .preprocessing import corners, project

sys.path.insert(0, str(path("header") / "pp-layout-adapter"))
import region_rules as rules


def union(boxes):
    return [float(fn(b[i] for b in boxes)) for i, fn in enumerate((min, min, max, max))]


def group_words(words):
    groups = defaultdict(list)
    for word in words:
        groups[word["line"]].append(word)
    pieces = []
    for line in groups.values():
        last = None
        for word in sorted(line, key=lambda v: v["bbox"][0]):
            x, y, r, s = word["bbox"]
            if last is None or x - last > 1.8 * max(1, s - y):
                pieces.append([])
            pieces[-1].append(word)
            last = r
    result = []
    for i, piece in enumerate(pieces):
        b = union([p["bbox"] for p in piece])
        result.append(
            dict(
                ocr_id=f"p0_b{i:06}",
                bbox=b,
                polygon=corners(b),
                text=" ".join(p["text"] for p in piece),
                confidence=sum(p["confidence"] for p in piece) / len(piece),
            )
        )
    return result


def fallback(lines, table, size):
    rows = table.get("rows", [])
    # Retain verbatim readings in debug.lines, suppress isolated margin noise for layout.
    lines = [
        {**l, "text": l["text"].strip(" _|~")} for l in lines if any(c.isalnum() for c in l["text"])
    ]

    result = rules.build_regions([], lines, *size)
    if rows and not any(r["label"] == "table" for r in result["regions"]):
        # Reuse TATR geometry only. Never send Table OCR readings to Header or Footer.
        b = union([r["bbox"] for r in rows])
        retry = rules.build_regions([dict(native_label="table", bbox=b)], lines, *size)
        if any(r["label"] == "table" for r in retry["regions"]):
            result = retry
            result["warnings"].append("TATR_GEOMETRY_SUPPORT")
    # Check unresolved boundaries against the evidence of individual OCR rows.
    evidence = result["rows"]
    first = next((i for i, r in enumerate(evidence) if r["label"] == "table"), None)
    if first is None:
        for i, r in enumerate(evidence):
            if r["label"] == "footer":
                break
            if (
                not r["is_meta"]
                and re.search(r"[a-z]{3}", r["normalized_text"])
                and re.search(r"\b\d{1,3}\s+\d[\d.,]{3,}", r["normalized_text"])
            ):
                first = i
                result["warnings"].append("TABLE_START_BY_QUANTITY_AND_PRICE")
                break
    if first is not None:
        if first and re.search(
            r"\b(mat hang|ten\s*hang|san pham)\b", evidence[first - 1]["normalized_text"]
        ):
            first -= 1
        footer = False
        for r in evidence[first:]:
            if r["label"] == "footer" or re.match(
                r"^tong\s+(?:[a-z]?ong|[a-z]eng|\d)", r["normalized_text"]
            ):
                footer = True
            if r["decision"] == "resume_item_after_aggregate":
                footer = False
            r["label"] = "footer" if footer else "table"
        result["regions"] = row_regions(evidence)
        labels = {r["label"] for r in result["regions"]}
        if "table" in labels:
            result["warnings"] = [
                w
                for w in result["warnings"]
                if w not in ("TABLE_START_UNRESOLVED", "NO_TABLE_EVIDENCE")
            ]
        if "footer" in labels:
            result["warnings"] = [
                w
                for w in result["warnings"]
                if w not in ("NO_EXPLICIT_FOOTER_ANCHOR", "NO_FOOTER_EVIDENCE")
            ]
    result["provenance"] = "fallback: region_rules + local Reader, no PP-DocLayoutV3"
    return result


def header_blocks(layout, lines, size):
    index = {v["ocr_id"]: v for v in lines}
    blocks = []
    for row in layout["rows"]:
        if row["label"] != "header":
            continue
        for key in row["ocr_ids"]:
            line = index[key]
            poly = [dict(x=x / size[0], y=y / size[1]) for x, y in line["polygon"]]
            blocks.append(
                dict(block_id=key, text=line["text"], reading_order=len(blocks), polygon=poly)
            )
    return blocks


def regions(layout, items, meta):
    result = []
    for region in layout["regions"]:
        if region["label"] == "table" and items:
            continue
        result.append(dict(label=region["label"], polygon=region["polygon"]))
    if items:
        result.append(dict(label="table", polygon=corners(union([row["bbox"] for row in items]))))
    for r in result:
        r["original_polygon"] = project(r["polygon"], np.array(meta["page_to_raw"]))
    return result


def row_regions(rows):
    from itertools import groupby

    result = []
    for label, group in groupby(rows, key=lambda row: row["label"]):
        b = union([r["bbox"] for r in group])
        result.append(dict(label=label, bbox=b, polygon=corners(b)))
    return result


def reconcile_table(zones, native):
    """Resolve two ambiguous Reader boundaries using independent Paddle evidence."""
    evidence = zones.get("rows", [])
    start = next((i for i, r in enumerate(evidence) if r["label"] == "table"), None)
    if start is None:
        return
    # Repeated barcode/name + VAT/quantity/price pairs are line items.
    # Only move a tax boundary when the Paddle payment box also starts later.
    stop = next((i for i in range(start, len(evidence)) if evidence[i]["label"] == "footer"), None)
    if stop is not None and evidence[stop].get("footer_reason") == "tax" and native.get("box"):
        boundary = native["box"][1]
        pairs = []
        for i in range(stop, len(evidence)):
            row = evidence[i]
            if sum(row["bbox"][1::2]) / 2 >= boundary or row.get("footer_reason") not in (
                None,
                "tax",
            ):
                break
            if re.match(r"^vat\s+\d+(?:[.,]\d+)?\s*%\s+\d", row["normalized_text"]) and re.match(
                r"^\d{8,14}\s+.*[a-z]", evidence[i - 1]["normalized_text"]
            ):
                pairs.append(i)
        if len(pairs) >= 2 and pairs[0] == stop:
            for row in evidence[stop : pairs[-1] + 1]:
                row.update(label="table", footer_reason=None, decision="item_tax_before_payment")
            zones["warnings"].append("TABLE_ITEM_TAX_ROWS")
            zones["regions"] = row_regions(evidence)

    # Include a missing column heading only if a second OCR engine locates it
    # next to the first price row. Keep Reader text and IDs for auditability.
    if start and evidence[start - 1]["label"] == "header" and evidence[start]["column_hits"] < 2:
        previous = evidence[start - 1]
        if previous["is_meta"] or previous["footer_reason"]:
            return
        y = sum(previous["bbox"][1::2]) / 2
        for line in native.get("page_rows", []):
            b = line["bbox"]
            text = rules.norm(line["text"])
            if (
                b[1] <= y <= b[3]
                and 0 <= evidence[start]["bbox"][1] - y <= 2 * (b[3] - b[1])
                and re.search(r"\b(ten\s*hang|san pham|mat hang)\b", text)
                and re.search(r"\b(sl|gia|so luong)\b", text)
            ):
                previous.update(
                    label="table",
                    bbox=union([previous["bbox"], b]),
                    column_hits=2,
                    decision="paddle_columns",
                )
                zones["regions"] = row_regions(evidence)
                zones["warnings"].append("TABLE_COLUMN_HEADING")
                break
