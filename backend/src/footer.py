import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

ALIASES = dict(
    total_quantity="item_count",
    vat="tax_amount",
    service_charge="surcharge",
    customer_paid="cash_paid",
)


def read_lines(layout, lines, name, digest):
    from footer_kie import read_footer_lines

    blocks = [
        dict(block_id=l["ocr_id"], confidence=l["confidence"], polygon=l["polygon"], text=l["text"])
        for l in lines
    ]
    links = [
        dict(block_id=bid, status="ASSIGNED", matches=[dict(label=r["label"])])
        for r in layout["rows"]
        for bid in r["ocr_ids"]
    ]
    data = {
        "pp-prediction": dict(
            rows=layout["rows"],
            input_sha256=digest,
            input_file=name,
            evidence_coordinate_system="page_pixels_xyxy",
        ),
        "reader-document": dict(ocr_run_id=digest, pages=[dict(evidence=dict(blocks=blocks))]),
        "pp-region-links": dict(ocr_run_id=digest, source_sha256=digest, blocks=links),
    }
    with TemporaryDirectory() as folder:
        for key, value in data.items():
            (Path(folder) / (key + ".json")).write_text(json.dumps(value), encoding="utf8")
        return read_footer_lines(Path(folder))


def classify(model, lines):
    from footer_kie import extract_fields, fold
    from footer_amount import read_payable

    raw = model.predict_lines(lines)
    fields = extract_fields(lines, raw)
    payment = read_payable("\n".join(x["text"] for x in lines if not x["boundary_review_required"]))
    result = {k: v.get("amount_vnd", v.get("value")) for k, v in fields.items()}
    notes = []
    # Preserve first-pass decisions. Retry only a quantity cue immediately qualified by payment.
    retry = []
    for x, p in zip(lines, raw):
        text = x["text"]
        if p["label"] == "item_count" and re.match(
            r"^tong\s+so\s+(?:tien\s+)?thanh\s+toan\b", fold(text)
        ):
            retry.append({**x, "text": re.sub(r"^(\S+)\s+\S+\s+", r"\1 ", text)})
        elif p["label"] == "unknown" and re.fullmatch(
            r"tong\s*:?[ ]*\d[\d.,]*(?:d|₫|vnd)?", fold(text)
        ):
            retry.append({**x, "text": re.sub(r"^(\S+?)(?=[: ])", r"\1 tiền", text)})
    recovered = None
    if retry:
        second = model.predict_lines(retry)
        recovered = dict(lines=retry, predictions=second, fields=extract_fields(retry, second))
    total = fields["total_amount"]
    supported = not any(x.get("reason") == "UNSUPPORTED_CURRENCY" for x in fields.values())
    if supported and total["status"] == "UNKNOWN":
        values = {payment["amount_vnd"]}
        if recovered:
            values.add(recovered["fields"]["total_amount"]["amount_vnd"])
        values.discard(None)
        if len(values) == 1:
            result["total_amount"] = values.pop()
            notes.append("Tổng thanh toán từ lượt đọc bổ sung. Xem debug.footer.")
    if supported:
        from .schema import number

        # VND with two printed decimal places is outside the original integer parser.
        for key in ("cash_paid", "change", "subtotal", "total_amount", "surcharge", "discount"):
            if fields[key]["status"] != "UNKNOWN" or result[key] is not None:
                continue
            candidates = set()
            for x in fields[key]["source_lines"]:
                if x["boundary_review_required"]:
                    continue
                m = re.fullmatch(
                    r"[^0-9%]+?([+-]?\d+(?:[.,]\d{3})*[.,]\d{2})(?:đ|₫|d|vnd)?", x["text"], re.I
                )
                if m and number(m[1]) is not None:
                    candidates.add(number(m[1]))
            if len(candidates) == 1:
                result[key] = candidates.pop()
                notes.append(f"{key} đọc từ số thập phân trên dòng do Footer KIE chọn.")
    if payment["amount_vnd"] is not None and result["total_amount"] not in (
        None,
        payment["amount_vnd"],
    ):
        notes.append("Hai kết quả tổng tiền không khớp.")
    for alias, key in ALIASES.items():
        result[alias] = result[key]
    return result, dict(
        lines=lines,
        predictions=raw,
        fields=fields,
        payment=payment,
        second_pass=recovered,
        notes=notes,
    )


def verify_punctuation(model, trace, alternate, values):
    """Use an independent local OCR pass only for missing amount punctuation.
    Never add a digit. The classifier must agree on the semantic role.
    """
    from footer_kie import fold
    from .schema import number

    if values["total_amount"] is not None or trace["fields"]["total_amount"]["status"] != "UNKNOWN":
        return
    if trace["fields"]["total_amount"].get("reason") == "UNSUPPORTED_CURRENCY":
        return
    candidates = []
    for line in trace["fields"]["total_amount"]["source_lines"]:
        if line["boundary_review_required"]:
            continue
        label = fold(line["text"])
        if not re.fullmatch(r"tong (?:tien|cong|thanh toan)\s*:?\s*[\d.,]+[^\w\d]*", label):
            continue
        x, y, a, b = line["bbox"]
        same = [
            w
            for w in alternate
            if y <= (w["bbox"][1] + w["bbox"][3]) / 2 <= b and x <= w["bbox"][0] < a
        ]
        if not same:
            continue
        second = " ".join(w["text"] for w in sorted(same, key=lambda w: w["bbox"][0]))
        if re.sub(r"\D", "", second) != re.sub(r"\D", "", line["text"]):
            continue
        pred = model.predict_lines([dict(line_id=line["line_id"], text=second)])[0]
        match = re.fullmatch(r"[^0-9%]+?(\d+(?:[.,]\d{3})*[.,]\d{2})[^\w\d]*", second)
        if pred["label"] == "total_amount" and match and number(match[1]) is not None:
            candidates.append(dict(text=second, prediction=pred, value=number(match[1])))
    if candidates and len({c["value"] for c in candidates}) == 1:
        trace["alternate_total"] = candidates
        trace["notes"].append(
            "Dấu phân cách tổng tiền lấy từ lượt OCR bổ sung có cùng chuỗi chữ số."
        )
        values["total_amount"] = candidates[0]["value"]
