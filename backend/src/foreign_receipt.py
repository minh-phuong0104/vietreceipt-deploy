"""Read explicitly labeled foreign amounts and columns from OCR evidence."""

import re
from decimal import Decimal

import numpy as np

from .layout import union
from .preprocessing import corners, project

CODES = "EUR|USD|GBP|CAD|AUD|NZD|CHF|MYR|IDR|THB|LAK|JPY|SGD|HKD|KRW|CNY"
CURRENCY = re.compile(rf"\b({CODES})\b|[€£]", re.I)
DECIMAL = r"(?:\d{1,3}(?:[,. ]\d{3})+|\d+)[.,]\d{2}"
TOTAL = re.compile(
    rf"^(?:grand\s+total|total(?:\s+(?:amount|due|payable))?|amount\s+due|purchase)"
    rf"\s*:?\s*(?:(?:{CODES}|[€£])\s*)?({DECIMAL})(?:\s*(?:{CODES}|[€£]))?$",
    re.I,
)
CARD_AMOUNT = re.compile(rf"^(?:cc|card)\s+payment\s*:?\s*({DECIMAL})$", re.I)
VAT_HEADER = re.compile(r"^vat\s+no\s+rate\s+code\s+vat$", re.I)
VAT_ROW = re.compile(
    rf"^\d+(?:[.,]\d+)?\s*%\s*vat\s+(\d+[.,]\d{{2}})\s+\d{{1,3}}\s+({DECIMAL})$", re.I
)
CARD = re.compile(r"^(?:cc\s+payment|card\s+payment|visa\s+(?:debit|credit)|mastercard\b)", re.I)
COLUMN_HEADER = re.compile(
    r"^(?:description|item(?:s)?)\b.*\b(?:qty|quantity)\b.*\b(?:total|amount)\b", re.I
)
FUEL_ITEM = re.compile(
    rf"^(?P<name>.+?[a-z].*?)\s+(?P<qty>\d+[.,]\d{{1,3}})\s*"
    rf"(?P<unit>ltr|liter(?:s)?|litre(?:s)?|l)\s+(?P<amount>{DECIMAL})(?:\s+\d{{1,2}})?$",
    re.I,
)
FUEL_PRICE = re.compile(
    rf"\bprice\s+(?P<price>\d+[.,]\d{{2,4}})\s*(?:{CODES}|[€£])\s*/\s*l\b", re.I
)


def decimal_text(text):
    whole, fractional = re.split(r"[,.](?=\d+$)", text)
    return float(Decimal(re.sub(r"[\s,.]", "", whole) + "." + fractional))


def read_foreign_footer(rows):
    """Require an explicit currency on a money or unit-price line."""
    currencies = set()
    for row in rows:
        text = row["text"]
        if not re.search(r"\d[.,]\d", text):
            continue
        for match in CURRENCY.finditer(text):
            currencies.add({"€": "EUR", "£": "GBP"}.get(match[0], match[0].upper()))
    if not currencies:
        return None
    if len(currencies) > 1:
        return dict(currency=None, total_amount=None, conflict=True, totals=[], start=None)
    currency = currencies.pop()
    totals = []
    for row in rows:
        if match := TOTAL.fullmatch(row["text"].strip()):
            totals.append(dict(text=row["text"], bbox=row["bbox"], amount=decimal_text(match[1])))
    amounts = {r["amount"] for r in totals}
    start = totals[0]["bbox"][1] if totals else None
    footer = [r for r in rows if start is not None and r["bbox"][3] >= start]
    paid = {decimal_text(m[1]) for r in footer if (m := CARD_AMOUNT.fullmatch(r["text"]))}
    taxes = set()
    for previous, row in zip(footer, footer[1:]):
        if VAT_HEADER.fullmatch(previous["text"]) and (match := VAT_ROW.fullmatch(row["text"])):
            taxes.add((decimal_text(match[1]), decimal_text(match[2])))
    tax_rate, tax = next(iter(taxes)) if len(taxes) == 1 else (None, None)
    return dict(
        currency=currency,
        total_amount=next(iter(amounts)) if len(amounts) == 1 else None,
        conflict=len(amounts) > 1,
        totals=totals,
        start=start,
        paid_amount=next(iter(paid)) if len(paid) == 1 else None,
        tax_rate=tax_rate,
        vat=tax,
        payment_method="CARD" if any(CARD.match(r["text"]) for r in footer) else None,
    )


def read_fuel_items(rows, footer_start, transform):
    """Recover fuel lines only within an OCR-confirmed item section."""
    header = next((i for i, r in enumerate(rows) if COLUMN_HEADER.match(r["text"])), None)
    if header is None or footer_start is None:
        return []
    products = []
    page_to_raw = np.array(transform["page_to_raw"])
    for row in rows[header + 1 :]:
        if row["bbox"][1] >= footer_start:
            break
        text = row["text"].strip()
        if match := FUEL_ITEM.fullmatch(text):
            products.append(
                dict(
                    index=None,
                    product_name=match["name"],
                    product_code=None,
                    unit=match["unit"],
                    quantity=decimal_text(match["qty"]),
                    unit_price=None,
                    discount=None,
                    amount=decimal_text(match["amount"]),
                    bbox=row["bbox"],
                    row_score=None,
                    origin="PaddleOCR_footer_page",
                )
            )
        elif products and (price := FUEL_PRICE.search(text)):
            item = products[-1]
            if row["bbox"][1] - item["bbox"][3] <= 2 * (row["bbox"][3] - row["bbox"][1]):
                item["unit_price"] = decimal_text(price["price"])
                item["bbox"] = union([item["bbox"], row["bbox"]])
            else:
                return []
        else:
            # An unexplained line may be another product. Let the general table model handle it.
            return []
    if any(item["unit_price"] is None for item in products):
        return []
    for item in products:
        item["original_polygon"] = project(corners(item["bbox"]), page_to_raw)
    return products
