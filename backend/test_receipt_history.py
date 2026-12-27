import importlib
import os
from io import BytesIO
from uuid import uuid4

import psycopg
from fastapi import UploadFile
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from psycopg import sql
from psycopg.conninfo import make_conninfo
import pytest

from src.receipt_api import configured_store
from src.schema import empty
from src.validation import validate
from src.web_result import response


@pytest.fixture
def history(monkeypatch):
    dsn = os.getenv("TEST_VIETRECEIPT_DATABASE_URL")
    if not dsn:
        pytest.skip("Set TEST_VIETRECEIPT_DATABASE_URL to run the PostgreSQL integration tests")
    schema = "receipt_test_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    monkeypatch.setenv("VIETRECEIPT_DATABASE_URL", make_conninfo(dsn, options=f"-c search_path={schema}"))
    monkeypatch.setenv("OCR_ACCESS_CODE", uuid4().hex)
    monkeypatch.setenv("WEB_ORIGIN", "http://127.0.0.1:8080")
    configured_store.cache_clear()
    import gateway

    def predict(file: UploadFile):
        result = empty()
        result.update(image_name=file.filename, status="success", footer_status="READ")
        result["footer"].update(subtotal=100000, vat=8000, tax_rate=8, total_amount=108000)
        result["validation"] = validate([], result["footer"])
        return response(result)

    headers = {"Authorization": "Bearer " + os.environ["OCR_ACCESS_CODE"], "Origin": "http://127.0.0.1:8080"}
    try:
        with TestClient(importlib.reload(gateway).create_app(predict)) as client:
            yield client, headers
    finally:
        configured_store.cache_clear()
        with psycopg.connect(dsn, autocommit=True) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_predict_list_review_export_with_version_history(history):
    client, headers = history
    prediction = client.post("/predict", files={"file": ("demo.jpg", b"demo")}, headers=headers)
    assert prediction.status_code == 200
    response_data = prediction.json()
    assert response_data["receipt"]["footer"]["total_amount"] == 108000
    assert response_data["xlsx"]
    saved = response_data["saved_receipt"]
    path = f'/receipts/{saved["id"]}'
    assert saved["revision"] == 1
    assert client.get("/receipts").status_code == 401
    summary = client.get("/receipts", headers=headers).json()["receipts"]
    assert summary[0]["id"] == saved["id"]
    assert summary[0]["total_amount"] == 108000

    payload = {
        "revision": 1,
        "header": {"seller_name": "Cửa hàng A", "seller_tax_id": "0101234567"},
        "items": [{"index": 1, "quantity": 2, "unit_price": 50000, "amount": 100000}],
        "footer": {"total_amount": 100000, "vat": 0, "tax_rate": 0},
    }
    updated = client.patch(path, json=payload, headers=headers)
    assert updated.status_code == 200, updated.json()
    latest = updated.json()
    assert latest["revision"] == 2
    assert latest["receipt"]["header"]["seller_tax_id"] == "0101234567"
    assert latest["receipt"]["footer"]["tax_amount"] == 0
    assert latest["receipt"]["validation"]["checks"][0]["valid"] is True

    old = client.get(path + "?revision=1", headers=headers).json()
    assert old["receipt"]["footer"]["total_amount"] == 108000
    stale = client.patch(path, json=payload, headers=headers)
    assert stale.status_code == 409
    assert stale.json()["detail"]["current_revision"] == 2
    configured_store.cache_clear()
    assert client.get(path, headers=headers).json()["revision"] == 2
    exported = client.get(path + "/excel", headers=headers)
    xlsx = load_workbook(BytesIO(exported.content), read_only=True)
    assert ("Tổng thanh toán", 100000) in list(xlsx["Thanh toán"].values)


def test_requires_auth_and_valid_edits(history):
    client, headers = history
    saved = client.post("/predict", files={"file": ("image.jpg", b"demo")}, headers=headers).json()["saved_receipt"]
    path = f'/receipts/{saved["id"]}'
    assert client.patch(path, json={"revision": 1, "footer": {"vat": 0}}).status_code == 401
    assert client.patch(path, json={"revision": 1, "footer": {"vat": "oops"}}, headers=headers).status_code == 422
    assert client.patch(path, json={"revision": 1, "errors": []}, headers=headers).status_code == 422
    assert client.get(path + "?revision=3", headers=headers).status_code == 404
    preflight = client.options(path, headers={
        "Origin": headers["Origin"], "Access-Control-Request-Method": "PATCH",
        "Access-Control-Request-Headers": "authorization,content-type",
    })
    assert preflight.status_code == 200
