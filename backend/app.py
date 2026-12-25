import os
import hashlib
from pathlib import Path
import streamlit as st
from src.pipeline import Pipeline
from src.export import LABELS, COLUMNS, json_bytes, excel, preview

st.set_page_config(page_title="VietReceipt", layout="wide")


@st.cache_resource
def engine(device):
    return Pipeline(device)


api_url = os.getenv("VIETRECEIPT_API_URL", "").rstrip("/")
st.title("VietReceipt")
st.caption(
    "Nhận diện hóa đơn tiếng Việt trên máy chủ"
    if api_url
    else "Nhận diện hóa đơn tiếng Việt trên máy của bạn"
)
left, right = st.columns([1, 1.4], gap="large")
with left:
    file = st.file_uploader("Chọn ảnh hóa đơn", type=["jpg", "jpeg", "png"])
    sample = st.checkbox("Dùng ảnh mẫu đi kèm", disabled=file is not None)
    device = "server" if api_url else st.radio("Thiết bị", ["cpu", "cuda"], horizontal=True)
    if file:
        data, name = file.getvalue(), file.name
    elif sample:
        data, name = Path("input/receipt.jpg").read_bytes(), "receipt.jpg"
    else:
        data, name = None, None
    run = st.button("NHẬN DIỆN HÓA ĐƠN", type="primary", disabled=data is None)
    if data:
        st.image(data, caption="Ảnh gốc", width=620)
with right:
    if not data:
        st.info("Chọn một ảnh hoặc dùng ảnh mẫu để bắt đầu.")
        st.stop()
    key = (name, hashlib.sha256(data).hexdigest(), device)
    if run:
        with st.spinner("Đang đọc và đối soát hóa đơn…"):
            if api_url:
                import httpx

                try:
                    response = httpx.post(
                        api_url + "/predict",
                        files={"file": (name, data)},
                        timeout=180,
                        trust_env=False,
                    )
                    response.raise_for_status()
                    r = response.json()
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 503:
                        st.warning("Máy chủ đang bận. Vui lòng thử lại sau 10 giây.")
                    else:
                        st.error(f"Không xử lý được ảnh (HTTP {exc.response.status_code}).")
                    st.stop()
                except httpx.HTTPError:
                    st.error("Không kết nối được máy chủ nhận diện. Vui lòng thử lại.")
                    st.stop()
            else:
                r = engine(device).predict(data, name)
            st.session_state.last = (key, r)
    if "last" not in st.session_state or st.session_state.last[0] != key:
        st.stop()
    r = st.session_state.last[1]
    if r["status"] == "partial":
        if r["errors"]:
            st.warning("Một số bước nhận diện gặp lỗi. Kết quả đã đọc được vẫn hiển thị bên dưới.")
        else:
            st.info(
                "Đã nhận diện bằng các model hiện có. Xem tài nguyên còn thiếu trong mục đối soát."
            )
    a, b, c = st.columns(3)
    total = r["footer"]["total_amount"]
    a.metric("Dòng hàng", len(r["items"]))
    currency = r["footer"].get("currency") or "VND"
    formatted_total = (
        (f"{total:,.0f} đ" if currency == "VND" else f"{total:,.2f} {currency}")
        if total is not None
        else "—"
    )
    b.metric("Tổng thanh toán", formatted_total)
    c.metric("Thời gian", f"{r.get('total_time_ms', r['processing_time_ms']) / 1000:.2f} s")
    if r.get("queue_time_ms", 0) >= 100:
        c.caption(f"Bao gồm {r['queue_time_ms'] / 1000:.2f} s chờ xử lý")
    for e in r["errors"]:
        st.error(e["module"] + " · " + e["message"])
    for check in r["validation"]["checks"]:
        if check["valid"] is False:
            st.warning(f"{check['name']} lệch {check['difference']:g} {currency}.")

    def section(title, values):
        st.subheader(title)
        st.table(
            [
                {"Trường": LABELS.get(k, k), "Giá trị": "—" if v is None else str(v)}
                for k, v in values.items()
                if k in LABELS or v is not None
            ]
        )

    section("Thông tin hóa đơn", r["header"])
    st.subheader("Sản phẩm")
    if r["items"]:
        st.dataframe([{v: x[k] for k, v in COLUMNS.items()} for x in r["items"]], hide_index=True)
    else:
        st.caption("Không có dòng hàng được nhận diện.")
    section("Thanh toán", r["footer"])
    with st.expander("Đối soát, thời gian và tài nguyên"):
        st.dataframe(r["validation"]["checks"], hide_index=True)
        st.caption(
            "Một số bước chạy song song. Tổng thời gian thực có thể ngắn hơn tổng từng bước."
        )
        st.table([{"Công đoạn": k, "Thời gian (ms)": v} for k, v in r["timings_ms"].items()])
        for w in r["warnings"] + r["validation"]["warnings"]:
            st.write(w)
        if r["missing_resources"]:
            st.json(r["missing_resources"])
    cols = st.columns(3)
    cols[0].download_button("Tải JSON", json_bytes(r), "result.json", "application/json")
    cols[1].download_button(
        "Tải Excel",
        excel(r),
        "result.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    if "transform" in r:
        png = preview(data, r)
        cols[2].download_button("Tải ảnh", png, "regions.png", "image/png")
        left.image(png, caption="Vùng nhận diện trên ảnh gốc", width=620)
