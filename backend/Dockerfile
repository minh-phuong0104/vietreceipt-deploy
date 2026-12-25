FROM python:3.11-slim-bookworm
ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_HTTP_TIMEOUT=600 UV_LINK_MODE=copy
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv==0.14.0
COPY requirements.txt paddle-cpu.txt ./
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.5.1+cpu torchvision==0.20.1+cpu
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system -r requirements.txt && uv pip check --system
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --target .kie5 transformers==5.3.0 tokenizers==0.22.2 safetensors==0.8.0 numpy==1.26.4
RUN --mount=type=cache,target=/root/.cache/uv uv venv .paddle && uv pip install --python .paddle/bin/python -r paddle-cpu.txt paddleocr==3.7.0 'paddlex[ocr-core]==3.7.2' numpy==2.2.6 Pillow==10.2.0 rapidfuzz==3.14.5 pyyaml && uv pip check --python .paddle/bin/python
RUN useradd --create-home --uid 10001 receipt
COPY models/ models/
# Keep the Vietnamese Reader weights identical to the Windows integration.
COPY deploy/vie.traineddata /usr/share/tesseract-ocr/5/tessdata/vie.traineddata
# Preserve Windows path strings in the signed KIE bundle.
RUN python - <<'PY'
from pathlib import Path
import json
base = Path("models/kie/header/kie/models/header-v10-legal-20261205-r3")
for entry in json.loads((base / "training.json").read_text("utf8"))["field_line_models"].values():
    name = entry["folder"]
    target = Path(name.replace(chr(92), "/"))
    assert target.parent == Path("line-fields") and (base / target / "training.json").is_file()
    if str(target) != name:
        (base / name).symlink_to(target, target_is_directory=True)
PY
COPY src/ src/
COPY configs/ configs/
COPY app.py api.py main.py ./
COPY web_api.py gateway.py ./
USER receipt
ENV VIETRECEIPT_PRELOAD=1
EXPOSE 8000
CMD ["python","-m","uvicorn","web_api:app","--host","0.0.0.0","--port","8000","--workers","1"]
