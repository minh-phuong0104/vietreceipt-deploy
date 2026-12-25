from contextlib import asynccontextmanager
import os
from threading import BoundedSemaphore

from fastapi import FastAPI, UploadFile, HTTPException
from src.config import CPUS, CFG
from src.pipeline import Pipeline
from src.resources import missing

pipeline = Pipeline()
capacity = max(1, int(os.environ.get("VIETRECEIPT_CAPACITY", "2")))
slots = BoundedSemaphore(capacity)


@asynccontextmanager
async def lifespan(app):
    if os.getenv("VIETRECEIPT_PRELOAD") == "1":
        pipeline.preload()
    try:
        yield
    finally:
        pipeline.models.close()


app = FastAPI(title="VietReceipt", lifespan=lifespan)


@app.get("/health")
def health():
    gaps = missing()
    return {
        "status": "partial" if gaps else "ready",
        "device": pipeline.models.device,
        "loaded": list(pipeline.models.cache),
        "cpus": CPUS,
        "paddle_threads": CFG["paddle_threads"],
        "capacity": capacity,
        "onednn": pipeline.models.accelerated,
        "missing_resources": gaps,
    }


def process(file):
    if not slots.acquire(blocking=False):
        raise HTTPException(
            503, "Máy chủ đang bận. Vui lòng thử lại.", headers={"Retry-After": "10"}
        )
    try:
        return run_file(file)
    finally:
        slots.release()


def run_file(file):
    data = file.file.read(30 * 1024**2 + 1)
    if len(data) > 30 * 1024**2:
        raise HTTPException(413, "Tối đa 30 MiB mỗi ảnh.")
    result = pipeline.predict(data, file.filename or "receipt.jpg")
    if "transform" not in result:
        raise HTTPException(422, result["errors"])
    return result


@app.post("/predict")
def predict(file: UploadFile):
    return process(file)


@app.post("/predict-batch")
def batch(files: list[UploadFile]):
    results = []
    for f in files:
        try:
            results.append(process(f))
        except HTTPException as e:
            results.append(
                dict(
                    image_name=f.filename,
                    status="partial",
                    items=[],
                    errors=[dict(module="input", message=e.detail)],
                )
            )
        except Exception as e:
            results.append(
                dict(
                    image_name=f.filename,
                    status="partial",
                    items=[],
                    errors=[dict(module="pipeline", message=str(e))],
                )
            )
    return results
