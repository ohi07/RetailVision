import io
import json
import os
from collections import Counter
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageOps

app = FastAPI(title="RetailVision", version="0.2.0")
catalog = json.loads(Path(__file__).with_name("catalog.json").read_text("utf8"))
for item in catalog.values():
    if type(item["paisa"]) is not int or item["paisa"] < 0:
        raise ValueError("Expected a nonnegative integer price in paisa")

engine = None
lock = Lock()


def receipt(matches):
    counts = Counter()
    for match in matches:
        sku = match["sku"]
        accepted = (sku in catalog and match["similarity"] >= .90
                    and match["detection"] >= .60 and match["margin"] >= .05)
        match["status"] = "accepted" if accepted else "review"
        if accepted:
            counts[sku] += 1
    lines = [{"sku": sku, "name": catalog[sku]["name"], "quantity": qty,
              "unit_paisa": catalog[sku]["paisa"],
              "total_paisa": qty * catalog[sku]["paisa"]} for sku, qty in counts.items()]
    return {"currency": "BDT", "lines": lines, "detections": matches,
            "review_required": not matches or sum(counts.values()) != len(matches),
            "subtotal_paisa": sum(line["total_paisa"] for line in lines)}


@app.get("/demo")
def demo():
    return {"simulated": True, **receipt([
        dict(sku=sku, similarity=score, detection=.95, margin=.12)
        for sku, score in [("chips", .98), ("chips", .95), ("tea", .76)]
    ])}


@app.post("/checkout")
def checkout(photo: UploadFile):
    global engine
    data = photo.file.read(8_000_001)
    if len(data) > 8_000_000:
        raise HTTPException(413, "Maximum size is 8 MB")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as src:
            if src.width * src.height > 16_000_000:
                raise HTTPException(413, "Maximum resolution is 16 MP")
            image = ImageOps.exif_transpose(src).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Invalid JPEG or PNG") from None
    with lock:
        if engine is None:
            weights = os.getenv("RV_WEIGHTS")
            if not weights or not Path(weights).is_file():
                raise HTTPException(503, "Configure RV_WEIGHTS and reference photos first")
            from vision import Recognizer
            engine = Recognizer(weights, catalog)
        return receipt(engine(image))


@app.get("/", include_in_schema=False)
def dashboard():
    from fastapi.responses import FileResponse
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/catalog")
def products():
    return catalog
