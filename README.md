# RetailVision

A local FastAPI prototype for estimating a shopping basket subtotal from one photo. YOLO finds packages, PyTorch ResNet-50 encodes each crop, and FAISS compares it with reference images. Prices come from catalog.json in integer Bangladeshi paisa (100 paisa = ৳1).

## Run the simulated checkout

From the repository root in Windows PowerShell with Python 3.11 installed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt httpx
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m uvicorn app:app
```

Open [the demo](http://127.0.0.1:8000/demo). Two packets of chips at ৳20 each give a ৳40 subtotal. Tea needs review and is excluded. All prices and demo detections are illustrative.

## Enable photo inference

1. Stop the server with Ctrl+C. Install the optional dependencies with `.\.venv\Scripts\python.exe -m pip install -r vision.txt`.
2. Supply a trusted, single-class YOLO package detector trained on boxed retail scenes. No detector weights or training data are included.
3. Put clear single-product JPEG or PNG photos in `references/chips/` and `references/tea/`. Use several views per SKU. When replacing the sample catalog, keep at least two SKUs and match each folder to its catalog key.
4. Set `$env:RV_WEIGHTS = 'D:\models\best.pt'` and rerun the uvicorn command. Restart after catalog or reference changes.
5. Open [API docs](http://127.0.0.1:8000/docs), expand POST /checkout and select Try it out. Upload a JPEG or PNG up to 8 MB and 16 megapixels. The first request loads the detector, downloads pretrained ResNet-50 weights if needed and builds the in-memory index.

## Interpreting results

Each box reports pixel coordinates [left, top, right, bottom], candidate SKU, detection score, cosine similarity and the gap to the best other SKU. Automatic inclusion requires detection ≥ 0.60, similarity ≥ 0.90 and gap ≥ 0.05. These trial thresholds need calibration. Similarity is not a probability.

Review flagged candidates and check for missed or duplicate packages before using the estimate. No detections also triggers review. There is no payment processing or manual correction endpoint. Tests use simulated matches. Real-world accuracy is unmeasured.

For a first evaluation, collect 10–20 SKUs including similar package sizes. Separate reference, validation and test photos by capture session. Tune thresholds on validation scenes and report detection recall, accepted-match precision, review rate and exact basket accuracy on held-out scenes.
