# RetailVision

**v0.2.0 · [AGPL-3.0-only](LICENSE)**

After starting the server below, open [the checkout dashboard](http://127.0.0.1:8000/) and choose **Try sample basket**. Select black tea for the third item to change the subtotal from ৳40 to ৳125. Use **Add item** for missed products or **Exclude item** for duplicates.

For real scans, configure inference below, choose a photo and press **Scan photo**. Match numbered boxes to basket rows. Amber indicates an original detection requiring review. Selecting another photo, starting another scan, running the sample or reloading clears edits. The browser uses GET /catalog for prices. Never trust browser totals for payment.

## Open source

Copyright 2026 Abdur Rahman Ohi. RetailVision is distributed under the GNU Affero General Public License version 3 only, without warranty. See [LICENSE](LICENSE). External datasets, weights and dependencies retain their respective licenses. If you run a modified version over a network, provide users access to its corresponding source and update the dashboard source link accordingly.

Contributions are welcome. Fork the repository, use a topic branch, run the tests below and open a pull request describing the change. Include tests for new behavior. Keep private photos, credentials and model checkpoints out of commits.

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

Review flagged candidates and check for missed or duplicate packages before using the estimate. No detections also triggers review. Manual corrections affect only the browser subtotal. There is no payment processing. Tests use simulated matches. Real-world accuracy is unmeasured.

For a first evaluation, collect 10–20 SKUs including similar package sizes. Separate reference, validation and test photos by capture session. Tune thresholds on validation scenes and report detection recall, accepted-match precision, review rate and exact basket accuracy on held-out scenes.
