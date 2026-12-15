import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import app


class CheckoutTests(unittest.TestCase):
    client = TestClient(app.app)

    def test_demo(self):
        data = self.client.get("/demo").json()
        self.assertEqual(data["subtotal_paisa"], 4000)
        self.assertEqual(data["lines"][0]["quantity"], 2)
        self.assertTrue(data["review_required"])

    def test_no_boxes(self):
        self.assertTrue(app.receipt([])["review_required"])

    def test_invalid(self):
        response = self.client.post("/checkout", files={"photo": b"bad"})
        self.assertEqual(response.status_code, 400)

    def test_upload(self):
        buf = io.BytesIO()
        Image.new("RGB", (20, 20)).save(buf, "PNG")
        with patch("app.engine") as model:
            model.return_value = [
                dict(sku=sku, similarity=.95, detection=.9, margin=gap)
                for sku, gap in [("tea", .1), ("chips", .01), ("unknown", .2)]]
            data = self.client.post("/checkout", files={"photo": buf.getvalue()}).json()
            self.assertEqual(data["subtotal_paisa"], 8500)
            self.assertTrue(data["review_required"])

    def test_dashboard(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Try sample basket", page.text)
        self.assertIn("AGPL-3.0", page.text)
        self.assertEqual(self.client.get("/catalog").json(), app.catalog)

    def test_missing_detector(self):
        buf = io.BytesIO()
        Image.new("RGB", (10, 10)).save(buf, "PNG")
        with patch("app.engine", None), patch.dict("os.environ", {"RV_WEIGHTS": ""}):
            response = self.client.post("/checkout", files={"photo": buf.getvalue()})
            self.assertEqual(response.status_code, 503)
