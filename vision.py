from pathlib import Path

import faiss
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights, resnet50
from ultralytics import YOLO


class Recognizer:
    def __init__(self, weights, catalog):
        self.detector = YOLO(weights)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        params = ResNet50_Weights.DEFAULT
        self.transform = params.transforms()
        self.encoder = resnet50(weights=params)
        self.encoder.fc = torch.nn.Identity()
        self.encoder.eval().to(self.device)
        self.index = faiss.IndexFlatIP(2048)
        self.labels = []
        if len(catalog) < 2:
            raise ValueError("Need two SKUs to measure ambiguity")
        for sku in catalog:
            paths = sorted(p for p in (Path("references") / sku).glob("*")
                           if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not paths:
                raise ValueError(f"Missing references for {sku}")
            for path in paths:
                with Image.open(path) as photo:
                    self.index.add(self.embed(ImageOps.exif_transpose(photo).convert("RGB")))
                self.labels.append(sku)

    @torch.inference_mode()
    def embed(self, image):
        vector = self.encoder(self.transform(image).unsqueeze(0).to(self.device))
        return torch.nn.functional.normalize(vector).cpu().numpy()

    def __call__(self, image):
        result = self.detector.predict(image, conf=.25, verbose=False)[0]
        matches = []
        for box in result.boxes:
            coords = box.xyxy[0].round().int().tolist()
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            scores, ids = self.index.search(self.embed(image.crop(coords)), len(self.labels))
            sku = self.labels[ids[0, 0]]
            second = next(s for s, i in zip(scores[0], ids[0]) if self.labels[i] != sku)
            matches.append(dict(sku=sku, box=coords, detection=float(box.conf.item()),
                                similarity=float(scores[0, 0]), margin=float(scores[0, 0] - second)))
        return matches
