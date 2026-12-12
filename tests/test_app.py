"""API integration uses a temporary synthetic checkpoint, never a submitted model."""
from io import BytesIO
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
import torch
from torchvision import models

from app.artifact import sha256
from app.main import app
# Load by filename because the installed Kaggle CLI also owns the name "kaggle".
spec = importlib.util.spec_from_file_location("assignment_train", Path(__file__).resolve().parents[1] / "kaggle/train.py")
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
PREPROCESSING, read_batch = training.PREPROCESSING, training.read_batch


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.directory.name)
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 101)
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.bias.zero_()
            model.fc.bias[0] = 10
        cls.classes = [f"test_class_{i}" for i in range(101)]
        torch.save(dict(architecture="resnet50", state_dict=model.state_dict(), classes=cls.classes,
                        preprocessing=PREPROCESSING, student_id="FA23-BCS-119", model_version="build-test",
                        trained_on_batch="none"), cls.folder / "model.pt")
        cls.metrics = dict(accuracy=.8, model_version="build-test", trained_on_batch="none", gpus=2,
                           train_minutes=58.4, student_id="FA23-BCS-119", model_sha256=sha256(cls.folder / "model.pt"))
        (cls.folder / "metrics.json").write_text(json.dumps(cls.metrics))
        cls.environment = patch.dict(os.environ, MODEL_DIR=str(cls.folder))
        cls.environment.start()
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.environment.stop()
        cls.directory.cleanup()

    def test_accuracy_contract(self):
        response = self.client.get("/accuracy")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {k:v for k,v in self.metrics.items() if k != "model_sha256"})

    def test_real_model_forward_and_required_upload_field(self):
        contents = BytesIO()
        Image.new("RGB", (320, 240), "orange").save(contents, format="JPEG")
        response = self.client.post("/predict", files={"image": ("food.jpg", contents.getvalue(), "image/jpeg")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], self.classes[0])
        self.assertTrue(0 <= response.json()["confidence"] <= 1)
        self.assertEqual(self.client.post("/predict", files={"wrong": ("x", b"x")}).status_code, 422)

    def test_invalid_image_is_rejected(self):
        self.assertEqual(self.client.post("/predict", files={"image": ("x.jpg", b"not an image")}).status_code, 400)

    def test_large_image_upload_is_rejected(self):
        self.assertEqual(self.client.post("/predict", files={"image": ("x.jpg", b"x" * (10*1024*1024+1))}).status_code, 413)

    def test_home_and_health(self):
        self.assertIn("What’s on your plate?", self.client.get("/").text)
        self.assertEqual(self.client.get("/health").json()["model_version"], "build-test")


class BatchTests(unittest.TestCase):
    def test_cached_evaluation_matches_serving_preprocessing_and_keeps_csv_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'images/pizza').mkdir(parents=True)
            pixels=training.np.arange(311*257*3,dtype=training.np.uint8).reshape(257,311,3)
            Image.fromarray(pixels).save(root/'images/pizza/1.jpg')
            rows=[('pizza/1','apple_pie')]
            original=training.FoodImages(root,rows,['apple_pie','pizza'],False)
            cached=training.CachedFoodImages(root,rows,['apple_pie','pizza'],False)
            raw,label=cached[0]
            actual=training.transforms.Normalize(PREPROCESSING['mean'],PREPROCESSING['std'])(raw.float()/255)
            expected,expected_label=original[0]
            torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)
            self.assertEqual(label,expected_label)
            self.assertEqual(label,0)

    def test_replay_adds_exactly_thirty_thousand_images_beyond_the_batch(self):
        train_ids = [f"apple_pie/{index}" for index in range(32000)]
        batch = [(image_id, "pizza") for image_id in train_ids[:1000]]
        rows = training.retraining_rows(train_ids, batch, seed=119)
        self.assertEqual(len(rows), 31000)
        self.assertEqual(rows[:1000], batch)
        replay_ids = [image_id for image_id, _ in rows[1000:]]
        self.assertEqual(len(set(replay_ids)), 30000)
        self.assertFalse(set(replay_ids) & set(train_ids[:1000]))
        self.assertTrue(set(replay_ids) <= set(train_ids))

    def read(self, body, test_ids=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.csv"
            path.write_text("image_id,label\n" + body)
            return read_batch(path, {"apple_pie", "pizza"}, test_ids or set(), {"apple_pie/1", "pizza/2"})

    def test_csv_label_is_authoritative(self):
        self.assertEqual(self.read("apple_pie/1,pizza\n"), [("apple_pie/1", "pizza")])

    def test_test_set_cannot_enter_training(self):
        with self.assertRaisesRegex(ValueError, "test.txt"):
            self.read("apple_pie/1,apple_pie\n", {"apple_pie/1"})

    def test_unknown_or_duplicate_batch_rows_are_rejected(self):
        for body in ("apple_pie/999,apple_pie\n", "apple_pie/1,unknown\n", "../1,pizza\n",
                     "apple_pie/1,pizza\napple_pie/1,pizza\n", ""):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.read(body)


if __name__ == "__main__":
    unittest.main()
