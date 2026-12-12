"""Food-101 inference; startup fails if model and metrics disagree."""
from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torchvision import models, transforms

from app.artifact import REQUIRED, validate_artifact

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 25_000_000


@asynccontextmanager
async def lifespan(app):
    folder = Path(os.environ.get("MODEL_DIR", "artifacts"))
    metrics = validate_artifact(folder)
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "resnet50":
        raise ValueError("Unsupported model architecture")
    for field in ("student_id", "model_version", "trained_on_batch"):
        if checkpoint.get(field) != metrics[field]:
            raise ValueError(f"Checkpoint/metrics mismatch: {field}")
    classes = checkpoint["classes"]
    if len(classes) != 101 or len(set(classes)) != 101:
        raise ValueError("Expected 101 unique Food-101 class names")
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    app.state.model = model
    app.state.classes = classes
    app.state.metrics = metrics
    prep = checkpoint["preprocessing"]
    app.state.transform = transforms.Compose([
        transforms.Resize(prep["resize"]), transforms.CenterCrop(prep["crop"]),
        transforms.ToTensor(), transforms.Normalize(prep["mean"], prep["std"]),
    ])
    yield


app = FastAPI(title="FA23-BCS-119 Food-101", lifespan=lifespan)


@app.get("/accuracy")
def accuracy():
    return {key: app.state.metrics[key] for key in REQUIRED}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.metrics["model_version"]}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    contents = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image must be 10 MB or smaller")
    try:
        with Image.open(BytesIO(contents)) as uploaded:
            tensor = app.state.transform(ImageOps.exif_transpose(uploaded).convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Upload a valid image")
    with torch.inference_mode():
        probabilities = app.state.model(tensor.unsqueeze(0)).softmax(dim=1)[0]
        confidence, index = probabilities.max(dim=0)
    return {"label": app.state.classes[index.item()], "confidence": confidence.item()}


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
