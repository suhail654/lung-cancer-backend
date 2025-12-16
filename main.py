from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import joblib

app = FastAPI(title="Lung Cancer KNN API")

# Allow Flutter to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for dev; you can restrict later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

clf = joblib.load("knn_lung.pkl")
meta = joblib.load("meta.pkl")

LABELS = meta["labels"]          # ["Bengin", "Malignant", "Normal"]
IMG_W, IMG_H = meta["img_size"]  # (100,100)

def preprocess_bytes_to_vector(image_bytes: bytes) -> np.ndarray:
    # decode image bytes -> grayscale like your training
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Cannot decode image")

    img = cv2.resize(img, (IMG_W, IMG_H))
    img = img.astype(np.float32) / 255.0

    vec = img.flatten().reshape(1, -1)  # shape (1, 10000)
    return vec

@app.get("/")
def root():
    return {"status": "ok", "model": "KNN", "classes": LABELS}

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    image_bytes = await image.read()
    x = preprocess_bytes_to_vector(image_bytes)

    pred_idx = int(clf.predict(x)[0])
    label = LABELS[pred_idx] if pred_idx < len(LABELS) else "Unknown"

    # KNN can return probabilities (if supported)
    prob = None
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(x)[0]  # array length 3
        prob = float(np.max(proba))
        probs = [float(p) for p in proba]
    else:
        probs = None

    return {
        "label": label,
        "class_index": pred_idx,
        "confidence": prob,
        "probabilities": probs,
    }
