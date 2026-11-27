"""FastAPI service for the thesis pipeline."""
import os
from contextlib import asynccontextmanager
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from .inference import InvalidClinicalValue, Predictor

WEIGHTS_DIR = os.getenv("WEIGHTS_DIR", "weights")
THRESHOLD = float(os.getenv("THRESHOLD", "0.34"))
MAX_UPLOAD_MB = 20

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models ONCE when the server starts, not on every request.
    state["predictor"] = Predictor(WEIGHTS_DIR, threshold=THRESHOLD)
    yield
    state.clear()


app = FastAPI(
    title="Explainable Multimodal Breast Cancer Classifier",
    description="CBIS-DDSM mass cases: U-Net attention + EfficientNet-B0 with clinical MLP + Grad-CAM++. "
                "Research project, not a medical device.",
    version="1.0.0",
    lifespan=lifespan,
)


class Prediction(BaseModel):
    prob_malignant: float = Field(description="Probability of malignancy, 0 to 1")
    label: Literal["benign", "malignant"]
    threshold: float

def clinical_form(
    breast_density: int = Form(..., ge=1, le=4, description="BI-RADS breast density, 1-4"),
    image_view: Literal["CC", "MLO"] = Form(...),
    mass_shape: str = Form(..., examples=["OVAL"]),
    mass_margins: str = Form(..., examples=["CIRCUMSCRIBED"]),
    assessment: int = Form(..., ge=0, le=5, description="BI-RADS assessment, 0-5"),
) -> dict:
    return {"breast_density": breast_density, "image_view": image_view, "mass_shape": mass_shape,
            "mass_margins": mass_margins, "assessment": assessment}


def read_upload(file: UploadFile) -> bytes:
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image is larger than {MAX_UPLOAD_MB} MB.")
    return data


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "predictor" in state}


# The endpoints are plain "def", not "async def": the model work is CPU-heavy and
# would block the event loop. FastAPI runs plain "def" endpoints in a thread pool.
@app.post("/predict", response_model=Prediction)
def predict(
    file: UploadFile = File(..., description="Mammogram image (JPEG or PNG)"),
    clinical: dict = Depends(clinical_form),
):
    data = read_upload(file)
    try:
        return state["predictor"].predict(data, clinical)
    except InvalidClinicalValue as e:
        raise HTTPException(status_code=422, detail={"field": e.column, "value": e.value, "allowed": e.allowed})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/explain", responses={200: {"content": {"image/png": {}}}})
def explain(
    file: UploadFile = File(..., description="Mammogram image (JPEG or PNG)"),
    clinical: dict = Depends(clinical_form),
):
    data = read_upload(file)
    predictor = state["predictor"]
    try:
        result = predictor.predict(data, clinical)
        overlay = predictor.explain(data, clinical)
    except InvalidClinicalValue as e:
        raise HTTPException(status_code=422, detail={"field": e.column, "value": e.value, "allowed": e.allowed})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _, png = cv2.imencode(".png", overlay)
    return Response(content=png.tobytes(), media_type="image/png",
                    headers={"X-Label": result["label"], "X-Prob-Malignant": str(result["prob_malignant"])})
