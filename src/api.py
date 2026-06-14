"""
FastAPI Backend for Crop Type & Moisture Analysis.
Provides RESTful endpoints for model inference.
"""

import os
import sys
import io
import json
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict import Predictor
from src.utils import load_config

app = FastAPI(
    title="CropVision AI API",
    description="API for Crop Type Classification and Moisture Estimation",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Predictor instance (loaded on startup)
predictor = None

@app.on_event("startup")
async def startup_event():
    """Load the model when the API starts."""
    global predictor
    try:
        config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
        model_path = os.path.join(PROJECT_ROOT, "models", "best_model.pth")
        
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}...")
            predictor = Predictor(model_path=model_path, config=config)
        else:
            print("Warning: best_model.pth not found. Using untrained demo model.")
            predictor = Predictor(model_path=None, config=config)
    except Exception as e:
        print(f"Error loading model: {e}")
        # We don't fail startup so the health check can still pass, 
        # but predictions will fail.

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "model_loaded": predictor is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Run crop classification and moisture estimation on an uploaded image.
    Accepts GeoTIFF, PNG, JPG, or NPY arrays.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Read file contents
        contents = await file.read()
        
        # Determine how to parse based on extension
        filename = file.filename.lower()
        
        if filename.endswith(".npy"):
            # NPY arrays directly
            image_array = np.load(io.BytesIO(contents))
        elif filename.endswith((".tif", ".tiff")):
            # Rasterio/GeoTIFF (requires writing to temp file as rasterio prefers files)
            temp_path = os.path.join("/tmp", f"temp_{file.filename}")
            with open(temp_path, "wb") as f:
                f.write(contents)
            
            try:
                import rasterio
                with rasterio.open(temp_path) as src:
                    image_array = src.read().astype(np.float32)
            except ImportError:
                # Fallback to PIL if rasterio is missing
                pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
                image_array = pil_img
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        else:
            # Standard images (PNG, JPG)
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            image_array = pil_img

        # Run prediction
        result = predictor.predict(image_array)
        
        # Return serializable result
        return result

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
