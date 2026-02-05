from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from io import BytesIO
from PIL import Image
import base64

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):
    contents = await file.read()

    # Load image
    img = Image.open(BytesIO(contents)).convert("RGB")
    image = np.array(img)

    # CLAHE
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)

    # Denoising
    enhanced = cv2.fastNlMeansDenoisingColored(
        enhanced, None, 10, 10, 7, 21
    )

    # Convert to PNG bytes
    output = Image.fromarray(enhanced)
    buffer = BytesIO()
    output.save(buffer, format="PNG")
    png_bytes = buffer.getvalue()

    # Encode as Base64
    encoded = base64.b64encode(png_bytes).decode("utf-8")

    return {
        "image_base64": encoded
    }
