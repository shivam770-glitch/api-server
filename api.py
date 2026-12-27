from fastapi import FastAPI, Response
import httpx
import cv2
import numpy as np

app = FastAPI()
TARGET_API = "https://apis.hsdevs.pro"

def remove_watermark_sharp(img_bytes: bytes, box_ratios: tuple, thresh_val: int = 165) -> bytes:
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return img_bytes

    h, w, _ = img.shape
    x1_r, y1_r, x2_r, y2_r = box_ratios
    x1, y1 = int(w * x1_r), int(h * y1_r)
    x2, y2 = int(w * x2_r), int(h * y2_r)

    # Sirf watermark wale chhote hisse ko extract karein
    roi = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Sirf bright/white text pixels ko detect karein (poore box ko nahi)
    _, text_mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    # Text ke kinare (shadow/anti-aliasing) cover karne ke liye halka dilate karein
    kernel = np.ones((3, 3), np.uint8)
    text_mask = cv2.dilate(text_mask, kernel, iterations=2)

    # Full image size ka mask banakar sirf text pixels par lagayein
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = text_mask

    # Chhote radius (3) se inpaint karein taaki bilkul blur na aaye
    cleaned = cv2.inpaint(img, full_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    _, buffer = cv2.imencode(".png", cleaned)
    return buffer.tobytes()

@app.get("/")
@app.head("/")
async def home():
    return {"status": "OpenCV Sharp Image Proxy Running"}

@app.get("/profile")
async def clean_profile(uid: str):
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.get(f"{TARGET_API}/profile", params={"uid": uid})
        if res.status_code != 200:
            return Response(content="Image fetch failed", status_code=res.status_code)

        # Profile banner par sirf text pixels clean karein
        clean_bytes = remove_watermark_sharp(res.content, (0.48, 0.42, 0.72, 0.60), thresh_val=150)
        return Response(content=clean_bytes, media_type="image/png")

@app.get("/outfit")
async def clean_outfit(uid: str):
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.get(f"{TARGET_API}/outfit", params={"uid": uid})
        if res.status_code != 200:
            return Response(content="Image fetch failed", status_code=res.status_code)

        # Outfit card par sirf text pixels clean karein
        clean_bytes = remove_watermark_sharp(res.content, (0.37, 0.56, 0.63, 0.64), thresh_val=160)
        return Response(content=clean_bytes, media_type="image/png")
