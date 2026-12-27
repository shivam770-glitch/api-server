from fastapi import FastAPI, Response
import httpx
import cv2
import numpy as np

app = FastAPI()
TARGET_API = "https://apis.hsdevs.pro"

def remove_watermark(img_bytes: bytes, box_ratios: tuple) -> bytes:
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return img_bytes

    h, w, _ = img.shape
    x1_r, y1_r, x2_r, y2_r = box_ratios

    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1 = int(w * x1_r), int(h * y1_r)
    x2, y2 = int(w * x2_r), int(h * y2_r)
    mask[y1:y2, x1:x2] = 255

    cleaned = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    _, buffer = cv2.imencode(".png", cleaned)
    return buffer.tobytes()

@app.get("/")
@app.head("/")
async def home():
    return {"status": "OpenCV Image Proxy Running"}

@app.get("/profile")
async def clean_profile(uid: str):
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.get(f"{TARGET_API}/profile", params={"uid": uid})
        if res.status_code != 200:
            return Response(content="Image fetch failed", status_code=res.status_code)

        # Profile banner par @mujahid.py ki position
        clean_bytes = remove_watermark(res.content, (0.48, 0.42, 0.72, 0.60))
        return Response(content=clean_bytes, media_type="image/png")

@app.get("/outfit")
async def clean_outfit(uid: str):
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.get(f"{TARGET_API}/outfit", params={"uid": uid})
        if res.status_code != 200:
            return Response(content="Image fetch failed", status_code=res.status_code)

        # Outfit card par @mujahid.py ki position
        clean_bytes = remove_watermark(res.content, (0.37, 0.56, 0.63, 0.64))
        return Response(content=clean_bytes, media_type="image/png")
