from fastapi import FastAPI, Response
import httpx
import cv2
import numpy as np

app = FastAPI()
TARGET_API = "https://apis.hsdevs.pro"

def remove_watermark(img_bytes: bytes) -> bytes:
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    h, w, _ = img.shape

    # @mujahid.py wale area ka mask
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1 = int(w * 0.48), int(h * 0.42)
    x2, y2 = int(w * 0.72), int(h * 0.60)
    mask[y1:y2, x1:x2] = 255

    # OpenCV Inpainting se watermark clean karna
    cleaned = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    _, buffer = cv2.imencode(".png", cleaned)
    return buffer.tobytes()

@app.get("/")
async def home():
    return {"status": "OpenCV Image Proxy Running"}

@app.get("/profile")
async def clean_profile(uid: str):
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.get(f"{TARGET_API}/profile", params={"uid": uid})
        if res.status_code != 200:
            return Response(content="Image fetch failed", status_code=res.status_code)

        clean_bytes = remove_watermark(res.content)
        return Response(content=clean_bytes, media_type="image/png")