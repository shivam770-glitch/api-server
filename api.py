from fastapi import FastAPI, Response
import httpx
import cv2
import numpy as np

app = FastAPI()
TARGET_API = "https://apis.hsdevs.pro"
BRAND_TEXT = "Croxy Corp"

def clean_and_add_brand(img_bytes: bytes, box_ratios: tuple, thresh_val: int = 140) -> bytes:
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return img_bytes

    h, w, _ = img.shape
    x1_r, y1_r, x2_r, y2_r = box_ratios
    x1, y1 = int(w * x1_r), int(h * y1_r)
    x2, y2 = int(w * x2_r), int(h * y2_r)

    # 1. Purana watermark (@mujahid.py) clean karein
    roi = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, text_mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    text_mask = cv2.dilate(text_mask, kernel, iterations=2)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = text_mask

    cleaned = cv2.inpaint(img, full_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    # 2. Usi exact jagah par "Croxy Corp" likhein (white text + black outline)
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(0.55, w / 1150.0)
    thickness = max(1, int(font_scale * 2))

    (tw, th), _ = cv2.getTextSize(BRAND_TEXT, font, font_scale, thickness)
    text_x = x1 + (x2 - x1 - tw) // 2
    text_y = y1 + (y2 - y1 + th) // 2

    # Black outline/shadow taaki text sharp aur readable lage
    cv2.putText(cleaned, BRAND_TEXT, (text_x, text_y), font, font_scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    # Crisp white text
    cv2.putText(cleaned, BRAND_TEXT, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    _, buffer = cv2.imencode(".png", cleaned)
    return buffer.tobytes()

@app.get("/")
@app.head("/")
async def home():
    return {"status": "Croxy Corp Image Proxy Running"}

@app.get("/profile")
async def clean_profile(uid: str):
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.get(f"{TARGET_API}/profile", params={"uid": uid})
        if res.status_code != 200:
            return Response(content="Image fetch failed", status_code=res.status_code)

        clean_bytes = clean_and_add_brand(res.content, (0.48, 0.42, 0.72, 0.60), thresh_val=145)
        return Response(content=clean_bytes, media_type="image/png")

@app.get("/outfit")
async def clean_outfit(uid: str):
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.get(f"{TARGET_API}/outfit", params={"uid": uid})
        if res.status_code != 200:
            return Response(content="Image fetch failed", status_code=res.status_code)

        clean_bytes = clean_and_add_brand(res.content, (0.37, 0.56, 0.63, 0.64), thresh_val=140)
        return Response(content=clean_bytes, media_type="image/png")
