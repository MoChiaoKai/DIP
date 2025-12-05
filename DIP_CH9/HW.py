import cv2
import numpy as np
import pytesseract
import os
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

def imreconstruct(marker, mask, kernel=None):
    if kernel is None:
        kernel = np.ones((3, 3), np.uint8)
    
    current_marker = marker.copy()
    
    while True:
        dilated = cv2.dilate(current_marker, kernel)
        next_marker = cv2.bitwise_and(dilated, mask)
        if np.array_equal(current_marker, next_marker):
            break
        current_marker = next_marker
    return current_marker

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import cv2

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")
"""
def trocr_ocr(image, filename, report_list):
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    pixel_values = processor(pil_img, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    txt_name = f"{filename.split('.')[0]}.txt"
    output_name = f"processed_{filename}.png"
    cv2.imwrite(output_name, image)
    with open(txt_name, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[{filename}] TrOCR 辨識完成 -> {txt_name}")
    report_list.append((filename, text))
"""

def preprocess_cursive(img):
    # 1. 灰階
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # 2. 局部對比增強 (CLAHE) --- 草寫辨識提升明顯
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 3. 輕微雙邊濾波（去噪但不模糊邊界）
    filtered = cv2.bilateralFilter(enhanced, d=7, sigmaColor=50, sigmaSpace=50)

    # 4. 放大（TrOCR 越大越準）
    scale = 2.5
    upscaled = cv2.resize(filtered, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 5. Gray → RGB（TrOCR 必須吃 RGB）
    rgb = cv2.cvtColor(upscaled, cv2.COLOR_GRAY2RGB)

    return rgb


# --------------------------------------------------
# OCR 主函式（保留你的輸入輸出）
# --------------------------------------------------
def custom_cursive_ocr(image, filename, report_list):
    # 前處理
    processed = preprocess_cursive(image)

    # 儲存前處理後的影像
    output_name = f"processed_{filename}.png"
    cv2.imwrite(output_name, processed)

    # TrOCR 推論
    pil_img = Image.fromarray(processed)
    pixel_values = processor(pil_img, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # 儲存文字
    txt_name = f"{filename.split('.')[0]}.txt"
    with open(txt_name, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[{filename}] 草寫 OCR 完成 → {txt_name}")
    report_list.append((filename, text))

    return text

def save_and_ocr(image, filename, report_list):
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    if np.mean(image) < 128:
        image = 255 - image
    output_name = f"processed_{filename}.png"
    cv2.imwrite(output_name, image)
    try:
        text = pytesseract.image_to_string(image, lang='eng', config='--psm 6')
        txt_name = f"{filename.split('.')[0]}.txt"
        with open(txt_name, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"[{filename}] 處理完成 -> 圖片: {output_name}, 文字檔: {txt_name}")
    except Exception as e:
        print(f"[{filename}] OCR 失敗 (請檢查 Tesseract 路徑): {e}")
    report_list.append((filename, image))

def handle_text_broken(img_gray):
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    num_white = np.sum(binary == 255)
    num_black = np.sum(binary == 0)
    if num_white > num_black:
        print("  -> 偵測到白底黑字，進行反轉以利形態學操作...")
        binary = 255 - binary
    else:
        print("  -> 偵測到黑底白字，保持原樣...")
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    result = 255 - dilated
    return result

def handle_border_clearing(img_gray):
    print("正在處理 text.tif: 使用重建 (Reconstruction) 清除邊界物件...")
    _, I = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if np.mean(I) > 128:
        I = 255 - I
    F = np.zeros_like(I)
    h, w = I.shape
    F[0, :] = I[0, :]
    F[h-1, :] = I[h-1, :]
    F[:, 0] = I[:, 0]
    F[:, w-1] = I[:, w-1]
    border_objects = imreconstruct(F, I)
    result = cv2.subtract(I, border_objects)
    return result

def handle_sineshade(img_gray):
    print("正在處理 text-sineshade: 使用背景除法消除黑色條紋陰影...")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 30))
    bg_estimate = cv2.morphologyEx(img_gray, cv2.MORPH_CLOSE, kernel)
    corrected = cv2.divide(img_gray, bg_estimate, scale=255)
    _, binary = cv2.threshold(corrected, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary

def handle_spotshade(img_gray):
    print("正在處理 text-spotshade: 使用背景除法消除周圍陰影...")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (80, 80))
    bg_estimate = cv2.morphologyEx(img_gray, cv2.MORPH_CLOSE, kernel)
    corrected = cv2.divide(img_gray, bg_estimate, scale=255)
    _, binary = cv2.threshold(corrected, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary

if __name__ == "__main__":
    tasks1 = [
        ("text-broken.tif", handle_text_broken),
        ("text.tif", handle_border_clearing)
    ]
    tasks2 = [
        ("text-sineshade.tif", handle_sineshade),
        ("text-spotshade.tif", handle_spotshade)
    ]
    report_images = []
    for filename, func in tasks1:
        if not os.path.exists(filename):
            png_name = filename.replace('.tif', '.png')
            if os.path.exists(png_name):
                filename = png_name
            else:
                print(f"錯誤: 找不到檔案 {filename} (或 .png 版本)")
                continue
        img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"錯誤: 無法讀取影像內容 {filename}")
            continue
        result_img = func(img)
        save_and_ocr(result_img, filename, report_images)
    for filename, func in tasks2:
        if not os.path.exists(filename):
            png_name = filename.replace('.tif', '.png')
            if os.path.exists(png_name):
                filename = png_name
            else:
                print(f"錯誤: 找不到檔案 {filename} (或 .png 版本)")
                continue
        img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"錯誤: 無法讀取影像內容 {filename}")
            continue
        result_img = func(img)
        custom_cursive_ocr(result_img, filename, report_images)
    print("\n所有作業處理完畢。")