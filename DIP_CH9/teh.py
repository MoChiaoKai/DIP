import cv2
import numpy as np
import os
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

# ======================================================================
# 初始化 TrOCR（英文手寫專用模型）
# ======================================================================
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")


# ======================================================================
# TrOCR OCR 統一函式
# ======================================================================
def trocr_ocr(image, filename, report_list):

    # 灰階 → RGB → PIL image（TrOCR 必須吃 RGB）
    if len(image.shape) == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = image

    pil_img = Image.fromarray(rgb)

    # TrOCR 推論
    pixel_values = processor(pil_img, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # 輸出文字檔
    txt_name = f"{filename.split('.')[0]}.txt"
    with open(txt_name, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[{filename}] TrOCR 辨識完成 -> {txt_name}")

    report_list.append((filename, text))
    return text


# ======================================================================
# 形態學重建函式（保留你的原始版本）
# ======================================================================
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


# ======================================================================
# 任務 1：修補破碎文字
# ======================================================================
def handle_text_broken(img_gray):

    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    num_white = np.sum(binary == 255)
    num_black = np.sum(binary == 0)
    if num_white > num_black:
        binary = 255 - binary  

    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    return 255 - dilated


# ======================================================================
# 任務 2：清除邊界接觸物件
# ======================================================================
def handle_border_clearing(img_gray):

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


# ======================================================================
# 任務 3：去除正弦陰影
# ======================================================================
def handle_sineshade(img_gray):

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 30))
    bg = cv2.morphologyEx(img_gray, cv2.MORPH_CLOSE, kernel)

    corrected = cv2.divide(img_gray, bg, scale=255)
    _, binary = cv2.threshold(corrected, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    return binary


# ======================================================================
# 任務 4：去除斑點陰影
# ======================================================================
def handle_spotshade(img_gray):

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (80, 80))
    bg = cv2.morphologyEx(img_gray, cv2.MORPH_CLOSE, kernel)

    corrected = cv2.divide(img_gray, bg, scale=255)
    _, binary = cv2.threshold(corrected, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    return binary


# ======================================================================
# 主程式（所有 OCR 均為 TrOCR）
# ======================================================================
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

    # ---- 第一組 ----
    for filename, func in tasks1:

        if not os.path.exists(filename):
            alt = filename.replace('.tif', '.png')
            if os.path.exists(alt):
                filename = alt
            else:
                print(f"錯誤：找不到 {filename}")
                continue

        img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("讀取失敗:", filename)
            continue

        result_img = func(img)
        print(f"影像處理完成：{filename}")

        trocr_ocr(result_img, filename, report_images)

    # ---- 第二組 ----
    for filename, func in tasks2:

        if not os.path.exists(filename):
            alt = filename.replace('.tif', '.png')
            if os.path.exists(alt):
                filename = alt
            else:
                print(f"錯誤：找不到 {filename}")
                continue

        img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("讀取失敗:", filename)
            continue

        result_img = func(img)
        print(f"影像處理完成：{filename}")

        trocr_ocr(result_img, filename, report_images)

    print("\n所有作業處理完畢！")
