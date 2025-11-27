import cv2
import numpy as np
import os

# --- 設定和載入圖像 ---
img_path = 'hiddenobject.jpg'
output_dir = 'output_results'

# 創建輸出目錄 (如果不存在)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 讀取圖像並轉換為灰階 (這是 Type Error 的常見原因，這裡確保載入)
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print(f"錯誤: 無法載入圖像於 '{img_path}'。請確保文件存在且路徑正確。")
    exit()

print(f"圖像 '{img_path}' 載入成功，尺寸: {img.shape}")
print("-" * 30)

# -----------------------------------------------------
# --- 方法一：直方圖統計方法 - 灰階值拉伸 (Global Contrast Stretching) ---
# -----------------------------------------------------

def global_contrast_stretching(image, r_min, r_max):
    # 創建輸出圖像
    stretched_img = np.zeros_like(image, dtype=np.uint8)
    
    # 鎖定目標灰階範圍 (0到15)
    mask = (image >= r_min) & (image <= r_max)
    
    # 執行線性拉伸: g = (f - r_min) * (255 / (r_max - r_min))
    stretched_pixels = (image[mask].astype(np.float32) - r_min) * (255.0 / (r_max - r_min))
    
    # 將拉伸結果寫回圖像
    stretched_img[mask] = np.clip(stretched_pixels, 0, 255).astype(np.uint8)
    
    # 將所有大於 r_max 的背景像素設為 255 (白色)
    stretched_img[image > r_max] = 255
    
    return stretched_img

# 參數設定
r_min_global = 0
r_max_global = 15 

# 執行並儲存結果
stretched_result = global_contrast_stretching(img, r_min_global, r_max_global)
output_path_stretch = os.path.join(output_dir, '1_Global_Stretching_Result.jpg')
cv2.imwrite(output_path_stretch, stretched_result)
print(f"1. 直方圖統計方法 (灰階值拉伸) 完成。結果儲存於: {output_path_stretch}")
print(f"   參數: r_min={r_min_global}, r_max={r_max_global}")
print("-" * 30)

# -----------------------------------------------------
# --- 方法二：局部增強方法 - 自適應直方圖均衡 (CLAHE) ---
# -----------------------------------------------------

# 參數設定
clip_limit_clahe = 2.0      # 剪裁限制
tile_grid_size_clahe = (8, 8) # 網格大小

# 創建 CLAHE 物件並應用
clahe = cv2.createCLAHE(clipLimit=clip_limit_clahe, 
                        tileGridSize=tile_grid_size_clahe)

clahe_result = clahe.apply(img)

# 儲存結果
output_path_clahe = os.path.join(output_dir, '2_CLAHE_Result.jpg')
cv2.imwrite(output_path_clahe, clahe_result)
print(f"2. 局部增強方法 (CLAHE) 完成。結果儲存於: {output_path_clahe}")
print(f"   參數: Clip Limit={clip_limit_clahe}, Grid Size={tile_grid_size_clahe}")
print("-" * 30)