import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftshift, ifftshift

def center_transform(img):
    """將影像進行中心化處理 (對應您的 MATLAB 邏輯)"""
    M, N = img.shape
    u = np.arange(M)
    v = np.arange(N)
    X, Y = np.meshgrid(v, u) 
    D = X + Y
    return img * ((-1) ** D)

def filter_H_no_shift(M, N, a, b, T):
    """運動 PSF (H) - 移除相移項，僅保留振幅"""
    u = np.arange(M) - M / 2
    v = np.arange(N) - N / 2
    V_mesh, U_mesh = np.meshgrid(v, u) 
    D = (V_mesh * b + U_mesh * a) * np.pi
    
    epsilon = 1e-12
    output = np.where(np.abs(D) < epsilon, 
                      T, 
                      T / D * np.sin(D))
    return output

def wiener_filter1(k, F_fft, H):
    """應用維納濾波器"""
    H2 = np.abs(H)**2
    H_stabilized = np.where(np.abs(H) > 1e-6, H, 1e-6)
    W = (1.0 / H_stabilized) * (H2 / (H2 + k))
    return W

def read_image_and_convert_to_gray_float(filename):
    """讀取圖像並轉換為灰度浮點數 (0-1)"""
    try:
        img = plt.imread(filename)
    except: 
        return None
        
    if img.ndim == 3:
        img_gray = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
    else:
        img_gray = img
        
    img_float = img_gray.astype(np.float64)
    if img_float.max() > 1.0:
        img_float /= 255.0
        
    return img_float

fig_original = read_image_and_convert_to_gray_float('book-cover-blurred.tif')
if fig_original is None: 
    print("錯誤：book-cover-blurred.tif 無法載入，請確認檔案。")
    exit()

H_book, W_book = fig_original.shape
F_book = fft2(center_transform(fig_original))

a_motion = 0.1 
b_motion = 0.1
T_motion = 1
h_no_shift = filter_H_no_shift(H_book, W_book, a_motion, b_motion, T_motion)
threshold_stab = 1e-6

# --- 1. 逆濾波 (無穩定化) ---
inverse_restored_fft = F_book / np.where(np.abs(h_no_shift) > threshold_stab, h_no_shift, threshold_stab) 
inverse_restored_raw = np.clip(np.real(ifftshift(ifft2(inverse_restored_fft))), 0, 1)

# --- 2. 維納濾波 (K=0.001) ---
k_wiener_motion = 0.001 
wiener_restored_book_fft = wiener_filter1(k_wiener_motion, F_book, h_no_shift)
wiener_restored_book_raw = np.clip(np.real(ifftshift(ifft2(wiener_restored_book_fft * F_book))), 0, 1)

# *** 修正位置偏移 (半週期平移) ***
SHIFT_Y_2 = H_book // 2
SHIFT_X_2 = W_book // 2

inverse_restored = np.roll(np.roll(inverse_restored_raw, SHIFT_Y_2, axis=0), SHIFT_X_2, axis=1)
wiener_restored_book = np.roll(np.roll(wiener_restored_book_raw, SHIFT_Y_2, axis=0), SHIFT_X_2, axis=1)

# --- 輸出結果與繪圖 ---
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1); plt.imshow(fig_original, cmap='gray'); plt.title('Book Cover 原始模糊影像')
plt.subplot(1, 3, 2); plt.imshow(inverse_restored, cmap='gray'); plt.title(f'逆濾波恢復 (位置已修正)')
plt.subplot(1, 3, 3); plt.imshow(wiener_restored_book, cmap='gray'); plt.title(f'維納濾波恢復 (K={k_wiener_motion}) [位置修正]')
plt.suptitle('Book-cover-blurred.tif (運動模糊) 復原結果')
plt.show()

print("Book Cover 復原程式碼執行完成。")