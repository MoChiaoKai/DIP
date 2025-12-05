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

def butterworth_lowpass_filter(M, N, D0, n):
    """巴特沃斯低通濾波器"""
    u = np.arange(M) - M / 2
    v = np.arange(N) - N / 2
    V_mesh, U_mesh = np.meshgrid(v, u) 
    D = np.sqrt(V_mesh**2 + U_mesh**2)
    return 1.0 / (1.0 + (D / D0)**(2 * n))

def filter_H1(M, N, k, o):
    """湍流 PSF (H1): exp(-k * D^o)"""
    u = np.arange(M) - M / 2
    v = np.arange(N) - N / 2
    [V, U] = np.meshgrid(v, u)
    D_power = (V**2 + U**2)**(o)
    return np.exp(-k * D_power)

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

fig_float = read_image_and_convert_to_gray_float('Fig5.25.jpg')
if fig_float is None: 
    print("錯誤：Fig5.25.jpg 無法載入，請確認檔案。")
    exit()

H_1, W_1 = fig_float.shape
F_1 = fft2(center_transform(fig_float))

# --- PSF (k=0.0025, o=5/6) ---
k_turb = 0.0025
o_turb = 5/6
f = filter_H1(H_1, W_1, k_turb, o_turb)
threshold_stab = 1e-6

# --- 1. 限制逆濾波 (LPF: D0=30, n=10) ---
D0 = 30; n = 10
butter = butterworth_lowpass_filter(H_1, W_1, D0, n)
res_filter = (F_1 / np.where(np.abs(f) > threshold_stab, f, threshold_stab)) * butter
lpf_fig_raw = np.clip(np.real(ifftshift(ifft2(res_filter))), 0, 1)

# --- 2. 維納濾波 (K=0.001) ---
k_wiener_turb = 0.001
wiener_restored_turb_fft = wiener_filter1(k_wiener_turb, F_1, f)
wiener_fig_raw = np.clip(np.real(ifftshift(ifft2(wiener_restored_turb_fft * F_1))), 0, 1)


# *** 修正位置偏移 (半週期平移) ***
SHIFT_Y_1 = H_1 // 2
SHIFT_X_1 = W_1 // 2

lpf_fig = np.roll(np.roll(lpf_fig_raw, SHIFT_Y_1, axis=0), SHIFT_X_1, axis=1)
wiener_fig = np.roll(np.roll(wiener_fig_raw, SHIFT_Y_1, axis=0), SHIFT_X_1, axis=1)


# --- 輸出結果與繪圖 ---
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1); plt.imshow(fig_float, cmap='gray'); plt.title('原始退化影像 (Fig5.25)')
plt.subplot(1, 3, 2); plt.imshow(lpf_fig, cmap='gray'); plt.title(f'限制逆濾波 (LPF D0={D0}) [位置修正]')
plt.subplot(1, 3, 3); plt.imshow(wiener_fig, cmap='gray'); plt.title(f'維納濾波 (K={k_wiener_turb}) [位置修正]')
plt.suptitle('Fig5.25 (湍流模糊) 復原結果')
plt.show()

print("Fig5.25 復原程式碼執行完成。")