import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

img = Image.open("car-moire-pattern.tif").convert("L")
f = np.array(img, dtype=np.float32)

F = np.fft.fftshift(np.fft.fft2(f))
mag = np.log1p(np.abs(F))

D0 = 15   # 半徑加大以完全涵蓋能量爆發
n = 6    # 階數略低，使過渡平滑

relative_shifts = [
    (-40, 30),   
    (-40, -30),  
    (-80, 30),   
    (-80, -30),  
]

rows, cols = f.shape
crow, ccol = rows // 2, cols // 2
U, V = np.meshgrid(np.arange(cols), np.arange(rows))
H = np.ones_like(F, dtype=np.float32)
eps = 1e-9

# === 建立 Butterworth Notch Reject Filter ===
for du, dv in relative_shifts:
    uk = ccol + dv
    vk = crow + du
    uk_sym = ccol - dv
    vk_sym = crow - du

    Dk = np.sqrt((U - uk)**2 + (V - vk)**2)
    Dk_sym = np.sqrt((U - uk_sym)**2 + (V - vk_sym)**2)
    Dk = np.maximum(Dk, eps)
    Dk_sym = np.maximum(Dk_sym, eps)

    Hk = 1 / (1 + (D0 / Dk)**(2*n))
    Hk_sym = 1 / (1 + (D0 / Dk_sym)**(2*n))
    H *= Hk * Hk_sym

# === 套用濾波器 ===
F_filtered = F * H
f_filtered = np.real(np.fft.ifft2(np.fft.ifftshift(F_filtered)))
f_filtered = np.clip(f_filtered, 0, 255).astype(np.uint8)

# === 顯示結果 ===
plt.figure(figsize=(12,8))
plt.subplot(2,3,1), plt.title("Original image"), plt.imshow(f, cmap='gray'), plt.axis('off')
plt.subplot(2,3,2), plt.title("Log Spectrum (original)"), plt.imshow(mag, cmap='gray'), plt.axis('off')
plt.subplot(2,3,4), plt.title("Filtered Spectrum"), plt.imshow(np.log1p(np.abs(F_filtered)), cmap='gray'), plt.axis('off')
plt.subplot(2,3,5), plt.title("Filtered image"), plt.imshow(f_filtered, cmap='gray'), plt.axis('off')
plt.tight_layout()
plt.show()
