import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift

def ideal_notch_reject_filter(M, N, centers, D0):
    H = np.ones((M, N), dtype=np.float64)
    y, x = np.mgrid[0:M, 0:N]
    center_y, center_x = M // 2, N // 2
    all_centers = []
    
    for cy, cx in centers:
        all_centers.append((cy, cx))
        symmetric_cy = M - cy
        symmetric_cx = N - cx
        if (cy != center_y or cx != center_x) and (symmetric_cy, symmetric_cx) not in centers:
             all_centers.append((symmetric_cy, symmetric_cx))

    for uk, vk in all_centers:
        Dk = np.sqrt((x - vk)**2 + (y - uk)**2)

        notch_filter_segment = np.zeros_like(H)
        notch_filter_segment[Dk < D0] = 1 
        H[notch_filter_segment == 1] = 0

    return H

file_name_1 = 'astronaut-interference.tif'
img_1 = cv2.imread(file_name_1, cv2.IMREAD_GRAYSCALE)

if img_1 is None:
    print(f"錯誤：無法載入影像 {file_name_1}，請檢查檔案路徑。")
else:
    M, N = img_1.shape
    
    F = fftshift(fft2(img_1))
    magnitude_spectrum_1 = np.abs(F)
    center_y, center_x = M // 2, N // 2
    
    temp_spectrum = magnitude_spectrum_1.copy()
    temp_spectrum[center_y-10:center_y+10, center_x-10:center_x+10] = 0
    
    peak_coords = np.argpartition(temp_spectrum.flatten(), -4)[-4:]
    peak_y_all, peak_x_all = np.unravel_index(peak_coords, magnitude_spectrum_1.shape)
    
    noise_centers_1 = []
    for py, px in zip(peak_y_all, peak_x_all):
        if not (center_y - 10 <= py <= center_y + 10 and center_x - 10 <= px <= center_x + 10):
            is_symmetric_pair = False
            for ny, nx in noise_centers_1:
                if abs(py - (M-ny)) < 5 and abs(px - (N-nx)) < 5:
                    is_symmetric_pair = True
                    break
            if not is_symmetric_pair:
                noise_centers_1.append((py, px))

    D0_1 = 5 
    
    H_1 = ideal_notch_reject_filter(M, N, noise_centers_1, D0_1)
    G_1 = F * H_1 

    g_1 = np.real(ifft2(fftshift(G_1)))

    g_1_processed = cv2.normalize(g_1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    
    axes[0, 0].imshow(img_1, cmap='gray'); axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
  
    magnitude_spectrum_log = 20 * np.log(np.abs(F) + 1)
    axes[0, 1].imshow(magnitude_spectrum_log, cmap='gray'); axes[0, 1].set_title('Frequency Spectrum (FFT)')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(H_1, cmap='gray'); axes[1, 0].set_title(f'Notch Filter (D0={D0_1})')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(g_1_processed, cmap='gray'); axes[1, 1].set_title('Final Processed Image (Denoised)')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show() 
    