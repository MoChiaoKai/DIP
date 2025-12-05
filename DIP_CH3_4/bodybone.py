import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = "Bodybone.bmp" 
KSIZE = 3 
PRE_BLUR_SIGMA = 21  #將sigma設定為21讓噪點不要那麼多
PRE_BLUR_KSIZE = 17  #將filter的大小設定為21使噪點不要那麼多
SOBEL_STRENGTH = 4.5 #江邊緣的增強強度設為4.5使其能夠清晰且不會太亮

img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

img_float = img.astype(np.float64)

img_float_smooth = cv2.GaussianBlur(img_float, (PRE_BLUR_KSIZE, PRE_BLUR_KSIZE), sigmaX=PRE_BLUR_SIGMA) #生成模糊後的圖像，因原圖片的噪點較多

laplacian_b = cv2.Laplacian(img_float_smooth, cv2.CV_64F, ksize=KSIZE) #透過Laplacian對模糊後的圖像作處理

sharpened_c = img_float - laplacian_b #銳化:原始圖像減掉Laplacian輸出
sharpened_c_uint8 = np.clip(sharpened_c, 0, 255).astype(np.uint8)

sobelx = cv2.Sobel(img_float_smooth, cv2.CV_64F, 1, 0, ksize=KSIZE) #儲存水平方向的亮度變化
sobely = cv2.Sobel(img_float_smooth, cv2.CV_64F, 0, 1, ksize=KSIZE) #儲存垂直方向的亮度變化
sobel_magnitude_d = np.sqrt(sobelx**2 + sobely**2)

def normalize_laplacian_for_display(diff_image):
    #歸ㄧ化，整體落在1-255
    min_val = diff_image.min()
    max_val = diff_image.max()
    if max_val == min_val: return np.full(diff_image.shape, 128, dtype=np.uint8)
    
    normalized = cv2.normalize(diff_image, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)

laplacian_b_display = normalize_laplacian_for_display(laplacian_b) #經過Laplacian可能會有負的，所以不能用clip

sobel_abs = cv2.convertScaleAbs(sobel_magnitude_d, alpha=SOBEL_STRENGTH) #對圖像取絕對值後增加整體亮度
sobel_magnitude_d_display = sobel_abs.astype(np.uint8)

plt.figure(figsize=(10, 10))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(laplacian_b_display, cmap='gray')
plt.title(f"Laplacian of Original Image")
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(sharpened_c_uint8, cmap='gray')
plt.title("Sharpened Image")
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(sobel_magnitude_d_display, cmap='gray')
plt.title(f"Sobel Gradient Magnitude")
plt.axis('off')

plt.tight_layout()
plt.show()