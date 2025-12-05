import numpy as np
import matplotlib.pyplot as plt
import cv2

img = cv2.imread("N1.bmp", cv2.IMREAD_GRAYSCALE)

img_float = img.astype(np.float32)

filter_size = 211
filter_sigma = 79

shaded_pattern = cv2.GaussianBlur(
    img_float,
    ksize=(filter_size, filter_size),
    sigmaX=filter_sigma
)
plt.imshow(shaded_pattern, cmap='grey')
plt.show()

epsilon = 1e-5 
corrected_img = (img_float / (shaded_pattern + epsilon)) * 10
corrected_img = np.clip(corrected_img, 0, 255).astype(np.uint8)
plt.imshow(corrected_img, cmap='gray')
plt.show()