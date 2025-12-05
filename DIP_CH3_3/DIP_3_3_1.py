import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv2

img = cv2.imread("checkerboard1024-shaded.tif", cv2.IMREAD_GRAYSCALE)

img_float = img.astype(np.float32)

filter_size = 257
filter_sigma = 157

shaded_pattern = cv2.GaussianBlur(
    img_float,
    ksize=(filter_size, filter_size),
    sigmaX=filter_sigma
)
plt.imshow(shaded_pattern, cmap='grey')
plt.show()


corrected_img = img_float / (shaded_pattern + 1e-5) * 255
corrected_img = np.clip(corrected_img, 0, 255).astype(np.uint8)
plt.imshow(corrected_img, cmap='gray')
plt.show()