import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv2

img = cv2.imread("checkerboard1024-shaded.tif")
img_copy = np.copy(img)

def gaussian_filter(img, size = 3, sigma = 1.0):
    img = np.asarray(np.uint8(img))
    if len(img.shape) == 3:
        H, W, C = img.shape
    else:
        img = np.expand_dims(img, axis=-1)
        H, W, C = img.shape

    pad = size
    out = np.zeros((H + pad*2, W + pad*2, C), dtype = float)
    out[pad: pad + H, pad: pad + W] = img.copy().astype(float)

    K = np.zeros((size, size), dtype=float)

    for x in range(-pad, -pad + size):
        for y in range(-pad, -pad + size):
            K[y + pad, x + pad] = np.exp(-(x**2 + y**2)/(2 * (sigma**2)))

    K /= (2*np.pi * sigma *sigma)
    K/= K.sum()
    tmp = out.copy()

    for y in range(H):
        for x in range(W):
            for c in range(C):
                out[pad + y, pad + x, c] = np.sum(K * tmp[y: y + size, x: x + size, c])

    out = np.clip(out, 0, 255)
    out = out[pad: pad + H, pad: pad + W].astype(np.uint8)

    return out     
    
shaded = gaussian_filter(img_copy, size = 100, sigma = 15)
shaded_float = shaded.astype(float)
mean_shade = np.mean(shaded_float)
result = img_copy - shaded_float + mean_shade + 30.0
result = np.clip(result, 0, 255).astype(np.uint8)

plt.imshow(result)
plt.show()