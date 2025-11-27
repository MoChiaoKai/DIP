import cv2
import numpy as np
import matplotlib.pyplot as plt 
img_path = 'hiddenobject.jpg'
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

cv2.imwrite('origin.jpg',img)
img2 = img.flatten() 
plt.hist(img2,256,[0,256],density=True) 
plt.title('origin_hist')
plt.savefig('origin_hist.png')
#plt.show()

def global_contrast_stretching(image):
    r_min = 0  
    r_max = 15
    stretched_img = np.zeros_like(image, dtype=np.uint8)
    mask = (image >= r_min) & (image <= r_max)
    stretched_pixels = (image[mask].astype(np.float32) - r_min) * (255.0 / (r_max - r_min))
    stretched_img[mask] = np.clip(stretched_pixels, 0, 255).astype(np.uint8)
    stretched_img[image > r_max] = 255
    return stretched_img

stretched_result = global_contrast_stretching(img)

cv2.imshow('1.result', stretched_result)
cv2.waitKey(0)
cv2.destroyAllWindows()