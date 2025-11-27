import cv2
import numpy as np

img_path = 'hiddenobject.jpg'
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

def clahe_enhancement_optimized(image):
    clip_limit = 20.0    
    tile_grid_size = (5, 5) 

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    clahe_result = clahe.apply(image)
    
    return clahe_result

clahe_result = clahe_enhancement_optimized(img)

cv2.imshow('2.result', clahe_result)
cv2.waitKey(0)
cv2.destroyAllWindows()