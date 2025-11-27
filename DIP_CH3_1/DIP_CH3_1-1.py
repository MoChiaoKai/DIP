import cv2 
import numpy as np 
import matplotlib.pyplot as plt 
img = cv2.imread('aerial_view.tif',cv2.IMREAD_GRAYSCALE) #將讀取的影像轉為灰階(去除色彩)
cv2.imwrite('origin.jpg',img) #將img處存成新的可寫入的檔案
img2 = img.flatten() #將多微陣列攤平成一維陣列
plt.hist(img2,256,[0,256],density=True) #density=True是把它normalize
plt.title('origin_hist')
plt.savefig('origin_hist.png')
plt.show()