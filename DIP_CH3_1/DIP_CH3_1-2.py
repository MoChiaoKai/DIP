import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('aerial_view.tif',cv2.IMREAD_GRAYSCALE)
img_flat = img.flatten()
img_eq = np.zeros([480,480]) #生成一個480*480的空白影像 假裝跟原圖一樣
hist_eqa = np.zeros([256]) #生成一個空白256一維陣列
mn = len(img_flat) #向素個數
for i in img_flat:
    hist_eqa[i] += 1.0/mn #計算每個值出現的機率
for i in range(1,len(hist_eqa)):
    hist_eqa[i] = hist_eqa[i-1] + hist_eqa[i] #利用CDF讓值變均勻
hist_eqa = np.around(255*hist_eqa)

for i in range(img.shape[0]):
    for j in range(img.shape[1]):
        img_eq[i,j] = hist_eqa[img[i,j]] #做數值轉換

cv2.imwrite('eqa.jpg',img_eq)
plt.hist(img_eq.flatten(),256,[0,256],density=True)
plt.title('eqa_hist')
plt.savefig('eqa_hist.png')
plt.show()