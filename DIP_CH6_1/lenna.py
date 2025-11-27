import numpy as np
from PIL import Image
from scipy.ndimage import convolve
import os

def process_lena():
    image_path = 'lenna-RGB.tif'
    prefix = 'Lena'

    if not os.path.exists(image_path):
        print(f"找不到檔案: {image_path}")
        return

    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img).astype(np.float64)

    R = img_np[:,:,0]
    G = img_np[:,:,1]
    B = img_np[:,:,2]

    Kx = np.array([[-1, 0, 1], 
                   [-2, 0, 2], 
                   [-1, 0, 1]], dtype=np.float64)
    Ky = np.array([[-1, -2, -1], 
                   [ 0,  0,  0], 
                   [ 1,  2,  1]], dtype=np.float64)

    Rx, Ry = convolve(R, Kx), convolve(R, Ky)
    Gx, Gy = convolve(G, Kx), convolve(G, Ky)
    Bx, By = convolve(B, Kx), convolve(B, Ky)

    Mag_R = np.sqrt(Rx**2 + Ry**2)
    Mag_G = np.sqrt(Gx**2 + Gy**2)
    Mag_B = np.sqrt(Bx**2 + By**2)

    gxx = Rx**2 + Gx**2 + Bx**2
    gyy = Ry**2 + Gy**2 + By**2
    gxy = Rx*Ry + Gx*Gy + Bx*By
    
    theta_part = np.sqrt((gxx - gyy)**2 + 4 * gxy**2)
    lambda1 = 0.5 * (gxx + gyy + theta_part)
    Mag_Vector = np.sqrt(lambda1)

    Mag_Sum = Mag_R + Mag_G + Mag_B


    Mag_Color = np.dstack((Mag_R, Mag_G, Mag_B))


    def save_image(data, filename, is_color=False):
        # 正規化至 0-255
        mn = data.min()
        mx = data.max()
        if mx - mn == 0:
            norm = np.zeros_like(data, dtype=np.uint8)
        else:
            norm = ((data - mn) / (mx - mn) * 255.0).astype(np.uint8)
        Image.fromarray(norm).save(filename)
        print(f"已儲存: {filename}")

    save_image(Mag_R, f"{prefix}_Sobel_R.png")
    save_image(Mag_G, f"{prefix}_Sobel_G.png")
    save_image(Mag_B, f"{prefix}_Sobel_B.png")

    save_image(Mag_Vector, f"{prefix}_Vector_Gradient.png")
    
    save_image(Mag_Sum, f"{prefix}_Gradient_Sum.png")
    
    save_image(Mag_Color, f"{prefix}_Gradient_Color.png", is_color=True)

if __name__ == "__main__":
    process_lena()