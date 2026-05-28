import numpy as np
from scipy.signal import convolve2d
import cv2
import os

# ===== Gaussian kernel =====
def gaussian_kernel(size=11, sigma=1.5):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


# ===== SSIM components (MATLAB-style, VALID) =====
def ssim_components(img1, img2, window, K=(0.01, 0.03), L=255):

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    K1, K2 = K
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    mu1 = convolve2d(img1, window, mode='valid')
    mu2 = convolve2d(img2, window, mode='valid')

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = convolve2d(img1 * img1, window, mode='valid') - mu1_sq
    sigma2_sq = convolve2d(img2 * img2, window, mode='valid') - mu2_sq
    sigma12   = convolve2d(img1 * img2, window, mode='valid') - mu1_mu2

    # Luminance
    l = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)

    # Contrast-Structure (cs)
    cs = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)

    return l, cs


# ===== Downsample giống paper =====
def downsample(img):
    """
    Downsample theo chuẩn MS-SSIM:
    - Blur nhẹ
    - Lấy mẫu cách 2
    """
    kernel = np.ones((2, 2)) / 4.0
    img = convolve2d(img, kernel, mode='valid')
    return img[::2, ::2]


# ===== MS-SSIM =====
def ms_ssim(img1, img2, levels=5, weights=None, window_size=11, sigma=1.5, L=255):

    if img1.shape != img2.shape:
        raise ValueError("Input images must have same size")

    if weights is None:
        # weights chuẩn từ paper
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]

    window = gaussian_kernel(window_size, sigma)

    mssim = []
    mcs = []

    for i in range(levels):

        l, cs = ssim_components(img1, img2, window, L=L)

        mssim.append(np.mean(l))
        mcs.append(np.mean(cs))

        # Downsample cho level tiếp theo
        img1 = downsample(img1)
        img2 = downsample(img2)

    mssim = np.array(mssim)
    mcs = np.array(mcs)

    # ===== Combine =====
    # MS-SSIM = product(cs^(weight)) * l_last^(weight_last)
    result = np.prod(mcs[:-1] ** weights[:-1]) * (mssim[-1] ** weights[-1])

    return result

def MSSSIM_fusion(img1, img2, imgf, levels=5, weights=None, window_size=11, sigma=1.5, L=255):
    ssim1f = ms_ssim(img1, imgf, levels, weights, window_size, sigma, L)
    ssim2f = ms_ssim(img2, imgf, levels, weights, window_size, sigma, L)
    return (ssim1f + ssim2f) / 2

# ================= TEST =================
if __name__ == "__main__":

    folder_img1 = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//MRI//'
    folder_img2 = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//Y//'
    folder_imgf = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//All_methods_fusion//SwinFusion//MRI_Y//'

    ms_ssim_values = []

    # Duyet qua tat ca cac anh trong folder (tìm ảnh trùng tên giữa 3 folder)
    for filename in os.listdir(folder_img1):
        if filename.endswith('.png'):
            img1_path = os.path.join(folder_img1, filename)
            img2_path = os.path.join(folder_img2, filename)
            imgf_path = os.path.join(folder_imgf, filename)

            if os.path.exists(img2_path) and os.path.exists(imgf_path):
                img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
                img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
                imgf = cv2.imread(imgf_path, cv2.IMREAD_GRAYSCALE)

                ms_ssim_value = MSSSIM_fusion(img1, img2, imgf)
                ms_ssim_values.append(ms_ssim_value)
                # print(f'{filename}: SSIM = {ms_ssim_value:.4f}')

    if ms_ssim_values:
        average_ssim = sum(ms_ssim_values) / len(ms_ssim_values)
        print(f'Average SSIM across all images: {average_ssim:.15f}')