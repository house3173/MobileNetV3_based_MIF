import numpy as np
import cv2
import os
from scipy.signal import convolve2d


def gaussian_kernel(size=11, sigma=1.5):
    """Gaussian kernel giống MATLAB fspecial('gaussian')"""
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel)
    return kernel


def ssim_index(img1, img2, K=(0.01, 0.03), window=None, L=255):
    """
    SSIM giống MATLAB (Zhou Wang original implementation)

    img1, img2: grayscale images (numpy array)
    """

    # ===== Check input =====
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions")

    M, N = img1.shape

    if window is None:
        if M < 11 or N < 11:
            raise ValueError("Image too small for default window size")
        window = gaussian_kernel(11, 1.5)

    # Normalize window
    window = window / np.sum(window)

    # Convert to double
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    # Constants
    K1, K2 = K
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    # ===== VALID convolution (quan trọng) =====
    mu1 = convolve2d(img1, window, mode='valid')
    mu2 = convolve2d(img2, window, mode='valid')

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = convolve2d(img1 * img1, window, mode='valid') - mu1_sq
    sigma2_sq = convolve2d(img2 * img2, window, mode='valid') - mu2_sq
    sigma12   = convolve2d(img1 * img2, window, mode='valid') - mu1_mu2

    # ===== SSIM map =====
    if C1 > 0 and C2 > 0:
        numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        ssim_map = numerator / denominator
    else:
        numerator1 = 2 * mu1_mu2 + C1
        numerator2 = 2 * sigma12 + C2
        denominator1 = mu1_sq + mu2_sq + C1
        denominator2 = sigma1_sq + sigma2_sq + C2

        ssim_map = np.ones(mu1.shape)

        index = (denominator1 * denominator2) > 0
        ssim_map[index] = (numerator1[index] * numerator2[index]) / \
                          (denominator1[index] * denominator2[index])

        index = (denominator1 != 0) & (denominator2 == 0)
        ssim_map[index] = numerator1[index] / denominator1[index]

    # ===== Mean SSIM =====
    mssim = np.mean(ssim_map)

    return mssim, ssim_map, sigma1_sq, sigma2_sq

def SSIM_fusion(img1, img2, imgf, window_size=11, sigma=1.5, data_range=255):
    # ssim1f = compute_ssim(img1, imgf, window_size, sigma, data_range)[0]
    # ssim2f = compute_ssim(img2, imgf, window_size, sigma, data_range)[0]
    ssim1f = ssim_index(img1, imgf, window=gaussian_kernel(window_size, sigma), L=data_range)[0]
    ssim2f = ssim_index(img2, imgf, window=gaussian_kernel(window_size, sigma), L=data_range)[0]
    return (ssim1f + ssim2f) / 2

if __name__ == '__main__':
    # img1 = cv2.imread('C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//MRI//25015.png', cv2.IMREAD_GRAYSCALE)
    # img2 = cv2.imread('C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//Y//25015.png', cv2.IMREAD_GRAYSCALE)
    # imgf = cv2.imread('C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//All_methods_fusion//SwinFusion//MRI_Y//25015.png', cv2.IMREAD_GRAYSCALE)

    folder_img1 = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//MRI//'
    folder_img2 = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//Y//'
    folder_imgf = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//All_methods_fusion//SwinFusion//MRI_Y//'

    ssim_values = []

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

                ssim_value = SSIM_fusion(img1, img2, imgf)
                ssim_values.append(ssim_value)
                # print(f'{filename}: SSIM = {ssim_value:.4f}')

    if ssim_values:
        average_ssim = sum(ssim_values) / len(ssim_values)
        print(f'Average SSIM across all images: {average_ssim:.15f}')