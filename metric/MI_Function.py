import numpy as np
import cv2


# ================= PREPROCESS (QUAN TRỌNG NHẤT) =================
def preprocess(img):
    """
    Đưa ảnh về đúng format như MATLAB:
    - Round thay vì truncate
    - Clamp về [0,255]
    - uint8
    """
    img = np.round(img)
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


# ================= ENTROPY =================
def entropy_fusion(img, gray_level=256):

    img = preprocess(img)

    # MATLAB: +1 để index từ 1 → 256
    img = img.astype(np.int32) + 1

    counter = np.zeros(gray_level + 1, dtype=np.float64)

    for val in img.flatten():
        counter[val] += 1

    total = np.sum(counter)

    p = counter / total

    index = counter != 0

    entropy = -np.sum(p[index] * np.log2(p[index]))

    return entropy


# ================= JOINT ENTROPY =================
def Hab(img1, img2, gray_level=256):

    img1 = preprocess(img1)
    img2 = preprocess(img2)

    img1 = img1.astype(np.int32) + 1
    img2 = img2.astype(np.int32) + 1

    counter = np.zeros((gray_level + 1, gray_level + 1), dtype=np.float64)

    for a, b in zip(img1.flatten(), img2.flatten()):
        counter[a, b] += 1

    total = np.sum(counter)

    p = counter / total

    index = counter != 0

    Hab = -np.sum(p[index] * np.log2(p[index]))

    return Hab


# ================= MUTUAL INFORMATION =================
def MI_Fusion(A, B, F, gray_level=256):

    # Entropy
    HA = entropy_fusion(A, gray_level)
    HB = entropy_fusion(B, gray_level)
    HF = entropy_fusion(F, gray_level)

    # Joint entropy
    HFA = Hab(F, A, gray_level)
    HFB = Hab(F, B, gray_level)

    # MI
    MIFA = HA + HF - HFA
    MIFB = HB + HF - HFB

    MI = MIFA + MIFB

    return MI


# ================= TEST =================
if __name__ == "__main__":

    import cv2
    import os

    folder_img1 = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//MRI//'
    folder_img2 = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//Medical_Dataset//MyDatasets//PET-MRI//test//Y//'
    folder_imgf = 'C://Users//ADMIN//OneDrive - Hanoi University of Science and Technology//Desktop//Medical Image Fusion//Master_Proposal//All_methods_fusion//SwinFusion//MRI_Y//'

    mi_values = []

    # Duyet qua tat ca cac anh trong folder (tìm ảnh trùng tên giữa 3 folder)
    for filename in os.listdir(folder_img1):
        if filename.endswith('.png'):
            img1_path = os.path.join(folder_img1, filename)
            img2_path = os.path.join(folder_img2, filename)
            imgf_path = os.path.join(folder_imgf, filename)

            if os.path.exists(img2_path) and os.path.exists(imgf_path):
                img1 = cv2.imread(img1_path)
                img2 = cv2.imread(img2_path)
                imgf = cv2.imread(imgf_path)

                mi_value = MI_Fusion(img1, img2, imgf)
                mi_values.append(mi_value)
                # print(f'{filename}: SSIM = {mi_value:.4f}')

    if mi_values:
        average_ssim = sum(mi_values) / len(mi_values)
        print(f'Average SSIM across all images: {average_ssim:.15f}')