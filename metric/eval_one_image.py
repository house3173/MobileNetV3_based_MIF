from PIL import Image
from metric.Metric import *
from time import time
import warnings
warnings.filterwarnings("ignore")

# import matlab.engine
# eng = matlab.engine.start_matlab()
# eng.addpath("metric\metric_matlab", nargout=0)

def safe_compute(func, *args, default=0, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as e:
        print(f"Error in {func.__name__}: {e}")
        return default
    
def evaluation_one(ir_name, vi_name, f_name):
    f_img = Image.open(f_name).convert('L')
    ir_img = Image.open(ir_name).convert('L')
    vi_img = Image.open(vi_name).convert('L')
    f_img_int = np.array(f_img).astype(np.int32)

    f_img_double = np.array(f_img).astype(np.float32)
    ir_img_int = np.array(ir_img).astype(np.int32)
    ir_img_double = np.array(ir_img).astype(np.float32)

    vi_img_int = np.array(vi_img).astype(np.int32)
    vi_img_double = np.array(vi_img).astype(np.float32)

    # ir_img_eng = eng.imread(ir_name)
    # vi_img_eng = eng.imread(vi_name)
    # f_img_eng = eng.imread(f_name)

    EN = safe_compute(EN_function, f_img_int)
    MI = safe_compute(MI_function, ir_img_int, vi_img_int, f_img_int, gray_level=256)
    SF = safe_compute(SF_function, f_img_double)
    SD = safe_compute(SD_function, f_img_double)
    MLI = safe_compute(MLI_function, f_img_double)
    AG = safe_compute(AG_function, f_img_double)
    PSNR = safe_compute(PSNR_function, ir_img_double, vi_img_double, f_img_double)
    MSE = safe_compute(MSE_function, ir_img_double, vi_img_double, f_img_double)
    VIF = safe_compute(VIF_function, ir_img_double, vi_img_double, f_img_double)
    VIFF = safe_compute(VIFF_function, ir_img_double, vi_img_double, f_img_double)

    # Chen = safe_compute(eng.Chen, ir_img_eng, vi_img_eng, f_img_eng)
    Chen = 0
    # ChenBlum = safe_compute(eng.ChenBlum, ir_img_eng, vi_img_eng, f_img_eng)
    ChenBlum = 0

    CC = safe_compute(CC_function, ir_img_double, vi_img_double, f_img_double)
    SCD = safe_compute(SCD_function, ir_img_double, vi_img_double, f_img_double)
    # NCIE = safe_compute(eng.NCIE, ir_img_eng, vi_img_eng, f_img_eng)
    NCIE = 0

    Qabf = safe_compute(Qabf_function, ir_img_double, vi_img_double, f_img_double)
    Nabf = safe_compute(Nabf_function, ir_img_double, vi_img_double, f_img_double)

    SSIM = safe_compute(SSIM_function, ir_img_double, vi_img_double, f_img_double)
    MS_SSIM = safe_compute(MS_SSIM_function, ir_img_double, vi_img_double, f_img_double)
    # return EN, MI, SF, AG, SD, MLI, CC, SCD, NCIE, VIF, VIFF, Chen, ChenBlum, MSE, PSNR, Qabf, Nabf, SSIM, MS_SSIM
    return EN, MI, NCIE, SF, AG, SD, MLI, Qabf, Nabf, SSIM, MS_SSIM, CC, SCD, VIF, VIFF, Chen, ChenBlum, MSE, PSNR


if __name__ == '__main__':
    f_name = ".//All_methods_fusion//SwinFusion//MRI_Y//25015.png"
    ir_name = ".//Medical_Dataset//MyDatasets//PET-MRI//test//MRI//25015.png"
    vi_name = ".//Medical_Dataset//MyDatasets//PET-MRI//test//Y//25015.png"
    EN, MI, NCIE, SF, AG, SD, MLI, Qabf, Nabf, SSIM, MS_SSIM, CC, SCD, VIF, VIFF, Chen, ChenBlum, MSE, PSNR = evaluation_one(ir_name, vi_name, f_name)
    print('EN:', round(EN, 8))
    print('MI:', round(MI, 8))
    print('NCIE:', round(NCIE, 8))
    print('SF:', round(SF, 8))
    print('AG:', round(AG, 8))
    print('SD:', round(SD, 8))
    print('MLI:', round(MLI, 8))
    print('Qabf:', round(Qabf, 8))
    print('Nabf:', round(Nabf, 8))
    print('SSIM:', round(SSIM, 8))
    print('MS_SSIM:', round(MS_SSIM, 8))
    print('CC:', round(CC, 8))
    print('SCD:', round(SCD, 8))
    print('VIF:', round(VIF, 8))
    print('VIFF:', round(VIFF, 8))
    print('Chen:', round(Chen, 8))
    print('ChenBlum:', round(ChenBlum, 8))
    print('MSE:', round(MSE, 8))
    print('PSNR:', round(PSNR, 8))
