import matlab.engine

eng = matlab.engine.start_matlab()

eng.addpath(".//metric//metric_matlab", nargout=0)

ima = eng.imread(".//Medical_Dataset//MyDatasets//PET-MRI//test//MRI//25015.png")
imb = eng.imread(".//Medical_Dataset//MyDatasets//PET-MRI//test//Y//25015.png")
imf = eng.imread(".//All_methods_fusion//SwinFusion//MRI_Y//25015.png")

# nfmi = eng.fmi(ima, imb, imf, 'edge', 3)
# print(nfmi)

viff = eng.VIFF(ima, imb, imf)
print(viff)