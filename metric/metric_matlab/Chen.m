function res = Chen(im1, im2, fim)

% =========================
% CONSTANTS
% =========================
alpha_c = 1;
alpha_s = 0.685;
f_c = 97.3227;
f_s = 12.1653;

windowSize = 16;
alpha = 5;

% =========================
% PRE-PROCESSING
% =========================
im1 = normalize_inline(im1);
im2 = normalize_inline(im2);
fim = normalize_inline(fim);

im1 = double(im1);
im2 = double(im2);
fim = double(fim);

% =========================
% STEP 1: EDGE EXTRACTION
% =========================
flt1 = [-1 0 1; -2 0 2; -1 0 1];
flt2 = [-1 -2 -1; 0 0 0; 1 2 1];

% Fused image
fuseX = filter2(flt1, fim, 'same');
fuseY = filter2(flt2, fim, 'same');
fuseG = sqrt(fuseX.^2 + fuseY.^2);

buffer = (fuseX == 0) * 1e-5;
fuseX = fuseX + buffer;
fuseA = atan(fuseY ./ fuseX);

% Image 1
img1X = filter2(flt1, im1, 'same');
img1Y = filter2(flt2, im1, 'same');
im1G = sqrt(img1X.^2 + img1Y.^2);

buffer = (img1X == 0) * 1e-5;
img1X = img1X + buffer;
im1A = atan(img1Y ./ img1X);

% Image 2
img2X = filter2(flt1, im2, 'same');
img2Y = filter2(flt2, im2, 'same');
im2G = sqrt(img2X.^2 + img2Y.^2);

buffer = (img2X == 0) * 1e-5;
img2X = img2X + buffer;
im2A = atan(img2Y ./ img2X);

% =========================
% LOCAL REGION SALIENCY
% =========================
[hang, lie] = size(im1);

fun = @(x) sum(sum(x.^alpha));

ramda1 = blkproc(im1G, [windowSize windowSize], [0 0], fun);
ramda2 = blkproc(im2G, [windowSize windowSize], [0 0], fun);

% =========================
% SIMILARITY MEASUREMENT
% =========================
f1 = im1 - fim;
f2 = im2 - fim;

[u, v] = freqspace([hang, lie], 'meshgrid');

u = lie/8 * u;
v = hang/8 * v;

r = sqrt(u.^2 + v.^2);

% Mannos-Skarison filter
theta_m = 2.6 * (0.0192 + 0.144*r) .* exp(-(0.144*r).^1.1);

% Avoid division by zero
index = (r == 0);
r(index) = 1;

buff = 0.008 ./ (r.^3) + 1;
buff = buff.^(-0.2);
buff1 = -0.3*r .* sqrt(1 + 0.06*exp(0.3*r));

theta_d = (buff.^(-0.2)) .* (1.42*r .* exp(buff1));
theta_d(index) = 0;

% Ahumada filter
theta_a = alpha_c * exp(-(r/f_c).^2) - alpha_s * exp(-(r/f_s).^2);

% FFT filtering
ff1 = fft2(f1);
ff2 = fft2(f2);

Df1 = ifft2(ifftshift(fftshift(ff1) .* theta_m));
Df2 = ifft2(ifftshift(fftshift(ff2) .* theta_m));

fun2 = @(x) mean2(x.^2);

D1 = blkproc(Df1, [windowSize windowSize], [0 0], fun2);
D2 = blkproc(Df2, [windowSize windowSize], [0 0], fun2);

% =========================
% GLOBAL QUALITY
% =========================
Q = sum(sum(ramda1 .* D1 + ramda2 .* D2)) / sum(sum(ramda1 + ramda2));

res = Q;

end

% ============================================================
% INLINE NORMALIZE (merged from normalize1.m)
% ============================================================
function RES = normalize_inline(data)

data = double(data);

da = max(data(:));
xiao = min(data(:));

if (da == 0 && xiao == 0)
    RES = data;
else
    newdata = (data - xiao) / (da - xiao);
    RES = round(newdata * 255);
end

end