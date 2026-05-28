function res = ChenBlum(im1, im2, fim)

% =========================
% PRE-PROCESSING
% =========================
im1 = im2double(im1);
im2 = im2double(im2);
fim = im2double(fim);

im1 = normalize_inline(im1);
im2 = normalize_inline(im2);
fim = normalize_inline(fim);

% =========================
% CONSTANTS
% =========================
f0 = 15.3870;
f1 = 1.3456;
a  = 0.7622;

k = 1;
h = 1;
p = 3;
q = 2;
Z = 0.0001;
sigma = 2;

[hang, lie] = size(im1);

% =========================
% DoG FILTER (frequency domain)
% =========================
HH = hang / 30;
LL = lie  / 30;

[u, v] = freqspace([hang, lie], 'meshgrid');
u = LL * u; 
v = HH * v;

r = sqrt(u.^2 + v.^2);

Sd = exp(-(r/f0).^2) - a * exp(-(r/f1).^2);

% =========================
% CSF filtering
% =========================
fim1 = ifft2(ifftshift(fftshift(fft2(im1)) .* Sd));
fim2 = ifft2(ifftshift(fftshift(fft2(im2)) .* Sd));
ffim = ifft2(ifftshift(fftshift(fft2(fim)) .* Sd));

% =========================
% LOCAL CONTRAST
% =========================
G1 = gaussian2d(hang, lie, 2);
G2 = gaussian2d(hang, lie, 4);

C1 = contrast(G1, G2, fim1);
C1 = abs(C1);
C1P = (k * (C1.^p)) ./ (h * (C1.^q) + Z);

C2 = contrast(G1, G2, fim2);
C2 = abs(C2);
C2P = (k * (C2.^p)) ./ (h * (C2.^q) + Z);

Cf = contrast(G1, G2, ffim);
Cf = abs(Cf);
CfP = (k * (Cf.^p)) ./ (h * (Cf.^q) + Z);

% =========================
% CONTRAST PRESERVATION
% =========================
mask = double(C1P < CfP);
Q1F = (C1P ./ CfP) .* mask + (CfP ./ C1P) .* (1 - mask);

mask = double(C2P < CfP);
Q2F = (C2P ./ CfP) .* mask + (CfP ./ C2P) .* (1 - mask);

% =========================
% SALIENCY MAP
% =========================
ramda1 = (C1P.^2) ./ (C1P.^2 + C2P.^2);
ramda2 = (C2P.^2) ./ (C1P.^2 + C2P.^2);

% =========================
% GLOBAL QUALITY
% =========================
Q = ramda1 .* Q1F + ramda2 .* Q2F;

res = mean2(Q);

end

% ============================================================
% INLINE NORMALIZE (from normalize1.m)
% ============================================================
function RES = normalize_inline(data)

data = double(data);

da   = max(data(:));
xiao = min(data(:));

if (da == 0 && xiao == 0)
    RES = data;
else
    newdata = (data - xiao) / (da - xiao);
    RES = round(newdata * 255);
end

end

% ============================================================
% GAUSSIAN FILTER
% ============================================================
function res = gaussian2d(n1, n2, sigma)

[x, y] = meshgrid(-15:15, -15:15);
G = exp(-(x.^2 + y.^2) / (2 * sigma^2)) / (2 * pi * sigma^2);

res = G;

end

% ============================================================
% CONTRAST FUNCTION
% ============================================================
function res = contrast(G1, G2, im)

buff  = filter2(G1, im, 'same');
buff1 = filter2(G2, im, 'same');

res = buff ./ buff1 - 1;

end