# Medical Image Fusion Pipeline Pseudocode

This file describes one complete pseudocode pipeline for MRI-PET medical
image fusion using three modules:

1. Encoder: MobileNetV3-Small with shared weights
2. Fusion: multi-stage hierarchical cross-attention fusion
3. Decoder: multi-scale decoder with window cross-attention, adaptive gate,
   CARAFE upsampling, residual refinement, and output head

Input:

```text
Xa in R^(H x W x 1)    # MRI image, aligned
Xb in R^(H x W x 1)    # PET image, aligned
```

Output:

```text
Y in R^(H x W x 1)     # fused medical image
```

Notation:

```text
Concat_c(A, B)         # concatenate along channel dimension
*                      # matrix multiplication
T                      # transpose
odot                  # element-wise product
+                      # element-wise addition
sigma(x)              # sigmoid(x)
delta(x)              # ReLU(x)
SiLU(x)               # x * sigmoid(x)
GAP(X)                # global average pooling
BN(X)                 # batch normalization
Conv_kxk(X)           # k x k convolution
WindowPartition(X, M) # split feature map into M x M windows
MergeWindows(Xw)      # merge window tokens back to feature map
```

Basic operators:

```text
function BN(X):
    for each channel c:
        BN(X_c) = gamma_c * (X_c - mean_c) / sqrt(var_c + epsilon) + beta_c
    return BN(X)

function Conv_kxk(X, W, b, padding):
    for each output position (i, j) and output channel o:
        Y[i, j, o] = b[o]
        for u = -floor(k/2) to floor(k/2):
            for v = -floor(k/2) to floor(k/2):
                for input channel c:
                    Y[i, j, o] += W[u, v, c, o] * X[i+u, j+v, c]
    return Y

function Phi_1x1(X):
    Z = Conv_1x1(X)
    Z = BN(Z)
    Z = SiLU(Z)
    return Z

function Softmax_rows(A):
    for each row i:
        S[i, j] = exp(A[i, j]) / sum_t exp(A[i, t])
    return S
```

---

## 1. Encoder Module

The encoder is MobileNetV3-Small. MRI and PET pass through two streams that
share the same weights.

Scale outputs:

```text
F0: H/2  x W/2  x 16
F1: H/4  x W/4  x 16
F2: H/8  x W/8  x 24
F3: H/16 x W/16 x 40
```

Pseudocode:

```text
function ENCODER(X):
    # Stage 0: features.0   # features thu được tại layer tên features.0 
    E0 = MobileNetV3Small.features.0(X)
    # E0 in R^(H/2 x W/2 x 16)

    # Stage 1: features.1   # features thu được tại layer tên features.1
    E1 = MobileNetV3Small.features.1(X)
    # E1 in R^(H/4 x W/4 x 16)

    # Stage 2: features.3   # features thu được tại layer tên features.3 
    E2 = MobileNetV3Small.features.3(X)
    # E2 in R^(H/8 x W/8 x 24)

    # Stage 3: features.6   # features thu được tại layer tên features.6
    E3 = MobileNetV3Small.features.6(X)
    # E3 in R^(H/16 x W/16 x 40)

    return E0, E1, E2, E3
```

Apply shared encoder:

```text
A0, A1, A2, A3 = ENCODER(Xa)    # MRI feature pyramid
B0, B1, B2, B3 = ENCODER(Xb)    # PET feature pyramid
```

---

## 2. Fusion Module

The fusion module fuses corresponding MRI and PET features at each scale.

```text
F0 = SimpleFusion(A0, B0)
F1 = SEFusion(A1, B1)
F2 = WindowCrossAttentionFusion(A2, B2)
F3 = FullCrossAttentionFusion(A3, B3)
```

### 2.1 Stage 0: Simple Fusion

Input:

```text
A0 in R^(H/2 x W/2 x Ca)
B0 in R^(H/2 x W/2 x Cb)
```

Operations:

```text
function SIMPLE_FUSION(A0, B0):
    Xc = Concat_c(A0, B0)
    # Xc in R^(H/2 x W/2 x (Ca + Cb))

    Z = Conv_1x1(Xc)
    Z = BN(Z)
    F0 = SiLU(Z)
    # F0 in R^(H/2 x W/2 x Cf)

    return F0
```

### 2.2 Stage 1: SE Fusion With Channel Attention

Input:

```text
A1 in R^(H/4 x W/4 x Ca)
B1 in R^(H/4 x W/4 x Cb)
```

Operations:

```text
function SE_FUSION(A1, B1, reduction_ratio r):
    Xc = Concat_c(A1, B1)
    # Xc in R^(H/4 x W/4 x (Ca + Cb))

    U = Phi_1x1(Xc)
    # U in R^(H/4 x W/4 x C)

    # Squeeze: global average pooling
    for c = 1 to C:
        s[c] = 0
        for i = 1 to H/4:
            for j = 1 to W/4:
                s[c] += U[i, j, c]
        s[c] = s[c] / ((H/4) * (W/4))
    # s in R^C

    # Excitation MLP
    z = W1 * s + b1
    z = ReLU(z)
    # z in R^(C/r)

    e = W2 * z + b2
    e = sigmoid(e)
    # e in R^C

    # Channel reweighting
    for each spatial position (i, j):
        for c = 1 to C:
            U_hat[i, j, c] = e[c] * U[i, j, c]

    # Residual add
    F1 = U + U_hat

    return F1
```

### 2.3 Stage 2: Lightweight Window Cross-Attention Fusion

This stage performs bidirectional cross-attention inside local windows.

Input:

```text
A2 in R^(H/8 x W/8 x Ca)
B2 in R^(H/8 x W/8 x Cb)
M  = window size
d  = attention dimension per head
```

Operations:

```text
function WINDOW_CROSS_ATTENTION_FUSION(A2, B2, window_size M):
    # Linear projections for MRI
    Qa = Conv_1x1(A2)
    Ka = Conv_1x1(A2)
    Va = Conv_1x1(A2)

    # Linear projections for PET
    Qb = Conv_1x1(B2)
    Kb = Conv_1x1(B2)
    Vb = Conv_1x1(B2)

    # Partition each feature into local windows
    Qa_w = WindowPartition(Qa, M)
    Ka_w = WindowPartition(Ka, M)
    Va_w = WindowPartition(Va, M)

    Qb_w = WindowPartition(Qb, M)
    Kb_w = WindowPartition(Kb, M)
    Vb_w = WindowPartition(Vb, M)

    # For each window, flatten M x M spatial positions into L tokens
    # L = M * M
    for each window n:
        # MRI query attends to PET key/value
        Score_a_to_b = (Qa_w[n] * transpose(Kb_w[n])) / sqrt(d)
        Attn_a_to_b  = Softmax_rows(Score_a_to_b)
        Oa_w[n]      = Attn_a_to_b * Vb_w[n]

        # PET query attends to MRI key/value
        Score_b_to_a = (Qb_w[n] * transpose(Ka_w[n])) / sqrt(d)
        Attn_b_to_a  = Softmax_rows(Score_b_to_a)
        Ob_w[n]      = Attn_b_to_a * Va_w[n]

    Oa = MergeWindows(Oa_w)
    Ob = MergeWindows(Ob_w)

    Z = Concat_c(Oa, Ob)

    P = Conv_1x1(Z)
    P = BN(P)
    P = SiLU(P)

    # Residual branch. A 1x1 convolution aligns the channel dimension.
    Xres = Conv_1x1(Concat_c(A2, B2))

    F2 = Xres + P

    return F2
```

### 2.4 Stage 3: Full Global Cross-Attention Fusion

This stage performs bidirectional global cross-attention over all spatial
tokens.

Input:

```text
A3 in R^(H/16 x W/16 x Ca)
B3 in R^(H/16 x W/16 x Cb)
N  = (H/16) * (W/16)
d  = attention dimension per head
```

Operations:

```text
function FULL_CROSS_ATTENTION_FUSION(A3, B3):
    # Linear projections
    Qa_map = Conv_1x1(A3)
    Ka_map = Conv_1x1(A3)
    Va_map = Conv_1x1(A3)

    Qb_map = Conv_1x1(B3)
    Kb_map = Conv_1x1(B3)
    Vb_map = Conv_1x1(B3)

    # Flatten spatial dimensions into token dimension
    Qa = FlattenSpatial(Qa_map)    # N x d
    Ka = FlattenSpatial(Ka_map)    # N x d
    Va = FlattenSpatial(Va_map)    # N x d

    Qb = FlattenSpatial(Qb_map)    # N x d
    Kb = FlattenSpatial(Kb_map)    # N x d
    Vb = FlattenSpatial(Vb_map)    # N x d

    # MRI query attends to PET key/value
    Score_a_to_b = (Qa * transpose(Kb)) / sqrt(d)
    Attn_a_to_b  = Softmax_rows(Score_a_to_b)
    Oa_tokens    = Attn_a_to_b * Vb

    # PET query attends to MRI key/value
    Score_b_to_a = (Qb * transpose(Ka)) / sqrt(d)
    Attn_b_to_a  = Softmax_rows(Score_b_to_a)
    Ob_tokens    = Attn_b_to_a * Va

    Oa = ReshapeSpatial(Oa_tokens, H/16, W/16)
    Ob = ReshapeSpatial(Ob_tokens, H/16, W/16)

    Z = Concat_c(Oa, Ob)

    P = Conv_1x1(Z)
    P = BN(P)
    P = SiLU(P)

    # Residual branch. A 1x1 convolution aligns the channel dimension.
    Xres = Conv_1x1(Concat_c(A3, B3))

    F3 = Xres + P

    return F3
```

Fusion summary:

```text
F0 = SIMPLE_FUSION(A0, B0)
F1 = SE_FUSION(A1, B1, r)
F2 = WINDOW_CROSS_ATTENTION_FUSION(A2, B2, M)
F3 = FULL_CROSS_ATTENTION_FUSION(A3, B3)
```

---

## 3. Decoder Module

The decoder reconstructs the fused image from deep to shallow scale.

Main stages:

```text
Stage 2: F3 + F2 -> U2 at H/8  x W/8
Stage 1: U2 + F1 -> U1 at H/4  x W/4
Stage 0: U1 + F0 -> U0 at H/2  x W/2
Head   : U0      -> Y  at H    x W
```

### 3.1 CARAFE Upsampling

CARAFE is content-aware reassembly of features. (https://arxiv.org/abs/1905.02188)

```text
function CARAFE_UPSAMPLE(X, scale s = 2, kernel_size k):
    # X in R^(h x w x C)

    # Step 1: channel compression
    T = Conv_1x1(X)

    # Step 2: predict reassembly kernels
    K_logits = Conv_kxk(T)

    # Step 3: expand kernels to high-resolution grid
    K = PixelShuffle(K_logits, scale = s)
    # K in R^((s*h) x (s*w) x k^2)

    # Step 4: normalize each dynamic kernel
    for each output position p_out:
        K[p_out, :] = Softmax(K[p_out, :])

    # Step 5: feature reassembly
    for each output position p_out = (i_out, j_out):
        p_in = floor(p_out / s)

        for channel c = 1 to C:
            Y[p_out, c] = 0
            index = 0
            for u = -floor(k/2) to floor(k/2):
                for v = -floor(k/2) to floor(k/2):
                    q = p_in + (u, v)
                    Y[p_out, c] += K[p_out, index] * X[q, c]
                    index += 1

    return Y
```

### 3.2 Decoder Window Cross-Attention

Decoder feature is used as query. Skip feature is used as key and value.

```text
function DECODER_WINDOW_CROSS_ATTENTION(D, S, window_size M):
    # D: decoder feature after upsampling
    # S: skip feature from fused encoder pyramid

    Q = Conv_1x1(D)
    K = Conv_1x1(S)
    V = Conv_1x1(S)

    Q_w = WindowPartition(Q, M)
    K_w = WindowPartition(K, M)
    V_w = WindowPartition(V, M)

    for each window n:
        Score[n] = (Q_w[n] * transpose(K_w[n])) / sqrt(d)
        Attn[n]  = Softmax_rows(Score[n])
        R_w[n]   = Attn[n] * V_w[n]

    R = MergeWindows(R_w)

    return R
```

### 3.3 Adaptive Gate

The adaptive gate chooses how much information to use from cross-attention
response R and decoder feature D.

```text
function ADAPTIVE_GATE(D, R):
    Xg = Concat_c(D, R)

    G = Conv_3x3(Xg)
    G = BN(G)
    G = sigmoid(G)

    # G has same spatial size and compatible channel size with D and R.
    F_prime = G odot R + (1 - G) odot D

    return F_prime
```

### 3.4 Residual Refinement

```text
function RESIDUAL_REFINE(F_prime):
    T = Conv_3x3(F_prime)
    T = BN(T)
    T = SiLU(T)

    U = F_prime + T

    return U
```

### 3.5 Decode Stage 2: Deep Feature to U2

```text
function DECODE_STAGE_2(F3, F2, M):
    D3 = CARAFE_UPSAMPLE(F3, scale = 2)
    # D3 in R^(H/8 x W/8 x Cd2)

    R2 = DECODER_WINDOW_CROSS_ATTENTION(D3, F2, M)
    # Q = D3, K = F2, V = F2

    F2_prime = ADAPTIVE_GATE(D3, R2)
    # F2_prime = G2 odot R2 + (1 - G2) odot D3

    U2 = RESIDUAL_REFINE(F2_prime)
    # U2 in R^(H/8 x W/8 x Cu2)

    return U2
```

### 3.6 Decode Stage 1: U2 to U1

```text
function DECODE_STAGE_1(U2, F1, M):
    D2 = CARAFE_UPSAMPLE(U2, scale = 2)
    # D2 in R^(H/4 x W/4 x Cd1)

    R1 = DECODER_WINDOW_CROSS_ATTENTION(D2, F1, M)
    # Q = D2, K = F1, V = F1

    F1_prime = ADAPTIVE_GATE(D2, R1)
    # F1_prime = G1 odot R1 + (1 - G1) odot D2

    U1 = RESIDUAL_REFINE(F1_prime)
    # U1 in R^(H/4 x W/4 x Cu1)

    return U1
```

### 3.7 Decode Stage 0: U1 to U0

```text
function DECODE_STAGE_0(U1, F0, M):
    D1 = CARAFE_UPSAMPLE(U1, scale = 2)
    # D1 in R^(H/2 x W/2 x Cd0)

    R0 = DECODER_WINDOW_CROSS_ATTENTION(D1, F0, M)
    # Q = D1, K = F0, V = F0

    F0_prime = ADAPTIVE_GATE(D1, R0)
    # F0_prime = G0 odot R0 + (1 - G0) odot D1

    U0 = RESIDUAL_REFINE(F0_prime)
    # U0 in R^(H/2 x W/2 x Cu0)

    return U0
```

### 3.8 Output Head

```text
function OUTPUT_HEAD(U0):
    T0 = CARAFE_UPSAMPLE(U0, scale = 2)
    # T0 in R^(H x W x Cu0)

    H1 = Conv_3x3(T0)
    H1 = BN(H1)
    H1 = SiLU(H1)

    H2 = Conv_3x3(H1)
    H2 = BN(H2)

    Hres = T0 + H2

    Y = Conv_1x1(Hres)
    # Y in R^(H x W x 1)

    return Y
```

---

## 4. Complete End-to-End Pipeline

```text
function MRI_PET_FUSION_PIPELINE(Xa, Xb, window_size M, reduction_ratio r):
    # ------------------------------------------------------------
    # Step 1: Shared MobileNetV3-Small encoder
    # ------------------------------------------------------------
    A0, A1, A2, A3 = ENCODER(Xa)
    B0, B1, B2, B3 = ENCODER(Xb)

    # ------------------------------------------------------------
    # Step 2: Hierarchical fusion
    # ------------------------------------------------------------
    F0 = SIMPLE_FUSION(A0, B0)
    F1 = SE_FUSION(A1, B1, r)
    F2 = WINDOW_CROSS_ATTENTION_FUSION(A2, B2, M)
    F3 = FULL_CROSS_ATTENTION_FUSION(A3, B3)

    # ------------------------------------------------------------
    # Step 3: Multi-scale decoder
    # ------------------------------------------------------------
    U2 = DECODE_STAGE_2(F3, F2, M)
    U1 = DECODE_STAGE_1(U2, F1, M)
    U0 = DECODE_STAGE_0(U1, F0, M)

    # ------------------------------------------------------------
    # Step 4: Reconstruction head
    # ------------------------------------------------------------
    Y = OUTPUT_HEAD(U0)

    return Y
```

Data flow summary:

```text
MRI Xa --------\
               shared MobileNetV3 encoder -> A0, A1, A2, A3
PET Xb --------/

MRI Xa --------\
               shared MobileNetV3 encoder -> B0, B1, B2, B3
PET Xb --------/

A0, B0 -> Simple Fusion                    -> F0
A1, B1 -> SE Channel-Attention Fusion      -> F1
A2, B2 -> Window Cross-Attention Fusion    -> F2
A3, B3 -> Full Global Cross-Attention      -> F3

F3 --CARAFE--> D3 --WCA with F2--Gate--Refine--> U2
U2 --CARAFE--> D2 --WCA with F1--Gate--Refine--> U1
U1 --CARAFE--> D1 --WCA with F0--Gate--Refine--> U0
U0 --CARAFE--> T0 --Residual Head---------------> Y
```

---

## 5. Tensor Shape Summary

Example shape table:

```text
Input:
    Xa, Xb: H x W x 1

Encoder:
    A0, B0: H/2  x W/2  x 16
    A1, B1: H/4  x W/4  x 16
    A2, B2: H/8  x W/8  x 24
    A3, B3: H/16 x W/16 x 40

Fusion:
    F0: H/2  x W/2  x Cf0
    F1: H/4  x W/4  x Cf1
    F2: H/8  x W/8  x Cf2
    F3: H/16 x W/16 x Cf3

Decoder:
    D3: H/8 x W/8 x Cd2
    U2: H/8 x W/8 x Cu2

    D2: H/4 x W/4 x Cd1
    U1: H/4 x W/4 x Cu1

    D1: H/2 x W/2 x Cd0
    U0: H/2 x W/2 x Cu0

Head:
    T0: H x W x Cu0
    Y : H x W x 1
```

---

## 6. Main Mathematical Equations

Simple fusion:

```text
F0 = SiLU(BN(Conv_1x1(Concat_c(A0, B0))))
```

SE fusion:

```text
U  = SiLU(BN(Conv_1x1(Concat_c(A1, B1))))
s_c = (1 / (H1 * W1)) * sum_i sum_j U[i, j, c]
e = sigmoid(W2 * ReLU(W1 * s + b1) + b2)
U_hat[i, j, c] = e[c] * U[i, j, c]
F1 = U + U_hat
```

Window cross-attention fusion:

```text
Qa = A2 * Wq_a,  Ka = A2 * Wk_a,  Va = A2 * Wv_a
Qb = B2 * Wq_b,  Kb = B2 * Wk_b,  Vb = B2 * Wv_b

Oa = Softmax(Qa * Kb^T / sqrt(d)) * Vb
Ob = Softmax(Qb * Ka^T / sqrt(d)) * Va

F2 = Conv_1x1(Concat_c(A2, B2)) + SiLU(BN(Conv_1x1(Concat_c(Oa, Ob))))
```

Full cross-attention fusion:

```text
Oa = Softmax(Qa * Kb^T / sqrt(d)) * Vb
Ob = Softmax(Qb * Ka^T / sqrt(d)) * Va

F3 = Conv_1x1(Concat_c(A3, B3)) + SiLU(BN(Conv_1x1(Concat_c(Oa, Ob))))
```

Decoder cross-attention:

```text
Q = D * Wq
K = S * Wk
V = S * Wv

R = Softmax(Q * K^T / sqrt(d)) * V
```

Adaptive gate:

```text
G = sigmoid(BN(Conv_3x3(Concat_c(D, R))))
F_prime = G odot R + (1 - G) odot D
```

Residual refinement:

```text
U = F_prime + SiLU(BN(Conv_3x3(F_prime)))
```

Output head:

```text
T0   = CARAFE(U0)
H1   = SiLU(BN(Conv_3x3(T0)))
H2   = BN(Conv_3x3(H1))
Hres = T0 + H2
Y    = Conv_1x1(Hres)
```
