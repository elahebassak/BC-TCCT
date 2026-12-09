## Classical decoders: -ln(BER) over coded bits / FER   (Eb/N0 = 4 / 5 / 6 dB)

| code | states | decoder | -ln(BER) | FER | frame errors |
|---|---|---|---|---|---|
| (2,1,3) | 4 | ML | 6.96 / 8.77 / 11.22 | 1.28e-02 / 2.24e-03 / 2.04e-04 | 841 / 147 / 107 |
| (2,1,3) | 4 | WAVA1 | 5.82 / 6.99 / 8.29 | 3.70e-02 / 1.21e-02 / 3.48e-03 | 2426 / 792 / 1824 |
| (2,1,3) | 4 | WAVA2 | 6.96 / 8.77 / 11.22 | 1.28e-02 / 2.24e-03 / 2.04e-04 | 841 / 147 / 107 |
| (2,1,3) | 4 | WAVA4 | 6.96 / 8.77 / 11.22 | 1.28e-02 / 2.24e-03 / 2.04e-04 | 841 / 147 / 107 |
| (2,1,4) | 8 | ML | 7.80 / 10.25 / 12.93 | 4.56e-03 / 4.16e-04 / 3.02e-05 | 299 / 109 / 103 |
| (2,1,4) | 8 | WAVA1 | 5.81 / 6.96 / 8.13 | 3.07e-02 / 1.05e-02 / 3.43e-03 | 2014 / 2741 / 11679 |
| (2,1,4) | 8 | WAVA2 | 7.80 / 10.25 / 12.93 | 4.56e-03 / 4.16e-04 / 3.02e-05 | 299 / 109 / 103 |
| (2,1,4) | 8 | WAVA4 | 7.80 / 10.25 / 12.93 | 4.56e-03 / 4.16e-04 / 3.02e-05 | 299 / 109 / 103 |
| (2,1,7) | 64 | ML | 8.48 / 11.60 / 15.36 | 8.74e-04 / 4.11e-05 / 1.02e-06 | 112 / 100 / 100 |
| (2,1,7) | 64 | WAVA1 | 5.39 / 6.56 / 7.84 | 1.91e-02 / 6.16e-03 / 1.78e-03 | 2453 / 15010 / 174260 |
| (2,1,7) | 64 | WAVA2 | 8.09 / 11.08 / 14.93 | 1.24e-03 / 6.69e-05 / 1.52e-06 | 159 / 163 / 149 |
| (2,1,7) | 64 | WAVA4 | 8.29 / 11.29 / 15.07 | 1.05e-03 / 5.50e-05 / 1.34e-06 | 134 / 134 / 131 |
| (3,1,7) | 64 | ML | 11.50 / 15.31 / 19.54 | 7.38e-05 / 1.69e-06 / 2.52e-08 | 100 / 100 / 18 |
| (3,1,7) | 64 | WAVA1 | 5.66 / 6.64 / 7.73 | 2.46e-02 / 9.64e-03 / 3.30e-03 | 33296 / 569820 / 2354643 |
| (3,1,7) | 64 | WAVA2 | 11.50 / 15.31 / 19.54 | 7.38e-05 / 1.69e-06 / 2.52e-08 | 100 / 100 / 18 |
| (3,1,7) | 64 | WAVA4 | 11.50 / 15.31 / 19.54 | 7.38e-05 / 1.69e-06 / 2.52e-08 | 100 / 100 / 18 |
| (3,2,3) | 16 | ML | 7.95 / 10.54 / 13.56 | 7.14e-03 / 5.75e-04 / 2.99e-05 | 468 / 113 / 100 |
| (3,2,3) | 16 | WAVA1 | 6.07 / 7.46 / 8.93 | 4.13e-02 / 1.15e-02 / 2.81e-03 | 2707 / 2252 / 9396 |
| (3,2,3) | 16 | WAVA2 | 7.95 / 10.54 / 13.56 | 7.14e-03 / 5.75e-04 / 2.99e-05 | 468 / 113 / 100 |
| (3,2,3) | 16 | WAVA4 | 7.95 / 10.54 / 13.56 | 7.14e-03 / 5.75e-04 / 2.99e-05 | 468 / 113 / 100 |

## Neural decoders: -ln(BER) / FER, mean over seeds (std in parentheses when more than one seed)

| code | tie | prior | PCM | d | params | seeds | -ln(BER) 4/5/6 dB | FER 4/5/6 dB | shift-equivariance gap |
|---|---|---|---|---|---|---|---|---|---|
| (2,1,3) | body | dist | square | 160 | 65,039 | 3 | 6.66 (0.06) / 8.61 (0.05) / 10.99 (0.04) | 2.92e-02 / 4.40e-03 / 4.57e-04 | 4.9e-01 |
| (2,1,3) | full | dist | square | 160 | 47,957 | 1 | 6.73 / 8.67 / 11.10 | 2.56e-02 / 4.04e-03 / 3.88e-04 | 2.2e-03 |
| (2,1,3) | none | dist | square | 160 | 1,895,543 | 1 | 6.47 / 8.42 / 10.71 | 3.86e-02 / 6.28e-03 / 6.53e-04 | 8.2e-01 |
| (2,1,7) | body | dist | square | 80 | 29,719 | 3 | 5.07 (0.07) / 6.93 (0.11) / 9.38 (0.10) | 7.56e-02 / 1.47e-02 / 1.55e-03 | 8.7e-01 |
| (2,1,7) | full | dist | square | 80 | 24,437 | 1 | 5.02 / 6.79 / 9.13 | 9.10e-02 / 1.99e-02 / 2.36e-03 | 5.0e-03 |
| (2,1,7) | none | dist | square | 80 | 477,663 | 1 | 4.77 / 6.44 / 8.62 | 1.17e-01 / 2.79e-02 / 3.82e-03 | 1.3e+00 |
| (3,2,3) | none | dist | square | 240 | 4,254,223 | 1 | 6.92 / 9.51 / 12.51 | 4.28e-02 / 3.84e-03 / 2.00e-04 | 5.7e-01 |

Per-seed values:
- 213_tie-body_prior-dist_pcm-square_seed0 (epochs 1000): 6.70 / 8.64 / 10.99
- 213_tie-body_prior-dist_pcm-square_seed1 (epochs 1000): 6.68 / 8.63 / 10.94
- 213_tie-body_prior-dist_pcm-square_seed2 (epochs 1000): 6.59 / 8.55 / 11.02
- 213_tie-full_prior-dist_pcm-square_seed0 (epochs 1000): 6.73 / 8.67 / 11.10
- 213_tie-none_prior-dist_pcm-square_seed0 (epochs 1000): 6.47 / 8.42 / 10.71
- 217_tie-body_prior-dist_pcm-square_seed0 (epochs 1000): 5.15 / 7.05 / 9.50
- 217_tie-body_prior-dist_pcm-square_seed1 (epochs 1000): 5.06 / 6.90 / 9.32
- 217_tie-body_prior-dist_pcm-square_seed2 (epochs 1000): 5.01 / 6.84 / 9.33
- 217_tie-full_prior-dist_pcm-square_seed0 (epochs 1000): 5.02 / 6.79 / 9.13
- 217_tie-none_prior-dist_pcm-square_seed0 (epochs 1000): 4.77 / 6.44 / 8.62
- 323_tie-none_prior-dist_pcm-square_seed0 (epochs 1000): 6.92 / 9.51 / 12.51

## Timing on one device: cpu  threads=1   (microseconds per frame)

**(2,1,3)** (4 states): exact ML = 1,280 ACS operations, WAVA(2) <= 640, BC-TCCT = 6.88e+08 FLOPs
- batch 1: exact ML 2609.7; WAVA(2) 2695.9; WAVA(4) 2733.2; BC-TCCT (tie=body, dist) 20353.7; mask ablation (tie=body, mask) 20672.2; equivariant (tie=full, dist) 20357.1
- batch 256: exact ML 23.9; WAVA(2) 36.2; WAVA(4) 36.0; BC-TCCT (tie=body, dist) 13462.4; mask ablation (tie=body, mask) 14423.9; equivariant (tie=full, dist) 13160.3
**(2,1,4)** (8 states): exact ML = 5,120 ACS operations, WAVA(2) <= 1,280, BC-TCCT = 6.88e+08 FLOPs
- batch 1: exact ML 2594.5; WAVA(2) 2686.4; WAVA(4) 2664.0; BC-TCCT (tie=body, dist) 20214.6; mask ablation (tie=body, mask) 20520.8; equivariant (tie=full, dist) 20171.6
- batch 256: exact ML 50.3; WAVA(2) 47.1; WAVA(4) 94.2; BC-TCCT (tie=body, dist) 12960.4; mask ablation (tie=body, mask) 14059.5; equivariant (tie=full, dist) 13028.2
**(2,1,7)** (64 states): exact ML = 163,840 ACS operations, WAVA(2) <= 5,120, BC-TCCT = 8.60e+07 FLOPs
- batch 1: exact ML 2466.0; WAVA(2) 1497.8; WAVA(4) 1496.9; BC-TCCT (tie=body, dist) 6242.1; mask ablation (tie=body, mask) 6140.7; equivariant (tie=full, dist) 6710.0
- batch 256: exact ML 1231.7; WAVA(2) 51.2; WAVA(4) 51.5; BC-TCCT (tie=body, dist) 2608.6; mask ablation (tie=body, mask) 2924.8; equivariant (tie=full, dist) 2550.7
**(3,1,7)** (64 states): exact ML = 327,680 ACS operations, WAVA(2) <= 10,240, BC-TCCT = 2.32e+09 FLOPs
- batch 1: exact ML 4902.1; WAVA(2) 2866.0; WAVA(4) 2867.1; BC-TCCT (tie=body, dist) 51679.7; mask ablation (tie=body, mask) 52457.5; equivariant (tie=full, dist) 49679.8
- batch 256: exact ML 2399.9; WAVA(2) 104.9; WAVA(4) 105.6; BC-TCCT (tie=body, dist) 34280.7; mask ablation (tie=body, mask) 36586.6; equivariant (tie=full, dist) 35943.9
**(3,2,3)** (16 states): exact ML = 40,960 ACS operations, WAVA(2) <= 5,120, BC-TCCT = 2.32e+09 FLOPs
- batch 1: exact ML 2840.3; WAVA(2) 2756.4; WAVA(4) 2720.7; BC-TCCT (tie=body, dist) 51406.8; mask ablation (tie=body, mask) 52391.5; equivariant (tie=full, dist) 50075.1
- batch 256: exact ML 278.7; WAVA(2) 98.8; WAVA(4) 198.1; BC-TCCT (tie=body, dist) 34355.3; mask ablation (tie=body, mask) 36546.1; equivariant (tie=full, dist) 35984.1

## Timing on one device: cpu  threads=8   (microseconds per frame)

**(2,1,3)** (4 states): exact ML = 1,280 ACS operations, WAVA(2) <= 640, BC-TCCT = 6.88e+08 FLOPs
- batch 1: exact ML 2714.6; WAVA(2) 2759.2; WAVA(4) 2744.0; BC-TCCT (tie=body, dist) 7975.3; mask ablation (tie=body, mask) 7009.5; equivariant (tie=full, dist) 8161.5
- batch 256: exact ML 19.2; WAVA(2) 36.1; WAVA(4) 69.9; BC-TCCT (tie=body, dist) 3307.3; mask ablation (tie=body, mask) 3421.6; equivariant (tie=full, dist) 2549.6
**(2,1,4)** (8 states): exact ML = 5,120 ACS operations, WAVA(2) <= 1,280, BC-TCCT = 6.88e+08 FLOPs
- batch 1: exact ML 2678.9; WAVA(2) 2767.2; WAVA(4) 2728.4; BC-TCCT (tie=body, dist) 8042.0; mask ablation (tie=body, mask) 6989.9; equivariant (tie=full, dist) 8177.5
- batch 256: exact ML 24.9; WAVA(2) 41.8; WAVA(4) 83.0; BC-TCCT (tie=body, dist) 3184.5; mask ablation (tie=body, mask) 3273.4; equivariant (tie=full, dist) 2526.1
**(2,1,7)** (64 states): exact ML = 163,840 ACS operations, WAVA(2) <= 5,120, BC-TCCT = 8.60e+07 FLOPs
- batch 1: exact ML 1802.6; WAVA(2) 1541.9; WAVA(4) 1541.7; BC-TCCT (tie=body, dist) 4881.7; mask ablation (tie=body, mask) 3767.9; equivariant (tie=full, dist) 5259.1
- batch 256: exact ML 171.1; WAVA(2) 20.8; WAVA(4) 21.0; BC-TCCT (tie=body, dist) 932.3; mask ablation (tie=body, mask) 951.5; equivariant (tie=full, dist) 667.7
**(3,1,7)** (64 states): exact ML = 327,680 ACS operations, WAVA(2) <= 10,240, BC-TCCT = 2.32e+09 FLOPs
- batch 1: exact ML 3619.3; WAVA(2) 2947.1; WAVA(4) 2932.8; BC-TCCT (tie=body, dist) 13504.0; mask ablation (tie=body, mask) 12288.3; equivariant (tie=full, dist) 13498.3
- batch 256: exact ML 333.3; WAVA(2) 41.9; WAVA(4) 42.4; BC-TCCT (tie=body, dist) 7065.7; mask ablation (tie=body, mask) 7431.1; equivariant (tie=full, dist) 6857.9
**(3,2,3)** (16 states): exact ML = 40,960 ACS operations, WAVA(2) <= 5,120, BC-TCCT = 2.32e+09 FLOPs
- batch 1: exact ML 2831.7; WAVA(2) 2850.2; WAVA(4) 2829.1; BC-TCCT (tie=body, dist) 13614.0; mask ablation (tie=body, mask) 12364.7; equivariant (tie=full, dist) 13361.4
- batch 256: exact ML 52.3; WAVA(2) 55.7; WAVA(4) 110.8; BC-TCCT (tie=body, dist) 7078.4; mask ablation (tie=body, mask) 7392.8; equivariant (tie=full, dist) 6877.8

## Timing on one device: cuda NVIDIA H100 80GB HBM3 threads=None   (microseconds per frame)

**(2,1,3)** (4 states): exact ML = 1,280 ACS operations, WAVA(2) <= 640, BC-TCCT = 6.88e+08 FLOPs
- batch 1: exact ML 5509.9; WAVA(2) 6071.9; WAVA(4) 6034.3; BC-TCCT (tie=body, dist) 2956.2; mask ablation (tie=body, mask) 2606.0; equivariant (tie=full, dist) 3473.4
- batch 2048: exact ML 3.0; WAVA(2) 6.3; WAVA(4) 12.5; BC-TCCT (tie=body, dist) 43.6; mask ablation (tie=body, mask) 47.3; equivariant (tie=full, dist) 39.1
**(2,1,4)** (8 states): exact ML = 5,120 ACS operations, WAVA(2) <= 1,280, BC-TCCT = 6.88e+08 FLOPs
- batch 1: exact ML 5565.1; WAVA(2) 6142.6; WAVA(4) 6045.1; BC-TCCT (tie=body, dist) 2953.8; mask ablation (tie=body, mask) 2616.8; equivariant (tie=full, dist) 3533.0
- batch 2048: exact ML 2.9; WAVA(2) 6.3; WAVA(4) 12.6; BC-TCCT (tie=body, dist) 43.5; mask ablation (tie=body, mask) 47.3; equivariant (tie=full, dist) 39.2
**(2,1,7)** (64 states): exact ML = 163,840 ACS operations, WAVA(2) <= 5,120, BC-TCCT = 8.60e+07 FLOPs
- batch 1: exact ML 2850.2; WAVA(2) 3381.2; WAVA(4) 3381.6; BC-TCCT (tie=body, dist) 3025.3; mask ablation (tie=body, mask) 2690.3; equivariant (tie=full, dist) 3566.8
- batch 2048: exact ML 3.8; WAVA(2) 3.5; WAVA(4) 6.8; BC-TCCT (tie=body, dist) 11.2; mask ablation (tie=body, mask) 12.2; equivariant (tie=full, dist) 9.9
**(3,1,7)** (64 states): exact ML = 327,680 ACS operations, WAVA(2) <= 10,240, BC-TCCT = 2.32e+09 FLOPs
- batch 1: exact ML 5658.9; WAVA(2) 6190.7; WAVA(4) 6116.2; BC-TCCT (tie=body, dist) 3048.0; mask ablation (tie=body, mask) 2686.7; equivariant (tie=full, dist) 3635.4
- batch 2048: exact ML 7.5; WAVA(2) 6.4; WAVA(4) 12.6; BC-TCCT (tie=body, dist) 105.2; mask ablation (tie=body, mask) 112.1; equivariant (tie=full, dist) 104.7
**(3,2,3)** (16 states): exact ML = 40,960 ACS operations, WAVA(2) <= 5,120, BC-TCCT = 2.32e+09 FLOPs
- batch 1: exact ML 5681.4; WAVA(2) 6102.5; WAVA(4) 6156.5; BC-TCCT (tie=body, dist) 3025.5; mask ablation (tie=body, mask) 2657.8; equivariant (tie=full, dist) 3618.0
- batch 2048: exact ML 2.9; WAVA(2) 6.4; WAVA(4) 12.6; BC-TCCT (tie=body, dist) 105.1; mask ablation (tie=body, mask) 112.1; equivariant (tie=full, dist) 104.5
