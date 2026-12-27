# Cross-Family VISAGE Summary

## 1. Fisher-Rao Geometry

| Family | Dataset | Res | Run | cond(A5) | cond(A3) | theta_min(A5,B) | theta_min(A3,B) |
|---|---|---:|---|---:|---:|---:|---:|
| fasterrcnn_r50_v2 | antmoving | 320 | fasterrcnn_antmoving_s42 | 12.78 | 1.58 | 19.4° | 37.88° |
| fasterrcnn_r50_v2 | antmoving | 320 | fasterrcnn_antmoving_s44 | 12.65 | 1.57 | 19.56° | 37.68° |
| fcos_r50 | antmoving | 320 | fcos_antmoving_s42 | 17.68 | 1.75 | 23.49° | 40.68° |
| retinanet_r50_v2 | antmoving | 320 | retinanet_antmoving_s42 | 12.41 | 1.86 | 26.81° | 42.81° |
| rtdetr_l | antmoving | 320 | rtdetr_antmoving_s42 | 23.32 | 2.21 | 24.65° | 29.92° |
| rtdetr_l | antmoving | 320 | rtdetr_antmoving_s43 | 23.30 | 2.21 | 24.61° | 29.8° |
| rtdetr_l | antmoving | 320 | rtdetr_antmoving_s44 | 23.41 | 2.22 | 24.59° | 29.83° |
| yolo11m | antmoving | 320 | yolo11m_antmoving_s42 | 26.15 | 1.59 | 23.02° | 30.53° |
| yolo11m | antmoving | 320 | yolo11m_antmoving_s43 | 18.00 | 1.73 | 13.05° | 23.82° |
| yolo11m | antmoving | 320 | yolo11m_antmoving_s44 | 18.19 | 1.58 | 12.67° | 26.64° |
| yolo11m | bdd100k | 640 | yolo11m_bdd100k_s42 | 24.30 | 2.45 | 18.36° | 24.61° |
| yolo11n | antmoving | 320 | yolo11n_antmoving_r320_s42 | 20.76 | 1.87 | 16.38° | 29.67° |
| yolo11n | antmoving | 320 | yolo11n_antmoving_r320_s43 | 20.20 | 1.78 | 16.32° | 28.85° |
| yolo11n | antmoving | 320 | yolo11n_antmoving_r320_s44 | 21.15 | 1.84 | 16.64° | 28.74° |

## 2. Zero-Retuning Policy & External TTA Comparison

> Safety violation (`Viol`): `d_src < -1.5 pp` or `wc < -1.5 pp`. Grouped strictly by `(family[+bright], dataset, resolution)`.

| Group (Family / Dataset / Res) | Policy | N | d_tgt (pp) | d_src (pp) | wc (pp) | Neg | Viol |
|---|---|---:|---:|---:|---:|---:|---:|
| fasterrcnn_r50_v2 / antmoving / R320 | pofa_v1 | 2 | -0.138 | +0.016 | -0.508 | 1/2 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | phys_gate_025 | 2 | -0.133 | +0.038 | -0.877 | 1/2 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | phys_gate_050 | 2 | -1.104 | -0.474 | -2.704 | 2/2 | 2 |
| fasterrcnn_r50_v2 / antmoving / R320 | out_only | 2 | -0.138 | +0.016 | -0.508 | 1/2 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | n64_a025 | 2 | -0.135 | +0.056 | -1.057 | 2/2 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | n64_std_bn | 2 | -4.935 | -3.122 | -8.589 | 2/2 | 2 |
| fasterrcnn_r50_v2 / antmoving / R320 | dua_n64 | 2 | +1.349 | -0.217 | -1.213 | 0/2 | 1 |
| fasterrcnn_r50_v2 / antmoving / R320 | safe_oracle | 2 | +0.005 | +0.022 | +0.000 | 0/2 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | tent_n64 | 2 | +0.996 | -1.038 | -0.550 | 1/2 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | sar_n64 | 2 | +1.455 | -0.843 | -2.474 | 0/2 | 2 |
| fasterrcnn_r50_v2 / antmoving / R320 | mixnorm_allbn_a025 | 2 | +0.870 | -2.236 | -1.338 | 0/2 | 2 |
| fasterrcnn_r50_v2 / antmoving / R320 | adabn_allbn_a100 | 2 | -41.075 | -62.661 | -60.065 | 2/2 | 2 |
| fasterrcnn_r50_v2 / antmoving / R320 | mid2_bn_a025 | 2 | -0.080 | -0.048 | -0.411 | 1/2 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | late2_bn_a025 | 2 | +0.195 | +0.125 | -0.138 | 0/2 | 0 |
| fcos_r50 / antmoving / R320 | pofa_v1 | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| fcos_r50 / antmoving / R320 | phys_gate_025 | 1 | -0.348 | -0.544 | -1.945 | 1/1 | 1 |
| fcos_r50 / antmoving / R320 | phys_gate_050 | 1 | -5.571 | -2.540 | -10.857 | 1/1 | 1 |
| fcos_r50 / antmoving / R320 | out_only | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| fcos_r50 / antmoving / R320 | n64_a025 | 1 | -0.353 | -0.514 | -2.119 | 1/1 | 1 |
| fcos_r50 / antmoving / R320 | n64_std_bn | 1 | -38.860 | -16.037 | -64.541 | 1/1 | 1 |
| fcos_r50 / antmoving / R320 | dua_n64 | 1 | +1.324 | -1.104 | -2.754 | 0/1 | 1 |
| fcos_r50 / antmoving / R320 | safe_oracle | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| fcos_r50 / antmoving / R320 | tent_n64 | 1 | +0.858 | -1.605 | -4.023 | 0/1 | 1 |
| fcos_r50 / antmoving / R320 | sar_n64 | 1 | +0.291 | -3.595 | -3.600 | 0/1 | 1 |
| fcos_r50 / antmoving / R320 | mixnorm_allbn_a025 | 1 | -0.480 | -3.354 | -4.280 | 1/1 | 1 |
| fcos_r50 / antmoving / R320 | adabn_allbn_a100 | 1 | -63.266 | -63.212 | -78.129 | 1/1 | 1 |
| fcos_r50 / antmoving / R320 | mid2_bn_a025 | 1 | +0.674 | -0.086 | -0.280 | 0/1 | 0 |
| fcos_r50 / antmoving / R320 | late2_bn_a025 | 1 | +0.289 | +0.036 | +0.011 | 0/1 | 0 |
| retinanet_r50_v2 / antmoving / R320 | pofa_v1 | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| retinanet_r50_v2 / antmoving / R320 | phys_gate_025 | 1 | -8.688 | -2.621 | -19.096 | 1/1 | 1 |
| retinanet_r50_v2 / antmoving / R320 | phys_gate_050 | 1 | -61.011 | -21.344 | -74.826 | 1/1 | 1 |
| retinanet_r50_v2 / antmoving / R320 | out_only | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| retinanet_r50_v2 / antmoving / R320 | n64_a025 | 1 | -8.883 | -2.487 | -19.263 | 1/1 | 1 |
| retinanet_r50_v2 / antmoving / R320 | n64_std_bn | 1 | -67.529 | -56.031 | -76.205 | 1/1 | 1 |
| retinanet_r50_v2 / antmoving / R320 | dua_n64 | 1 | +1.063 | -0.626 | -0.338 | 0/1 | 0 |
| retinanet_r50_v2 / antmoving / R320 | safe_oracle | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| retinanet_r50_v2 / antmoving / R320 | tent_n64 | 1 | +0.837 | -1.490 | -0.996 | 0/1 | 0 |
| retinanet_r50_v2 / antmoving / R320 | sar_n64 | 1 | +1.168 | -2.937 | -2.275 | 0/1 | 1 |
| retinanet_r50_v2 / antmoving / R320 | mixnorm_allbn_a025 | 1 | -4.072 | -2.983 | -7.672 | 1/1 | 1 |
| retinanet_r50_v2 / antmoving / R320 | adabn_allbn_a100 | 1 | -67.178 | -59.066 | -76.138 | 1/1 | 1 |
| retinanet_r50_v2 / antmoving / R320 | mid2_bn_a025 | 1 | +0.094 | -0.069 | -0.441 | 0/1 | 0 |
| retinanet_r50_v2 / antmoving / R320 | late2_bn_a025 | 1 | +0.002 | +0.015 | -0.243 | 0/1 | 0 |
| rtdetr_l / antmoving / R320 | pofa_v1 | 3 | +0.543 | -0.242 | -0.459 | 0/3 | 1 |
| rtdetr_l / antmoving / R320 | phys_gate_025 | 3 | +0.791 | -0.220 | -0.916 | 0/3 | 1 |
| rtdetr_l / antmoving / R320 | phys_gate_050 | 3 | +0.778 | -0.765 | -1.617 | 0/3 | 2 |
| rtdetr_l / antmoving / R320 | out_only | 3 | +0.543 | -0.242 | -0.459 | 0/3 | 1 |
| rtdetr_l / antmoving / R320 | n64_a025 | 3 | +0.827 | -0.230 | -0.840 | 0/3 | 1 |
| rtdetr_l / antmoving / R320 | n64_std_bn | 3 | -0.855 | -6.976 | -6.987 | 3/3 | 3 |
| rtdetr_l / antmoving / R320 | dua_n64 | 3 | +0.917 | -1.576 | -0.629 | 0/3 | 2 |
| rtdetr_l / antmoving / R320 | safe_oracle | 3 | +0.684 | -0.199 | +0.000 | 0/3 | 0 |
| rtdetr_l / antmoving / R320 | tent_n64 | 3 | +1.319 | -0.657 | +0.250 | 0/3 | 0 |
| rtdetr_l / antmoving / R320 | sar_n64 | 3 | +0.983 | -0.907 | -0.006 | 0/3 | 1 |
| rtdetr_l / antmoving / R320 | mixnorm_allbn_a025 | 3 | -4.018 | -10.337 | -8.351 | 3/3 | 3 |
| rtdetr_l / antmoving / R320 | adabn_allbn_a100 | 3 | -74.963 | -69.310 | -78.122 | 3/3 | 3 |
| rtdetr_l / antmoving / R320 | mid2_bn_a025 | 3 | +0.058 | +0.006 | -0.116 | 0/3 | 0 |
| rtdetr_l / antmoving / R320 | late2_bn_a025 | 3 | +0.016 | -0.062 | -0.113 | 0/3 | 0 |
| yolo11m / antmoving / R320 | pofa_v1 | 3 | +1.247 | -1.353 | -0.456 | 0/3 | 1 |
| yolo11m / antmoving / R320 | phys_gate_025 | 3 | +8.948 | -0.573 | -0.077 | 0/3 | 1 |
| yolo11m / antmoving / R320 | phys_gate_050 | 3 | +13.265 | -2.727 | +0.241 | 0/3 | 2 |
| yolo11m / antmoving / R320 | out_only | 3 | +1.247 | -1.353 | -0.456 | 0/3 | 1 |
| yolo11m / antmoving / R320 | n64_a025 | 3 | +9.081 | -0.564 | +0.010 | 0/3 | 1 |
| yolo11m / antmoving / R320 | n64_std_bn | 3 | +14.232 | -20.398 | -15.110 | 1/3 | 3 |
| yolo11m / antmoving / R320 | dua_n64 | 3 | +12.241 | -13.404 | +2.206 | 0/3 | 3 |
| yolo11m / antmoving / R320 | safe_oracle | 3 | +5.199 | -0.673 | +0.000 | 0/3 | 0 |
| yolo11m / antmoving / R320 | tent_n64 | 3 | +8.702 | -1.516 | +1.315 | 0/3 | 2 |
| yolo11m / antmoving / R320 | sar_n64 | 3 | +8.816 | -1.839 | +1.100 | 0/3 | 2 |
| yolo11m / antmoving / R320 | mixnorm_allbn_a025 | 3 | -20.855 | -48.947 | -46.450 | 3/3 | 3 |
| yolo11m / antmoving / R320 | adabn_allbn_a100 | 3 | -48.084 | -65.312 | -68.053 | 3/3 | 3 |
| yolo11m / antmoving / R320 | mid2_bn_a025 | 3 | +0.268 | +0.025 | -0.100 | 1/3 | 0 |
| yolo11m / antmoving / R320 | late2_bn_a025 | 3 | +0.771 | +0.003 | -0.003 | 1/3 | 0 |
| yolo11m / bdd100k / R640 | pofa_v1 | 6 | +0.199 | -0.108 | +0.044 | 0/6 | 0 |
| yolo11m / bdd100k / R640 | phys_gate_025 | 6 | +0.199 | -0.108 | +0.044 | 0/6 | 0 |
| yolo11m / bdd100k / R640 | phys_gate_050 | 6 | +0.277 | -0.383 | +0.006 | 0/6 | 1 |
| yolo11m / bdd100k / R640 | out_only | 6 | +0.001 | -0.170 | -0.808 | 3/6 | 1 |
| yolo11m / bdd100k / R640 | n64_a025 | 6 | -0.062 | -0.285 | -1.052 | 4/6 | 1 |
| yolo11m / bdd100k / R640 | n64_std_bn | 6 | -1.453 | -4.107 | -4.155 | 5/6 | 6 |
| yolo11m / bdd100k / R640 | dua_n64 | 6 | +0.162 | -1.549 | -1.674 | 3/6 | 4 |
| yolo11m / bdd100k / R640 | safe_oracle | 6 | +0.273 | -0.222 | +0.000 | 0/6 | 0 |
| yolo11n / antmoving / R160 | tent_n64 | 3 | +5.563 | -0.732 | +1.597 | 0/3 | 0 |
| yolo11n / antmoving / R160 | sar_n64 | 3 | +5.565 | -0.716 | +1.704 | 0/3 | 0 |
| yolo11n / antmoving / R160 | mixnorm_allbn_a025 | 3 | +6.936 | -8.096 | -3.714 | 0/3 | 3 |
| yolo11n / antmoving / R160 | adabn_allbn_a100 | 3 | -51.941 | -59.588 | -69.397 | 3/3 | 3 |
| yolo11n / antmoving / R160 | mid2_bn_a025 | 3 | +0.104 | -0.159 | -0.348 | 1/3 | 0 |
| yolo11n / antmoving / R160 | late2_bn_a025 | 3 | +0.000 | +0.000 | +0.000 | 0/3 | 0 |
| yolo11n / antmoving / R320 | pofa_v1 | 3 | -4.975 | -2.799 | -25.523 | 3/3 | 3 |
| yolo11n / antmoving / R320 | phys_gate_025 | 3 | -1.065 | -0.446 | -8.739 | 3/3 | 3 |
| yolo11n / antmoving / R320 | phys_gate_050 | 3 | -11.223 | -1.921 | -50.917 | 3/3 | 3 |
| yolo11n / antmoving / R320 | out_only | 3 | -4.975 | -2.799 | -25.523 | 3/3 | 3 |
| yolo11n / antmoving / R320 | n64_a025 | 3 | -0.815 | -0.410 | -7.606 | 3/3 | 3 |
| yolo11n / antmoving / R320 | n64_std_bn | 3 | -29.126 | -17.112 | -75.597 | 3/3 | 3 |
| yolo11n / antmoving / R320 | dua_n64 | 3 | +2.036 | -1.616 | -0.776 | 0/3 | 2 |
| yolo11n / antmoving / R320 | safe_oracle | 3 | +0.000 | +0.000 | +0.000 | 0/3 | 0 |
| yolo11n / antmoving / R320 | tent_n64 | 3 | +1.975 | -0.579 | -0.140 | 0/3 | 0 |
| yolo11n / antmoving / R320 | sar_n64 | 3 | +2.098 | -1.304 | -0.641 | 0/3 | 1 |
| yolo11n / antmoving / R320 | mixnorm_allbn_a025 | 3 | -15.339 | -14.178 | -63.422 | 3/3 | 3 |
| yolo11n / antmoving / R320 | adabn_allbn_a100 | 3 | -72.193 | -64.818 | -79.338 | 3/3 | 3 |
| yolo11n / antmoving / R320 | mid2_bn_a025 | 3 | +0.324 | +0.013 | -0.309 | 0/3 | 0 |
| yolo11n / antmoving / R320 | late2_bn_a025 | 3 | +0.000 | +0.000 | +0.000 | 0/3 | 0 |
| yolo11n / bdd100k / R640 | tent_n64 | 18 | +0.827 | -0.662 | -0.346 | 2/18 | 0 |
| yolo11n / bdd100k / R640 | sar_n64 | 18 | +0.830 | -0.606 | -0.379 | 3/18 | 0 |
| yolo11n / bdd100k / R640 | mixnorm_allbn_a025 | 18 | -1.937 | -5.626 | -5.988 | 15/18 | 16 |
| yolo11n / bdd100k / R640 | adabn_allbn_a100 | 18 | -11.304 | -17.442 | -24.175 | 18/18 | 18 |
| yolo11n / bdd100k / R640 | mid2_bn_a025 | 18 | +0.036 | -0.075 | -0.272 | 6/18 | 0 |
| yolo11n / bdd100k / R640 | late2_bn_a025 | 18 | +0.002 | -0.003 | -0.006 | 8/18 | 0 |
| yolo11n / tirod / R640 | tent_n64 | 18 | +1.218 | +0.176 | -1.052 | 5/18 | 4 |
| yolo11n / tirod / R640 | sar_n64 | 18 | +1.178 | +0.171 | -1.026 | 5/18 | 4 |
| yolo11n / tirod / R640 | mixnorm_allbn_a025 | 18 | -2.659 | -16.874 | -8.780 | 13/18 | 18 |
| yolo11n / tirod / R640 | adabn_allbn_a100 | 18 | -7.053 | -31.178 | -17.653 | 18/18 | 18 |
| yolo11n / tirod / R640 | mid2_bn_a025 | 18 | +0.272 | +0.089 | -0.224 | 5/18 | 0 |
| yolo11n / tirod / R640 | late2_bn_a025 | 18 | -0.000 | +0.009 | -0.000 | 1/18 | 0 |
| yolov8n / antmoving / R160 | tent_n64 | 3 | +4.110 | -0.554 | +0.257 | 0/3 | 0 |
| yolov8n / antmoving / R160 | sar_n64 | 3 | +4.093 | -0.573 | +0.158 | 0/3 | 0 |
| yolov8n / antmoving / R160 | mixnorm_allbn_a025 | 3 | +3.929 | -6.815 | -3.382 | 0/3 | 3 |
| yolov8n / antmoving / R160 | adabn_allbn_a100 | 3 | -51.769 | -58.238 | -70.484 | 3/3 | 3 |
| yolov8n / antmoving / R160 | mid2_bn_a025 | 3 | -0.053 | -0.171 | -0.448 | 2/3 | 0 |
| yolov8n / antmoving / R160 | late2_bn_a025 | 3 | -0.006 | -0.019 | -0.068 | 2/3 | 0 |
