# Cross-Family VISAGE Summary

## 1. Fisher-Rao Geometry

| Family | Dataset | Res | Run | cond(A5) | cond(A3) | theta_min(A5,B) | theta_min(A3,B) |
|---|---|---:|---|---:|---:|---:|---:|
| fasterrcnn_r50_v2 | antmoving | 320 | fasterrcnn_antmoving_s42 | 12.78 | 1.58 | 19.4° | 37.88° |
| fcos_r50 | antmoving | 320 | fcos_antmoving_s42 | 17.68 | 1.75 | 23.49° | 40.68° |
| retinanet_r50_v2 | antmoving | 320 | retinanet_antmoving_s42 | 12.41 | 1.86 | 26.81° | 42.81° |
| rtdetr_l | antmoving | 320 | rtdetr_antmoving_s42 | 23.32 | 2.21 | 24.65° | 29.92° |
| yolo11m | antmoving | 320 | yolo11m_antmoving_s42 | 26.15 | 1.59 | 23.02° | 30.53° |
| yolo11m | antmoving | 320 | yolo11m_antmoving_s44 | 18.19 | 1.58 | 12.67° | 26.64° |
| yolo11n | antmoving | 320 | yolo11n_antmoving_r320_s42 | 20.76 | 1.87 | 16.38° | 29.67° |
| yolo11n | antmoving | 320 | yolo11n_antmoving_r320_s43 | 20.20 | 1.78 | 16.32° | 28.85° |
| yolo11n | antmoving | 320 | yolo11n_antmoving_r320_s44 | 21.15 | 1.84 | 16.64° | 28.74° |

## 2. Zero-Retuning Policy & External TTA Comparison

> Safety violation (`Viol`): `d_src < -1.5 pp` or `wc < -1.5 pp`. Grouped strictly by `(family[+bright], dataset, resolution)`.

| Group (Family / Dataset / Res) | Policy | N | d_tgt (pp) | d_src (pp) | wc (pp) | Neg | Viol |
|---|---|---:|---:|---:|---:|---:|---:|
| fasterrcnn_r50_v2 / antmoving / R320 | pofa_v1 | 1 | -0.277 | +0.032 | -1.016 | 1/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | phys_gate_025 | 1 | -0.277 | +0.032 | -1.016 | 1/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | phys_gate_050 | 1 | -1.525 | -0.288 | -2.915 | 1/1 | 1 |
| fasterrcnn_r50_v2 / antmoving / R320 | out_only | 1 | -0.277 | +0.032 | -1.016 | 1/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | n64_a025 | 1 | -0.215 | +0.137 | -1.065 | 1/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | n64_std_bn | 1 | -5.077 | -3.048 | -7.956 | 1/1 | 1 |
| fasterrcnn_r50_v2 / antmoving / R320 | dua_n64 | 1 | +1.620 | -0.623 | -0.857 | 0/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | safe_oracle | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | tent_n64 | 1 | -0.046 | -1.367 | -1.067 | 1/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | sar_n64 | 1 | +1.617 | -1.457 | -2.531 | 0/1 | 1 |
| fasterrcnn_r50_v2 / antmoving / R320 | mixnorm_allbn_a025 | 1 | +0.518 | -2.794 | -1.360 | 0/1 | 1 |
| fasterrcnn_r50_v2 / antmoving / R320 | adabn_allbn_a100 | 1 | -39.424 | -62.654 | -55.162 | 1/1 | 1 |
| fasterrcnn_r50_v2 / antmoving / R320 | mid2_bn_a025 | 1 | +0.011 | -0.171 | -0.205 | 0/1 | 0 |
| fasterrcnn_r50_v2 / antmoving / R320 | late2_bn_a025 | 1 | +0.101 | +0.194 | -0.199 | 0/1 | 0 |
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
| rtdetr_l / antmoving / R320 | pofa_v1 | 1 | +0.408 | -0.299 | -1.719 | 0/1 | 1 |
| rtdetr_l / antmoving / R320 | phys_gate_025 | 1 | +0.408 | -0.299 | -1.719 | 0/1 | 1 |
| rtdetr_l / antmoving / R320 | phys_gate_050 | 1 | +0.227 | -0.871 | -2.500 | 0/1 | 1 |
| rtdetr_l / antmoving / R320 | out_only | 1 | +0.408 | -0.299 | -1.719 | 0/1 | 1 |
| rtdetr_l / antmoving / R320 | n64_a025 | 1 | +0.389 | -0.296 | -1.627 | 0/1 | 1 |
| rtdetr_l / antmoving / R320 | n64_std_bn | 1 | -0.977 | -6.465 | -6.629 | 1/1 | 1 |
| rtdetr_l / antmoving / R320 | dua_n64 | 1 | +1.145 | -2.028 | -0.961 | 0/1 | 1 |
| rtdetr_l / antmoving / R320 | safe_oracle | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
| rtdetr_l / antmoving / R320 | tent_n64 | 1 | +1.323 | -0.939 | +0.291 | 0/1 | 0 |
| rtdetr_l / antmoving / R320 | sar_n64 | 1 | +1.011 | -1.573 | -0.183 | 0/1 | 1 |
| rtdetr_l / antmoving / R320 | mixnorm_allbn_a025 | 1 | -6.025 | -11.170 | -10.201 | 1/1 | 1 |
| rtdetr_l / antmoving / R320 | adabn_allbn_a100 | 1 | -74.250 | -69.160 | -76.993 | 1/1 | 1 |
| rtdetr_l / antmoving / R320 | mid2_bn_a025 | 1 | +0.009 | -0.029 | -0.224 | 0/1 | 0 |
| rtdetr_l / antmoving / R320 | late2_bn_a025 | 1 | +0.004 | -0.153 | -0.164 | 0/1 | 0 |
| yolo11m / antmoving / R320 | pofa_v1 | 2 | +1.871 | -2.029 | -0.685 | 0/2 | 1 |
| yolo11m / antmoving / R320 | phys_gate_025 | 2 | +7.697 | -0.496 | +1.309 | 0/2 | 0 |
| yolo11m / antmoving / R320 | phys_gate_050 | 2 | +11.094 | -2.503 | +2.654 | 0/2 | 1 |
| yolo11m / antmoving / R320 | out_only | 2 | +1.871 | -2.029 | -0.685 | 0/2 | 1 |
| yolo11m / antmoving / R320 | n64_a025 | 2 | +7.861 | -0.488 | +1.436 | 0/2 | 0 |
| yolo11m / antmoving / R320 | n64_std_bn | 2 | +8.216 | -18.058 | -20.791 | 1/2 | 2 |
| yolo11m / antmoving / R320 | dua_n64 | 2 | +10.855 | -7.580 | +2.506 | 0/2 | 2 |
| yolo11m / antmoving / R320 | safe_oracle | 2 | +7.799 | -1.009 | +0.000 | 0/2 | 0 |
| yolo11m / antmoving / R320 | tent_n64 | 2 | +7.523 | -1.335 | +1.489 | 0/2 | 1 |
| yolo11m / antmoving / R320 | sar_n64 | 2 | +7.723 | -1.812 | +1.251 | 0/2 | 1 |
| yolo11m / antmoving / R320 | mixnorm_allbn_a025 | 2 | -24.216 | -42.122 | -43.499 | 2/2 | 2 |
| yolo11m / antmoving / R320 | adabn_allbn_a100 | 2 | -55.852 | -65.779 | -70.516 | 2/2 | 2 |
| yolo11m / antmoving / R320 | mid2_bn_a025 | 2 | +0.040 | +0.011 | -0.150 | 1/2 | 0 |
| yolo11m / antmoving / R320 | late2_bn_a025 | 2 | +0.623 | +0.028 | -0.004 | 1/2 | 0 |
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
| yolo11n / bdd100k / R640 | tent_n64 | 6 | +0.759 | -0.742 | -0.299 | 0/6 | 0 |
| yolo11n / bdd100k / R640 | sar_n64 | 6 | +0.744 | -0.712 | -0.361 | 1/6 | 0 |
| yolo11n / bdd100k / R640 | mixnorm_allbn_a025 | 6 | -1.759 | -5.283 | -5.862 | 4/6 | 5 |
| yolo11n / bdd100k / R640 | adabn_allbn_a100 | 6 | -11.097 | -17.297 | -24.715 | 6/6 | 6 |
| yolo11n / bdd100k / R640 | mid2_bn_a025 | 6 | +0.015 | -0.124 | -0.396 | 3/6 | 0 |
| yolo11n / bdd100k / R640 | late2_bn_a025 | 6 | +0.003 | -0.005 | -0.003 | 2/6 | 0 |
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
