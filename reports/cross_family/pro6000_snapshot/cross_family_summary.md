# Cross-Family VISAGE Summary

## 1. Fisher-Rao Geometry

| Family | Dataset | Res | Run | cond(A5) | cond(A3) | theta_min(A5,B) | theta_min(A3,B) |
|---|---|---:|---|---:|---:|---:|---:|
| fasterrcnn_r50_v2 | antmoving | 320 | fasterrcnn_antmoving_s42 | 12.78 | 1.58 | 19.4° | 37.88° |
| fcos_r50 | antmoving | 320 | fcos_antmoving_s42 | 17.68 | 1.75 | 23.49° | 40.68° |
| retinanet_r50_v2 | antmoving | 320 | retinanet_antmoving_s42 | 12.41 | 1.86 | 26.81° | 42.81° |
| rtdetr_l | antmoving | 320 | rtdetr_antmoving_s42 | 23.32 | 2.21 | 24.65° | 29.92° |
| yolo11m | antmoving | 320 | yolo11m_antmoving_s42 | 26.15 | 1.59 | 23.02° | 30.53° |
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
| yolo11m / antmoving / R320 | pofa_v1 | 1 | +3.742 | -4.059 | -1.369 | 0/1 | 1 |
| yolo11m / antmoving / R320 | phys_gate_025 | 1 | +2.973 | -0.464 | +0.289 | 0/1 | 0 |
| yolo11m / antmoving / R320 | phys_gate_050 | 1 | +3.176 | -1.491 | -1.178 | 0/1 | 0 |
| yolo11m / antmoving / R320 | out_only | 1 | +3.742 | -4.059 | -1.369 | 0/1 | 1 |
| yolo11m / antmoving / R320 | n64_a025 | 1 | +3.061 | -0.410 | +0.329 | 0/1 | 0 |
| yolo11m / antmoving / R320 | n64_std_bn | 1 | -9.853 | -15.334 | -51.806 | 1/1 | 1 |
| yolo11m / antmoving / R320 | dua_n64 | 1 | +4.158 | -1.682 | -0.397 | 0/1 | 1 |
| yolo11m / antmoving / R320 | safe_oracle | 1 | +3.176 | -1.491 | +0.000 | 0/1 | 0 |
| yolo11m / antmoving / R320 | tent_n64 | 1 | +3.814 | -0.364 | +0.183 | 0/1 | 0 |
| yolo11m / antmoving / R320 | sar_n64 | 1 | +4.077 | -1.336 | -0.066 | 0/1 | 0 |
| yolo11m / antmoving / R320 | mixnorm_allbn_a025 | 1 | -8.380 | -20.125 | -26.601 | 1/1 | 1 |
| yolo11m / antmoving / R320 | adabn_allbn_a100 | 1 | -71.490 | -67.438 | -80.601 | 1/1 | 1 |
| yolo11m / antmoving / R320 | mid2_bn_a025 | 1 | -0.135 | +0.003 | -0.253 | 1/1 | 0 |
| yolo11m / antmoving / R320 | late2_bn_a025 | 1 | -0.078 | -0.057 | -0.289 | 1/1 | 0 |
| yolo11n / antmoving / R160 | tent_n64 | 1 | +6.598 | -0.597 | +2.222 | 0/1 | 0 |
| yolo11n / antmoving / R160 | sar_n64 | 1 | +7.462 | -1.522 | +0.946 | 0/1 | 1 |
| yolo11n / antmoving / R160 | mixnorm_allbn_a025 | 1 | +6.283 | -8.401 | -6.567 | 0/1 | 1 |
| yolo11n / antmoving / R160 | adabn_allbn_a100 | 1 | -50.136 | -57.271 | -63.853 | 1/1 | 1 |
| yolo11n / antmoving / R160 | mid2_bn_a025 | 1 | -0.051 | -0.148 | -0.549 | 1/1 | 0 |
| yolo11n / antmoving / R160 | late2_bn_a025 | 1 | +0.000 | +0.000 | +0.000 | 0/1 | 0 |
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
