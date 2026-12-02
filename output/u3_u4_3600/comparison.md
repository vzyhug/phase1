# U3 vs U4 — QTDB, 3600 samples

Mean ± sample SD over the same 5012 test pairs. PRD uses mean-centered reference energy.

| Model | SSD | RMSE | MAD | PRD (%) | Cosine | SNR out (dB) | ΔSNR (dB) |
|---|---|---|---|---|---|---|---|
| U3 | 22.8917 ± 73.6645 | 0.0565 ± 0.0563 | 0.3221 ± 0.3620 | 28.3225 ± 15.1805 | 0.9509 ± 0.0620 | 12.0258 ± 4.1153 | 13.2207 ± 4.3321 |
| U4 | 22.4641 ± 80.6894 | 0.0547 ± 0.0570 | 0.3130 ± 0.3636 | 27.5127 ± 15.7681 | 0.9528 ± 0.0633 | 12.4139 ± 4.3797 | 13.6089 ± 4.3829 |
| TCDAE | 22.4925 ± 62.5105 | 0.0572 ± 0.0546 | 0.3286 ± 0.3499 | 28.2945 ± 12.6801 | 0.9565 ± 0.0506 | 11.7827 ± 3.6251 | 12.9776 ± 4.5064 |
| CBAM-Transformer | 21.9290 ± 60.3742 | 0.0567 ± 0.0537 | 0.3235 ± 0.3406 | 28.0016 ± 12.8544 | 0.9572 ± 0.0499 | 11.8918 ± 3.6520 | 13.0867 ± 4.4698 |

## U3–U4 by noise intensity

### SSD

| Model | 0.2-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.0 |
|---|---|---|---|---|
| U3 | 6.7621 ± 14.7085 | 11.1638 ± 23.7613 | 23.1523 ± 59.0902 | 45.1470 ± 121.4014 |
| U4 | 5.9021 ± 12.9903 | 9.9507 ± 20.7804 | 22.0432 ± 59.3819 | 46.4034 ± 136.6850 |

### RMSE

| Model | 0.2-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.0 |
|---|---|---|---|---|
| U3 | 0.0338 ± 0.0272 | 0.0437 ± 0.0345 | 0.0596 ± 0.0537 | 0.0819 ± 0.0764 |
| U4 | 0.0316 ± 0.0253 | 0.0413 ± 0.0325 | 0.0578 ± 0.0528 | 0.0811 ± 0.0795 |

### MAD

| Model | 0.2-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.0 |
|---|---|---|---|---|
| U3 | 0.1630 ± 0.1626 | 0.2326 ± 0.2323 | 0.3386 ± 0.3443 | 0.5055 ± 0.4798 |
| U4 | 0.1534 ± 0.1486 | 0.2187 ± 0.2113 | 0.3287 ± 0.3352 | 0.5016 ± 0.4990 |

### PRD

| Model | 0.2-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.0 |
|---|---|---|---|---|
| U3 | 17.7364 ± 6.4663 | 22.8863 ± 8.1997 | 29.8571 ± 12.7570 | 39.6489 ± 18.4598 |
| U4 | 16.7899 ± 6.6321 | 21.8415 ± 8.4434 | 29.0718 ± 13.2971 | 39.1206 ± 19.4043 |

### CosSim

| Model | 0.2-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.0 |
|---|---|---|---|---|
| U3 | 0.9827 ± 0.0150 | 0.9716 ± 0.0221 | 0.9492 ± 0.0502 | 0.9102 ± 0.0897 |
| U4 | 0.9842 ± 0.0161 | 0.9738 ± 0.0223 | 0.9515 ± 0.0509 | 0.9118 ± 0.0922 |

### SNR_out

| Model | 0.2-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.0 |
|---|---|---|---|---|
| U3 | 15.5891 ± 2.9759 | 13.3647 ± 2.9520 | 11.2152 ± 3.3338 | 8.9233 ± 3.7874 |
| U4 | 16.1411 ± 3.1809 | 13.8467 ± 3.1667 | 11.5432 ± 3.5694 | 9.1644 ± 4.0723 |

### DeltaSNR

| Model | 0.2-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.0 |
|---|---|---|---|---|
| U3 | 8.8428 ± 3.6297 | 12.8535 ± 3.3825 | 14.7093 ± 3.4572 | 15.4562 ± 3.7295 |
| U4 | 9.3948 ± 3.7259 | 13.3355 ± 3.5210 | 15.0374 ± 3.5566 | 15.6972 ± 3.9264 |

## Comparability

- U3 completed 100 epochs; best validation checkpoint: epoch 99.
- U4 best validation checkpoint: epoch 92; its completed training budget is not verified by the supplied best checkpoint.
- Train/validation/test fingerprints, normalization, optimizer, loss, EMA and diffusion settings match. Configured total epochs differ (100 vs 400).
- U3 removes bottleneck attention; all other embedded network blocks have identical source hashes.
- No statistical significance claim is made from these single-run averages.
- Existing paper results have not been replaced.

## Interpretation

- U4 has more favorable overall means on all seven metrics in this evaluated pair of runs.
- In the highest noise interval, U3 has lower SSD (45.1470 vs 46.4034); U4 retains more favorable means on the other six metrics.
- U3 uses 9,865,761 parameters vs 11,506,721 for U4, a 14.26% reduction.
- These results favor retaining U4 as the reported model and adding the matched 3600-point U3/U4 comparison as an attention ablation, with the training-budget qualification above.
- The 512-point ablation remains a separate experiment; its U3/U4 ordering does not determine the ordering at 3600 points.
