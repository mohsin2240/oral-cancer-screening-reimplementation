| Comparison                             | Metric   |   Difference | 95% CI        | Excludes 0   |
|:---------------------------------------|:---------|-------------:|:--------------|:-------------|
| Geometric vs no augmentation (BCE)     | GM       |         1.67 | [-2.3, 5.5]   | no           |
| Geometric vs no augmentation (BCE)     | AUROC    |         1.79 | [-2.3, 5.6]   | no           |
| NIQE weighting vs baseline             | GM       |        -0.23 | [-5.4, 4.5]   | no           |
| NIQE weighting vs baseline             | AUROC    |        -2.44 | [-6.7, 1.5]   | no           |
| CLIP-IQA weighting vs baseline         | GM       |        -1.06 | [-4.4, 1.9]   | no           |
| CLIP-IQA weighting vs baseline         | AUROC    |        -0.57 | [-2.4, 1.2]   | no           |
| Undersampling vs baseline              | GM       |         9.63 | [4.3, 14.8]   | yes          |
| Undersampling vs baseline              | AUROC    |         5.16 | [1.1, 9.1]    | yes          |
| Weighted CE vs baseline                | GM       |         0.4  | [-2.2, 3.1]   | no           |
| Weighted CE vs baseline                | AUROC    |         1.71 | [0.2, 3.4]    | yes          |
| Balanced Mix-up 0.1 vs baseline        | GM       |       -12.62 | [-18.7, -6.3] | yes          |
| Balanced Mix-up 0.1 vs baseline        | AUROC    |         2.18 | [-1.4, 5.4]   | no           |
| Undersampling vs weighted CE           | GM       |         9.24 | [3.9, 14.2]   | yes          |
| Undersampling vs weighted CE           | AUROC    |         3.45 | [-0.3, 7.3]   | no           |
| KD Swin-B b=1.0 vs recipe              | GM       |         8.16 | [2.6, 13.9]   | yes          |
| KD Swin-B b=1.0 vs recipe              | AUROC    |         2.38 | [-2.1, 6.7]   | no           |
| KD Swin-B b=0.5 vs recipe              | GM       |         7.68 | [2.9, 12.0]   | yes          |
| KD Swin-B b=0.5 vs recipe              | AUROC    |         5.01 | [2.0, 8.0]    | yes          |
| KD ViT-B/16 b=1.0 vs recipe            | GM       |         6.98 | [1.8, 11.8]   | yes          |
| KD ViT-B/16 b=1.0 vs recipe            | AUROC    |         3.39 | [-0.3, 7.2]   | no           |
| Recipe AUROC on held-in Mendeley test  | AUROC    |        87.55 | [78.7, 94.8]  |              |
| Recipe AUROC on held-out Kaggle source | AUROC    |        62.03 | [53.2, 70.8]  |              |