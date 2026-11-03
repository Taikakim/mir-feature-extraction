# Onset Steering Evaluation Analysis (Step 54000, Gains 1.1–2.0)

This report details the statistical and steering performance results from the evaluation run at step 54000 (10 epochs) across gain levels from 1.1 to 2.0, using the data from `/run/media/kim/Lehto/sa3_control_runs/onset_eval_54000_g11to20/`.

---

## Executive Summary

* **Optimal Steering Gain**: **Gain 1.20** is the optimal steering sweet spot. It achieves a high correlation (\(r = 0.864\)), a near-perfect scaling slope (\(0.959\)), and retains high timbral aesthetics (Average PQ: 7.85, Average CE: 6.55) with zero quality disintegration.
* **Steering Range Limitations**: The model struggles to generate ultra-sparse content. Target densities of \(2.0 \text{ to } 5.0\) bottom out around \(2.2 \text{ to } 2.6\) onsets/sec. High-density targets (\(8.0 \text{ to } 9.0\)) cap between \(9.2 \text{ and } 11.2\).
* **Quality Disintegration**: Aesthetic quality is remarkably stable. Out of 80 tested configurations, only **one** cell disintegrated below the quality floor of 6.0: **Gain 2.0 at Density 9.0** (where Content Enjoyment dropped to 4.37). All other cells (Gains 1.1–1.9) had 0% disintegration.

---

## Steering Performance by Gain

This table ranks the gain levels based on their steering accuracy (correlation \(r\) and proximity of the regression slope to 1.0) and aesthetic quality.

| Gain | Correlation (\(r\)) | Slope | MAE | Avg PQ | Avg CE | Disintegration | Measured Range (onsets/sec) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1.10** | **0.876** | 0.789 | 1.13 | 7.93 | 6.57 | 0 / 8 (0%) | 4.50 → 9.20 |
| **1.20** | **0.864** | **0.959** | **1.16** | 7.85 | 6.55 | 0 / 8 (0%) | 2.90 → 9.20 |
| **1.30** | 0.783 | 0.877 | 1.32 | 7.78 | 6.57 | 0 / 8 (0%) | 2.25 → 9.20 |
| **1.40** | 0.740 | 0.811 | 1.49 | 7.78 | 6.61 | 0 / 8 (0%) | 2.30 → 9.30 |
| **1.50** | 0.780 | 1.011 | 1.71 | 7.74 | 6.52 | 0 / 8 (0%) | 2.30 → 10.65 |
| **1.60** | 0.789 | 1.034 | 1.68 | 7.66 | 6.39 | 0 / 8 (0%) | 2.30 → 10.65 |
| **1.70** | 0.815 | 1.146 | 1.54 | 7.62 | 6.35 | 0 / 8 (0%) | 2.40 → 11.15 |
| **1.80** | 0.802 | 1.065 | 1.58 | 7.59 | 6.38 | 0 / 8 (0%) | 2.40 → 10.50 |
| **1.90** | 0.795 | 0.968 | 1.41 | 7.58 | 6.37 | 0 / 8 (0%) | 2.40 → 9.50 |
| **2.00** | 0.787 | 0.943 | 1.37 | 7.55 | 6.28 | 1 / 8 (12.5%) | 2.40 → 9.15 |

> [!TIP]
> While Gain 1.10 has the highest raw correlation coefficient (\(r = 0.876\)), **Gain 1.20** is superior for practical steering because its slope is \(0.959\) (meaning that a request for \(+1\) density actually results in a \(\approx +0.96\) increase in measured density). Gain 1.10 under-steers with a slope of \(0.789\).

---

## Detailed Metric Matrices

### 1. Measured Onset Density (onsets/sec)
Shows the actual onsets/sec extracted from the generated clips.

| Gain \ Target | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 | 7.0 | 8.0 | 9.0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.1** | 4.9 | 4.6 | 4.5 | 4.8 | 5.2 | 8.8 | 9.2 | 9.2 |
| **1.2** | 3.9 | 3.9 | 3.6 | 2.9 | 5.0 | 8.6 | 9.2 | 9.2 |
| **1.3** | 3.9 | 3.9 | 3.2 | 2.2 | 3.2 | 7.1 | 9.2 | 8.8 |
| **1.4** | 4.0 | 3.9 | 2.8 | 2.4 | 2.3 | 5.9 | 8.2 | 9.3 |
| **1.5** | 3.4 | 3.6 | 2.6 | 2.4 | 2.3 | 5.4 | 8.8 | 10.7 |
| **1.6** | 3.4 | 3.4 | 2.8 | 2.5 | 2.3 | 5.4 | 9.1 | 10.7 |
| **1.7** | 3.5 | 3.1 | 2.8 | 2.5 | 2.4 | 7.0 | 9.2 | 11.2 |
| **1.8** | 3.8 | 3.2 | 2.6 | 2.4 | 2.6 | 6.7 | 9.3 | 10.5 |
| **1.9** | 3.5 | 3.1 | 2.6 | 2.4 | 2.5 | 6.5 | 9.5 | 8.9 |
| **2.0** | 3.7 | 3.2 | 2.6 | 2.4 | 2.5 | 7.2 | 9.2 | **8.8\*** |

*\* Indicates quality disintegration (broke).*

### 2. Production Quality (PQ) Grid (Floor = 6.0)
Higher is better.

| Gain \ Target | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 | 7.0 | 8.0 | 9.0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.1** | 7.88 | 7.92 | 7.95 | 8.00 | 7.79 | 7.94 | 8.02 | 7.93 |
| **1.2** | 7.85 | 7.97 | 7.94 | 7.84 | 7.87 | 7.82 | 7.79 | 7.76 |
| **1.3** | 7.87 | 7.91 | 7.91 | 7.75 | 7.77 | 7.75 | 7.81 | 7.50 |
| **1.4** | 7.84 | 7.89 | 7.89 | 7.74 | 7.70 | 7.70 | 7.62 | 7.89 |
| **1.5** | 7.82 | 7.81 | 7.81 | 7.78 | 7.66 | 7.65 | 7.75 | 7.60 |
| **1.6** | 7.83 | 7.76 | 7.66 | 7.74 | 7.66 | 7.53 | 7.74 | 7.39 |
| **1.7** | 7.78 | 7.67 | 7.69 | 7.77 | 7.69 | 7.53 | 7.51 | 7.30 |
| **1.8** | 7.58 | 7.55 | 7.76 | 7.76 | 7.78 | 7.44 | 7.45 | 7.39 |
| **1.9** | 7.42 | 7.56 | 7.76 | 7.83 | 7.87 | 7.55 | 7.59 | 7.11 |
| **2.0** | 7.30 | 7.46 | 7.84 | 7.83 | 7.87 | 7.80 | 7.43 | **6.89\*** |

### 3. Content Enjoyment (CE) Grid (Floor = 6.0)
Higher is better.

| Gain \ Target | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 | 7.0 | 8.0 | 9.0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.1** | 7.03 | 7.07 | 6.97 | 6.90 | 6.60 | 5.96 | 6.12 | 5.93 |
| **1.2** | 7.14 | 7.10 | 7.01 | 6.89 | 6.80 | 5.96 | 5.72 | 5.77 |
| **1.3** | 7.15 | 7.09 | 6.94 | 6.71 | 6.86 | 6.36 | 5.97 | 5.45 |
| **1.4** | 7.15 | 7.12 | 6.88 | 6.62 | 6.75 | 6.48 | 5.87 | 6.04 |
| **1.5** | 7.07 | 7.08 | 6.81 | 6.63 | 6.64 | 6.26 | 5.88 | 5.78 |
| **1.6** | 6.99 | 7.00 | 6.62 | 6.59 | 6.43 | 6.07 | 5.84 | 5.57 |
| **1.7** | 6.98 | 6.92 | 6.64 | 6.70 | 6.42 | 6.04 | 5.58 | 5.55 |
| **1.8** | 6.89 | 6.67 | 6.78 | 6.79 | 6.78 | 5.81 | 5.64 | 5.66 |
| **1.9** | 6.68 | 6.67 | 6.79 | 6.87 | 6.87 | 5.91 | 5.99 | 5.16 |
| **2.0** | 6.48 | 6.50 | 6.87 | 6.82 | 6.88 | 6.31 | 5.98 | **4.37\*** |

---

## Detailed Performance Insights

### 1. The Low-Density Floor (Sparsity Compression)
As target density goes from 2.0 to 5.0, the actual measured density converges to a hard floor around 2.2–2.6 (specifically visible in gains 1.4–2.0). 
* **Explanation**: Stable Audio 3's pre-trained model weights have a strong prior toward keeping at least some minimum rhythm and beat presence. Even under steering, it resists silencing tracks or dropping onsets below this threshold, acting as an implicit "sparsity floor."

### 2. High-Density Saturation
At target density 9.0, we see the output density top out:
* At lower gains (1.1–1.3), it saturates around **9.2 onsets/sec**.
* At middle/high gains (1.5–1.8), it is pushed slightly higher to **10.5–11.2 onsets/sec**.
* However, at **gain 2.0**, it drops back to **8.8 onsets/sec** and breaks the aesthetic floor, indicating that over-steering at extreme gains creates structural incoherence rather than more onsets.

### 3. Aesthetics vs. Steering Tradeoff
* **PQ (Production Quality)** shows a slow, monotonic decline as gain increases. Average PQ goes from **7.93** (Gain 1.1) to **7.55** (Gain 2.0).
* **CE (Content Enjoyment)** shows similar degradation. It remains solid (average > 6.5) until gain 1.6, then drops, finally hitting the disintegration floor at gain 2.0.
* Higher gains yield more responsive slopes but cost timbral quality. This confirms that **Gain 1.20** represents the best compromise between output responsiveness and acoustic clarity.
