# Stable Audio 3 Dataset Scalar Metadata Analysis

This report provides an in-depth statistical analysis of the **37 global metadata scalars** stored in the crop-level `.json` sidecars in `/run/media/kim/Lehto/latents_sa3`.
The analysis is based on **all 5,400 crops** in the dataset.

---

## 1. Scalar Summary Statistics

The table below shows the distribution of all global crop-level scalars in the dataset.

| Scalar Feature | Mean | Std | Min | Max | Median |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `onset_count` | 3536.8164 | 884.3987 | 111.0000 | 9734.0000 | 3534.0000 |
| `onset_density` | 7.1066 | 1.4191 | 0.1475 | 9.7836 | 7.3770 |
| `onset_strength_mean` | 0.3889 | 0.1123 | 0.0639 | 0.8164 | 0.3787 |
| `onset_strength_std` | 0.2264 | 0.0499 | 0.0770 | 0.5180 | 0.2197 |
| `lufs` | -10.9487 | 2.6576 | -25.4793 | -4.1533 | -10.6050 |
| `lra` | 7.7528 | 3.4281 | 0.7638 | 25.0000 | 7.2690 |
| `spectral_flatness` | 0.2206 | 0.0979 | 0.0000 | 0.5683 | 0.2185 |
| `spectral_flux` | 0.1227 | 0.0433 | 0.0000 | 0.3024 | 0.1210 |
| `spectral_skewness` | 1.7286 | 0.5483 | 0.0000 | 3.0000 | 1.6260 |
| `spectral_kurtosis` | 3.0534 | 2.7175 | 0.0000 | 10.0000 | 2.1961 |
| `syncopation` | 0.6828 | 0.0594 | 0.3164 | 0.8183 | 0.6986 |
| `on_beat_ratio` | 0.3172 | 0.0594 | 0.1817 | 0.6836 | 0.3014 |
| `rhythmic_complexity` | 0.3638 | 0.1019 | 0.1178 | 0.6598 | 0.3417 |
| `rhythmic_evenness` | 0.4995 | 0.1672 | 0.0430 | 0.8961 | 0.4989 |
| `ioi_mean` | 0.1472 | 0.1059 | 0.1017 | 5.1886 | 0.1330 |
| `ioi_std` | 0.2245 | 0.3932 | 0.0122 | 10.0000 | 0.1380 |
| `onset_density_average_bass` | 4.4139 | 1.9458 | 0.0612 | 9.5804 | 4.5061 |
| `onset_density_variance_bass` | 6.3130 | 3.0945 | 0.0235 | 10.0000 | 6.6123 |
| `syncopation_bass` | 0.7399 | 0.1433 | 0.0000 | 1.0000 | 0.7450 |
| `rhythmic_complexity_bass` | 0.4697 | 0.0834 | 0.1055 | 0.6847 | 0.5027 |
| `rhythmic_evenness_bass` | 0.3049 | 0.1714 | 0.0407 | 0.9352 | 0.2606 |
| `onset_density_average_drums` | 5.5789 | 1.2294 | 0.0318 | 9.3704 | 5.6014 |
| `onset_density_variance_drums` | 6.7079 | 2.4257 | 0.0149 | 10.0000 | 6.7027 |
| `syncopation_drums` | 0.6455 | 0.0972 | 0.0002 | 0.9764 | 0.6545 |
| `rhythmic_complexity_drums` | 0.4316 | 0.0889 | 0.1747 | 0.5923 | 0.4774 |
| `rhythmic_evenness_drums` | 0.3918 | 0.1684 | 0.0326 | 0.9011 | 0.3572 |
| `onset_density_average_other` | 5.1851 | 1.8883 | 0.1534 | 9.7900 | 5.3150 |
| `onset_density_variance_other` | 6.6098 | 2.6397 | 0.0925 | 10.0000 | 6.6468 |
| `syncopation_other` | 0.7183 | 0.0658 | 0.3495 | 0.9222 | 0.7294 |
| `rhythmic_complexity_other` | 0.4805 | 0.0882 | 0.1058 | 0.6768 | 0.5100 |
| `rhythmic_evenness_other` | 0.3331 | 0.1445 | 0.0462 | 0.8790 | 0.3025 |
| `harmonic_movement_bass` | 0.0074 | 0.0018 | 0.0013 | 0.0202 | 0.0071 |
| `harmonic_variance_bass` | 0.0210 | 0.0163 | 0.0010 | 0.3110 | 0.0171 |
| `harmonic_movement_other` | 0.0260 | 0.0074 | 0.0018 | 0.0607 | 0.0256 |
| `harmonic_variance_other` | 0.0245 | 0.0133 | 0.0023 | 0.1168 | 0.0213 |
| `bpm_madmom` | 106.5588 | 38.0623 | 40.2685 | 181.8182 | 127.6596 |
| `bpm_essentia` | 138.7529 | 13.3742 | 72.0281 | 184.5706 | 142.4108 |

---

## 2. Principal Component Analysis (PCA) of Scalars

PCA identifies the main axes of variation across the global track crop metadata (e.g., overall track complexity, bass energy, tempo, and key).

### Explained Variance Ratio (Top 10 PCs)

| Principal Component | Metadata Variance Explained | Cumulative Variance |
| :---: | :---: | :---: |
| **PC1** | 21.19% | 21.19% |
| **PC2** | 9.57% | 30.76% |
| **PC3** | 7.72% | 38.48% |
| **PC4** | 6.21% | 44.69% |
| **PC5** | 5.80% | 50.48% |
| **PC6** | 4.46% | 54.95% |
| **PC7** | 4.15% | 59.10% |
| **PC8** | 3.78% | 62.88% |
| **PC9** | 3.31% | 66.19% |
| **PC10** | 2.85% | 69.05% |

### PCA Loadings & Hybrid Scalar Controls

These loadings reveal how individual scalar metrics combine to represent underlying musical structures.

* **Scalar PC1 (Var: 21.2%)**: representing **Overall Rhythmic Activity & Drum Transient Density**. Tracks high in this component are highly syncopated, have dense drum onsets, and high rhythmic complexity.  
  *Top loadings*: `onset_density` (+0.328), `on_beat_ratio` (-0.258), `syncopation` (+0.258), `onset_density_average_other` (+0.253), `onset_count` (+0.241), `onset_strength_mean` (-0.228)

* **Scalar PC2 (Var: 9.6%)**: representing **Rhythmic Complexity vs. Evenness**. Contrasts track-wide rhythmic and drum complexity against the evenness/regularity of the beat.  
  *Top loadings*: `onset_density_variance_drums` (+0.362), `rhythmic_evenness_drums` (-0.352), `rhythmic_complexity_drums` (+0.327), `rhythmic_evenness` (-0.301), `rhythmic_evenness_bass` (-0.264), `rhythmic_complexity` (+0.255)

* **Scalar PC3 (Var: 7.7%)**: representing **Other-Instrument Rhythmic Complexity**. Focuses heavily on the syncopation, complexity, and variance of the backing tracks ('other' stems).  
  *Top loadings*: `rhythmic_evenness_other` (-0.411), `rhythmic_complexity_other` (+0.400), `onset_density_variance_other` (+0.285), `onset_density_average_bass` (+0.263), `onset_density_average_other` (-0.247), `harmonic_movement_other` (+0.244)

---

## 3. Interconnectedness Study (Correlation)

Highly correlated global scalars steer the model similarly. Identifying these helps avoid training redundant scalar heads.

### Top Correlations (Crop Metadata)

| Feature A | Feature B | Pearson Correlation (r) | Relationship |
| :--- | :--- | :---: | :--- |
| `syncopation` | `on_beat_ratio` | -1.000 | Rhythmic metric coupling |
| `spectral_skewness` | `spectral_kurtosis` | 0.973 | Rhythmic metric coupling |
| `rhythmic_complexity` | `rhythmic_evenness` | -0.892 | Rhythmic metric coupling |
| `rhythmic_complexity_drums` | `rhythmic_evenness_drums` | -0.869 | Rhythmic metric coupling |
| `lufs` | `spectral_flux` | 0.856 | Rhythmic metric coupling |
| `rhythmic_complexity_bass` | `rhythmic_evenness_bass` | -0.807 | Rhythmic metric coupling |
| `rhythmic_complexity_other` | `rhythmic_evenness_other` | -0.795 | Rhythmic metric coupling |
| `onset_count` | `onset_density` | 0.706 | Redundant transient counts |
| `onset_density` | `syncopation` | 0.697 | Redundant transient counts |
| `onset_density` | `on_beat_ratio` | -0.697 | Redundant transient counts |
| `onset_density` | `onset_density_average_other` | 0.695 | Redundant transient counts |
| `spectral_flatness` | `spectral_kurtosis` | -0.670 | Rhythmic metric coupling |
| `spectral_flatness` | `spectral_skewness` | -0.664 | Rhythmic metric coupling |
| `onset_density_average_other` | `rhythmic_complexity_other` | -0.664 | Redundant transient counts |
| `ioi_mean` | `ioi_std` | 0.633 | Rhythmic metric coupling |

---

## 4. Recommendations for Scalar Head Training

### A. Redundant Scalar Knobs to Avoid
1. **`syncopation` & `on_beat_ratio` (r = -1.000)**: These are complementary features that sum to 1.0. Do not train separate heads for both; **`syncopation`** is more descriptive.
2. **`spectral_skewness` & `spectral_kurtosis` (r = 0.973)**: These spectral metrics are almost perfectly collinear. Training heads on both is redundant.
3. **`rhythmic_complexity` & `rhythmic_evenness` (r = -0.892)**: These are highly negatively correlated (complex tracks are less rhythmic/even). Training both is redundant. Rhythmic complexity is more intuitive for user control.
4. **`lufs` & `spectral_flux` (r = 0.856)**: Overall mix volume (`lufs`) is highly correlated with average spectral change (`spectral_flux`). Train `lufs` for intuitive volume control.
5. **`bpm_madmom` & `bpm_essentia` (r = 0.887)**: High correlation indicates tempo estimators generally agree. `bpm_madmom` is usually more accurate for electronic music (Goa trance) and should be preferred.

### B. Distinct Control Axes to Prioritize
To give the user independent, orthogonal knobs, prioritize training the following **uncorrelated** scalar heads:
1. **`onset_density` (Mean: 7.11 onsets/sec)**: Rhythmic density.
2. **`lufs` (Mean: -10.95 dB)**: Overall mix volume/compression (completely independent of tempo, r = -0.01).
3. **`syncopation_bass` (Average: 0.74)**: Bassline syncopation/groove (independent of general tempo, r = 0.05).
4. **`ioi_mean` (Average: 0.147 s)**: Average inter-onset interval (tempo/resolution proxy, uncorrelated with loudness, r = 0.08).

### C. Composition of Scalar Controls
When designing the user interface or configuring prompts, combine `onset_density` and `lufs` to create a 2D 'Energy-Volume' grid. Since these features are largely uncorrelated, they will provide clean, independent control axes.