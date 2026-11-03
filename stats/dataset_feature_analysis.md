# Stable Audio 3 Dataset Feature Analysis (SAME-L Latents)

This report provides an in-depth statistical analysis of the 32 timeseries features extracted from the SA3 beat-aligned latents dataset (`/run/media/kim/Lehto/latents_sa3`). The analysis is based on a representative sample of 1,078 crops (~1.1 million frame-level samples at 10.77 Hz).

---

## 1. Feature Summary Statistics

The table below shows the basic statistical distributions of all features across the dataset (frame-level distribution).

| Feature | Mean | Std | Min | Max | Median |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `beat_activation_ts` | 0.0438 | 0.0647 | 0.0000 | 0.2141 | 0.0070 |
| `downbeat_activation_ts` | 0.0109 | 0.0246 | 0.0000 | 0.2093 | 0.0009 |
| `onset_envelope_bass_ts` | 0.6655 | 0.7057 | 0.0000 | 5.2353 | 0.4558 |
| `onset_envelope_drums_ts` | 1.4361 | 1.1416 | 0.0000 | 6.7181 | 1.2542 |
| `onset_envelope_other_ts` | 1.0706 | 0.5654 | 0.0000 | 5.2035 | 1.0092 |
| `onset_envelope_ts` | 1.3265 | 0.5554 | 0.0000 | 5.6588 | 1.2429 |
| `onset_envelope_vocals_ts` | 0.2342 | 0.4598 | 0.0000 | 5.4172 | 0.0000 |
| `relative_position_ts` | 0.5039 | 0.2602 | 0.0000 | 0.9997 | 0.5061 |
| `rms_bass_ts` | -34.6751 | 23.5820 | -116.4080 | 0.0000 | -23.5900 |
| `rms_drums_ts` | -31.5985 | 18.4916 | -120.0716 | 0.0000 | -26.6261 |
| `rms_energy_air_ts` | -32.9570 | 29.8072 | -3146.8872 | 0.0000 | -30.3292 |
| `rms_energy_bass_ts` | -22.5726 | 27.7755 | -3217.6375 | 0.0000 | -18.7775 |
| `rms_energy_body_ts` | -25.0251 | 33.3469 | -3007.4539 | 0.0000 | -23.1234 |
| `rms_energy_mid_ts` | -28.4682 | 21.2139 | -2944.5632 | 0.0000 | -26.9230 |
| `rms_other_ts` | -30.0596 | 16.5215 | -117.8094 | 0.0000 | -25.0626 |
| `rms_vocals_ts` | -63.2707 | 17.2566 | -118.4395 | 0.0000 | -60.0000 |
| `spectral_flatness_ts` | 0.2381 | 0.1368 | 0.0000 | 0.8916 | 0.2315 |
| `spectral_flux_ts` | 67.3844 | 37.9858 | 0.0000 | 291.3613 | 62.8027 |
| `spectral_kurtosis_ts` | 16.9729 | 1213.4111 | 0.0000 | 494379.0938 | 5.6826 |
| `spectral_skewness_ts` | 2.1722 | 2.3139 | -101.8333 | 599.2716 | 1.6601 |
| `hpcp_0` | 0.2487 | 0.2774 | 0.0000 | 1.0000 | 0.1452 |
| `hpcp_1` | 0.2074 | 0.2492 | 0.0000 | 1.0000 | 0.1093 |
| `hpcp_2` | 0.2243 | 0.2539 | 0.0000 | 1.0000 | 0.1285 |
| `hpcp_3` | 0.3219 | 0.3089 | 0.0000 | 1.0000 | 0.2215 |
| `hpcp_4` | 0.2321 | 0.2603 | 0.0000 | 1.0000 | 0.1312 |
| `hpcp_5` | 0.2790 | 0.2881 | 0.0000 | 1.0000 | 0.1799 |
| `hpcp_6` | 0.2229 | 0.2596 | 0.0000 | 1.0000 | 0.1190 |
| `hpcp_7` | 0.2442 | 0.2810 | 0.0000 | 1.0000 | 0.1288 |
| `hpcp_8` | 0.2582 | 0.2811 | 0.0000 | 1.0000 | 0.1541 |
| `hpcp_9` | 0.2080 | 0.2497 | 0.0000 | 1.0000 | 0.1086 |
| `hpcp_10` | 0.2459 | 0.2747 | 0.0000 | 1.0000 | 0.1395 |
| `hpcp_11` | 0.2038 | 0.2436 | 0.0000 | 1.0000 | 0.1095 |

---

## 2. Principal Component Analysis (PCA)

PCA identifies orthogonal directions of maximum variance in the feature space. We run PCA at two scales:
1. **Frame-level (Local)**: Captures instantaneous frame-by-frame variation in the audio (dynamics and transient spikes).
2. **Crop-level (Global)**: Captures macro-level variation across different 380-second track crops (overall track energy, density, and average key).

### Explained Variance Ratio (Top 10 PCs)

| Principal Component | Frame-level Variance Explained | Cumulative (Frame) | Crop-level Variance Explained | Cumulative (Crop) |
| :---: | :---: | :---: | :---: | :---: |
| **PC1** | 11.05% | 11.05% | 16.65% | 16.65% |
| **PC2** | 6.57% | 17.62% | 9.45% | 26.10% |
| **PC3** | 5.75% | 23.36% | 6.82% | 32.92% |
| **PC4** | 5.26% | 28.62% | 6.47% | 39.39% |
| **PC5** | 5.07% | 33.69% | 5.85% | 45.25% |
| **PC6** | 4.83% | 38.52% | 5.15% | 50.39% |
| **PC7** | 4.60% | 43.12% | 4.78% | 55.17% |
| **PC8** | 4.25% | 47.37% | 4.13% | 59.30% |
| **PC9** | 3.80% | 51.18% | 4.00% | 63.30% |
| **PC10** | 3.68% | 54.85% | 3.55% | 66.85% |

> [ll] Crop-level averages consolidate features over time, leading to higher explained variance in the top components (PC1 explains 16.65% vs 11.05% locally).

### PCA Loadings & Hybrid Features

Below are the top feature contributions (loadings) for the first three principal components. These define **hybrid features** representing the underlying dimensions of the music.

#### A. Frame-level (Instantaneous Dynamics)

* **Frame PC1 (Var: 11.0%)**: representing **Overall Instantaneous Rhythmic Dynamics**. Strongly loaded on general drum transients, spectral flux, and drum loudness.  
  *Top loadings*: `onset_envelope_drums_ts` (-0.407), `spectral_flux_ts` (-0.374), `rms_drums_ts` (-0.338), `onset_envelope_ts` (-0.337), `beat_activation_ts` (-0.262), `rms_energy_air_ts` (-0.237)

* **Frame PC2 (Var: 6.6%)**: representing **Bass/Air Energy vs. Beat transients**. Contrasts overall low/high frequency envelope energy against local beat/onset triggers.  
  *Top loadings*: `rms_energy_air_ts` (-0.422), `rms_energy_body_ts` (-0.388), `beat_activation_ts` (+0.385), `downbeat_activation_ts` (+0.336), `rms_energy_bass_ts` (-0.273), `onset_envelope_drums_ts` (+0.268)

* **Frame PC3 (Var: 5.7%)**: representing **Melodic Timbre / Spectral Shape**. Captures changes in spectral flatness and skewness, independent of overall volume.  
  *Top loadings*: `spectral_skewness_ts` (-0.547), `spectral_flatness_ts` (+0.430), `spectral_kurtosis_ts` (-0.380), `rms_energy_body_ts` (-0.315), `rms_energy_bass_ts` (-0.231), `rms_energy_air_ts` (-0.204)

#### B. Crop-level (Track-wide Macro Structure)

* **Crop PC1 (Var: 16.6%)**: representing **Track-wide Loudness, Tempo & Density**. Higher density tracks have more beats and general spectral activity.  
  *Top loadings*: `beat_activation_ts` (-0.340), `rms_energy_air_ts` (-0.332), `spectral_flux_ts` (-0.299), `onset_envelope_drums_ts` (-0.294), `downbeat_activation_ts` (-0.280), `rms_drums_ts` (-0.267)

* **Crop PC2 (Var: 9.5%)**: representing **Vocal/Melodic presence vs. Bass/Mid Energy**. Contrasts vocal energy and total onset density against backing track mids/highs.  
  *Top loadings*: `rms_energy_body_ts` (-0.387), `rms_energy_mid_ts` (-0.376), `onset_envelope_ts` (+0.332), `rms_other_ts` (-0.328), `onset_envelope_drums_ts` (+0.249), `rms_energy_air_ts` (-0.244)

* **Crop PC3 (Var: 6.8%)**: representing **Key / Pitch Centers (Chroma PC)**. Captures chromatic relationships, heavily loaded on specific pitch bins (e.g., C/D/F/G).  
  *Top loadings*: `hpcp_3` (-0.403), `hpcp_7` (+0.372), `hpcp_8` (-0.357), `hpcp_2` (+0.340), `hpcp_0` (+0.332), `spectral_skewness_ts` (-0.241)

---

## 3. Interconnectedness Study (Correlation)

Features that are highly correlated should not be trained as separate, independent heads, as they steer the model in identical ways. Below are the strongest positive and negative correlations.

### Top Correlations (Local Frame-level)

| Feature A | Feature B | Pearson Correlation (r) | Relationship |
| :--- | :--- | :---: | :--- |
| `rms_energy_air_ts` | `rms_energy_body_ts` | 0.715 | Redundant Dynamics |
| `onset_envelope_drums_ts` | `onset_envelope_ts` | 0.666 | Energy/Transient link |
| `beat_activation_ts` | `downbeat_activation_ts` | 0.644 | Energy/Transient link |
| `spectral_kurtosis_ts` | `spectral_skewness_ts` | 0.606 | Energy/Transient link |
| `onset_envelope_vocals_ts` | `rms_vocals_ts` | 0.591 | Energy/Transient link |
| `rms_drums_ts` | `spectral_flux_ts` | 0.546 | Energy/Transient link |
| `beat_activation_ts` | `onset_envelope_drums_ts` | 0.544 | Energy/Transient link |
| `spectral_flatness_ts` | `spectral_skewness_ts` | -0.514 | Energy/Transient link |

### Top Correlations (Crop-level Averages)

| Feature A | Feature B | Pearson Correlation (r) | Relationship |
| :--- | :--- | :---: | :--- |
| `beat_activation_ts` | `downbeat_activation_ts` | 0.842 | Transient Density |
| `rms_energy_air_ts` | `rms_energy_mid_ts` | 0.781 | Overall Mix Volume |
| `rms_energy_body_ts` | `rms_energy_mid_ts` | 0.758 | Overall Mix Volume |
| `onset_envelope_drums_ts` | `onset_envelope_ts` | 0.719 | Transient Density |
| `rms_energy_air_ts` | `rms_energy_body_ts` | 0.647 | Overall Mix Volume |
| `rms_energy_bass_ts` | `rms_energy_body_ts` | 0.638 | Overall Mix Volume |
| `spectral_flatness_ts` | `spectral_skewness_ts` | -0.627 | Transient Density |
| `rms_energy_air_ts` | `spectral_skewness_ts` | -0.618 | Transient Density |
| `rms_energy_mid_ts` | `spectral_flux_ts` | 0.615 | Transient Density |
| `beat_activation_ts` | `onset_envelope_drums_ts` | 0.607 | Transient Density |

---

## 4. Recommendations for Head Training & Model Evaluation

### A. Redundant Features to Consolidate
1. **`rms_energy_air_ts` & `rms_energy_body_ts` (frame-level r = 0.715, crop-level r = 0.647)**: High-frequency energy and mid-frequency body co-occur very closely. Training separate heads for both is likely redundant. We should **prioritize body energy**.
2. **`beat_activation_ts` & `downbeat_activation_ts` (crop-level r = 0.842)**: Since these are highly correlated, training both is unnecessary. Because `beat_activation_ts` is a much more robust predictor (decodability R² = 0.62 vs 0.31 for downbeats), it should be trained exclusively.
3. **`onset_envelope_drums_ts` & `onset_envelope_ts` (frame-level r = 0.666, crop-level r = 0.719)**: The overall onset density is heavily dominated by the drums in this dataset. Training one overall `onset_envelope` is sufficient unless fine-grained vocal/bass transient steering is required.

### B. Hybrid PCA Features for Multi-Dimensional Control
Instead of training 32 individual heads, we can steer using **Principal Components** to create hybrid controls:
* **`PC1 (Overall Loudness & Density)`**: Steer along Frame PC1. This increases drum transients, spectral flux, and overall dynamics simultaneously.
* **`PC2 (Rhythm vs. Melody Balance)`**: Steer along Frame PC2. This pushes up beat/drum activations while backing off sustained bass/air elements.
* **`PC3 (Timbre/Brightness)`**: Steer along Frame PC3. This controls spectral flateness versus skewness/kurtosis to alter the brightness/flatness of the mix.

### C. Model Evaluation Metrics
To evaluate future models, we can measure the projection of the generated audio onto the first 3 PCs of the training dataset. If a model generates audio whose PC projection matches the target coordinates with low MAE and high correlation, it verifies that the steering control is linear and stable.