# Assam–Kosi Input Distribution Comparison

## 1. Objective
To compare the input distributions of the Assam training dataset and Kosi evaluation dataset, and identify distribution differences that may affect direct cross-location model transfer.

## 2. Raw input distribution comparison

Kosi values below are reconstructed by reversing the frozen Assam normalization statistics. They are not newly downloaded or independently measured observations.

| Modality | Dataset | Count | Minimum | Maximum | Mean | Std. deviation |
|---|---|---:|---:|---:|---:|---:|
| SAR | Assam training | 90000 | -27.815 | -2.849 | -14.980 | 5.194 |
| SAR | Kosi evaluation | 108900 | -22.421 | 5.461 | -8.137 | 1.696 |
| DEM | Assam training | 300 | 54.782 | 91.703 | 70.404 | 7.129 |
| DEM | Kosi evaluation | 108900 | 43.000 | 63.000 | 51.966 | 2.327 |
| Rainfall | Assam training | 900000 | 0.024 | 146.663 | 13.394 | 13.204 |
| Rainfall | Kosi evaluation | 1089000 | 0.000 | 50.422 | 4.964 | 13.203 |

## 3. Kosi values after frozen Assam normalization

The following values describe the existing normalized Kosi inputs. They are compared against the frozen normalization reference used by the model.

| Modality | Frozen mean | Frozen std. | Kosi normalized mean | Kosi normalized std. | Kosi normalized min | Kosi normalized max |
|---|---:|---:|---:|---:|---:|---:|
| SAR | -14.437 | 4.918 | 1.281 | 0.345 | -1.623 | 4.046 |
| DEM | 70.404 | 7.129 | -2.586 | 0.326 | -3.844 | -1.039 |
| Rainfall | 11.526 | 7.851 | -0.836 | 1.682 | -1.468 | 4.954 |

## 4. Main observations

- **SAR:** Kosi has a less negative raw mean and a substantially smaller standard deviation than the Assam training data. After frozen normalization, the Kosi mean is positive.
- **DEM:** Kosi elevation values have a lower mean and narrower range than the Assam training data. After frozen normalization, the Kosi mean is substantially negative.
- **Rainfall:** Kosi has a lower reconstructed mean than Assam. Its reconstructed median is zero, and several source raster bands were found to contain only zeros.
- These differences indicate input distribution shifts between the training and evaluation locations. They do not, by themselves, prove the cause of prediction errors.

## 5. Data and methodology limitations

1. The frozen checkpoint and its normalization statistics were not modified.
2. Kosi inputs were already normalized. No second normalization was applied during this comparison.
3. Kosi raw values were provisionally reconstructed by reversing the frozen normalization statistics.
4. Kosi rainfall source provenance and the dates represented by each raster band have not yet been independently verified. The Stage 7 documentation mentions CHIRPS, but the actual export process and band-date metadata were not confirmed.
5. Zero-valued rainfall bands are present in the stored source raster. They have not been assumed to represent verified dry days.
6. Distribution differences are descriptive evidence. They do not establish causation or independently validate flood predictions.

## 6. Conclusion

The comparison identifies noticeable differences in SAR, DEM and rainfall distributions between Assam training data and Kosi evaluation data. The largest clear shifts are the higher frozen-normalized SAR mean and lower frozen-normalized DEM mean for Kosi. Rainfall interpretation remains provisional because source-band dates and provenance are unverified. These findings should be considered when interpreting the frozen model's cross-location predictions.
