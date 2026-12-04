# Stage 5 – Modality Contribution, Fusion Ablation and Research Analysis

## 1. Objective

The objective of Stage 5 is to evaluate how different input modalities contribute to the performance of the multimodal flood prediction model. The analysis compares single-modality, two-modality and full-model configurations using Dice scores. It also examines different feature-fusion methods, evaluates the model under missing and noisy input conditions, and compares the proposed methodology with existing flood-related research.

## 2. Modality Comparison

The modality comparison was carried out using the reported Dice scores of the individual modalities, their combinations and the full three-modality model.

| Model Configuration | Dice Score |
|---|---:|
| SAR-only | 0.8785 |
| DEM-only | 0.8749 |
| Rainfall-only | 0.8847 |
| SAR + DEM | 0.8788 |
| SAR + Rainfall | 0.8776 |
| DEM + Rainfall | 0.8755 |
| Full Model (SAR + DEM + Rainfall) | 0.8762 |
| Random Forest Baseline | 0.8230 |

Among the individual modalities, rainfall achieved the highest Dice score of 0.8847, followed by SAR at 0.8785 and DEM at 0.8749. Among the two-modality configurations, SAR + DEM achieved the highest score of 0.8788.

The full three-modality model achieved a Dice score of 0.8762. It did not outperform the rainfall-only model or the best two-modality combination. The Random Forest baseline recorded a lower Dice score of 0.8230 than the evaluated neural network configurations.

These results show that using more input modalities does not automatically improve model performance. The contribution of each modality depends on the information it provides and how effectively the model combines that information.

## 3. Contribution of Individual Modalities

### 3.1 SAR Contribution

The SAR-only model achieved a Dice score of 0.8785. The full model achieved 0.8762, while the DEM + Rainfall configuration achieved 0.8755.

The increase from 0.8755 to 0.8762 indicates that adding SAR resulted in a slight improvement in this comparison. The missing-modality experiment, discussed later, also showed a noticeable reduction in performance when SAR was removed. This suggests that SAR provides useful spatial information in the current synthetic dataset.

### 3.2 Rainfall Contribution

The rainfall-only model achieved the highest Dice score among all the evaluated configurations, with a value of 0.8847. This indicates that rainfall provides a strong predictive signal in the current synthetic dataset.

However, this result does not establish that the daily temporal sequence itself is responsible for the performance. A separate comparison between daily rainfall sequences and aggregated rainfall values would be required to isolate the benefit of temporal information.

### 3.3 DEM Contribution

The DEM-only model achieved a Dice score of 0.8749. The SAR + DEM combination achieved 0.8788, while the full model achieved 0.8762.

These results indicate that terrain information contributes to the model, although its effect varies depending on the other input modalities.

## 4. Best Two-Modality Combination and Overall Analysis

Among the two-modality configurations, SAR + DEM achieved the highest Dice score of 0.8788. However, its improvement over SAR-only, which achieved 0.8785, was very small.

The full three-modality model did not achieve the highest Dice score in the comparison. Rainfall-only performed best, followed by SAR + DEM.

Overall, the results indicate that each modality contributes differently to flood-extent prediction. Combining all three inputs did not produce the best result in this evaluation. Since several scores are close to one another, repeated experiments and statistical analysis would be needed to determine whether the observed differences are consistent.

## 5. Fusion Ablation Analysis

The fusion ablation experiment compares four feature-fusion methods: frozen concatenation, trained concatenation, elementwise mean and gated fusion.

| Fusion Method | Dice Score |
|---|---:|
| Elementwise Mean | 0.8771 |
| Trained Concatenation | 0.8764 |
| Frozen Concatenation | 0.8762 |
| Gated Fusion | 0.8761 |

Based on the values reported in the interim presentation, elementwise mean achieved the highest Dice score of 0.8771. Trained concatenation achieved 0.8764, frozen concatenation achieved 0.8762 and gated fusion achieved 0.8761.

The difference between the highest and lowest scores is only 0.0010. This indicates that the four fusion methods produced very similar results in the reported experiment.

Although elementwise mean recorded the highest score, the small difference does not establish that it is significantly better than the other methods. Repeated experiments and statistical testing would be required to confirm a reliable advantage.

**Limitation:** The original fusion experiment scripts and evaluation logs were not available in the supplied project ZIP. Therefore, these values are treated as results reported in the interim presentation rather than independently verified experiment results.

## 6. Robustness Analysis

The robustness experiments evaluated the model under missing-modality and noisy-modality conditions. The experiments used the frozen Epoch 4 checkpoint and a fixed prediction threshold of 0.50. All conditions were evaluated on the 60-event synthetic 2025 test set without retraining or threshold adjustment.

The following results are mean event-level Dice scores calculated across the 60 test events. They are different from the pooled pixel-level Dice scores reported in the overall metrics file.

### 6.1 Missing-Modality Analysis

| Condition | Mean Event-Level Dice |
|---|---:|
| Full Model | 0.8655 |
| Without Rainfall (SAR + DEM) | 0.8696 |
| Without DEM (SAR + Rainfall) | 0.8569 |
| Without SAR (DEM + Rainfall) | 0.8296 |

The full model achieved a mean event-level Dice score of 0.8655. Removing rainfall resulted in a slight increase to 0.8696. Removing DEM reduced the score to 0.8569, while removing SAR resulted in a larger reduction to 0.8296.

Among the three missing-modality conditions, removing SAR caused the largest reduction in performance. This suggests that SAR provides an important contribution to the model under the current experimental setup. The slight increase after removing rainfall also indicates that including every modality does not necessarily improve the result.

### 6.2 Noisy-Modality Analysis

Gaussian noise was added independently to the SAR, DEM and rainfall inputs at standard-deviation levels of 0.25, 0.50 and 1.00 in normalized training-standard-deviation units.

| Noisy Modality | Noise Level | Mean Event-Level Dice |
|---|---:|---:|
| SAR | 0.25 | 0.8654 |
| SAR | 0.50 | 0.8664 |
| SAR | 1.00 | 0.8644 |
| DEM | 0.25 | 0.8665 |
| DEM | 0.50 | 0.8662 |
| DEM | 1.00 | 0.8650 |
| Rainfall | 0.25 | 0.8656 |
| Rainfall | 0.50 | 0.8652 |
| Rainfall | 1.00 | 0.8665 |

The mean event-level Dice scores remained close to the full-model score across the tested noise conditions. No consistent decrease in performance was observed as the noise level increased.

### 6.3 Interpretation

The missing-modality experiments indicate that the model is more sensitive to the removal of SAR than to the removal of rainfall or DEM. The noisy-modality experiments showed relatively small changes in the mean event-level Dice scores across the tested conditions.

These findings describe the model's behaviour under the specific synthetic evaluation setup. They should not be interpreted as proof of equivalent robustness when using real-world satellite, rainfall or terrain observations.

## 7. Literature Review and Research Comparison

### 7.1 Overview of Existing Research

The selected research papers cover different approaches to flood monitoring, flood-extent mapping, rainfall-based flood prediction, multimodal flood prediction and the use of machine learning with remote-sensing data.

**1. CCD-Conv1D: A Deep Learning Based Coherent Change Detection Technique to Monitor and Forecast Floods Using Sentinel-1 Images (2025)**

This study explores coherent change detection using Sentinel-1 SAR imagery, along with deep-learning-based analysis using Conv1D and a Naïve Forecast approach. It investigates changes in satellite imagery for flood monitoring and forecasting. The work highlights the usefulness of SAR-based change information for identifying and analysing flood-affected areas.

**2. Segmentation and Visualization of Flooded Areas Through Sentinel-1 Images and U-Net (2024)**

Pech-May et al. (2024) use Sentinel-1 SAR imagery and the Sen1Floods11 dataset with a U-Net architecture. Their work focuses on identifying and segmenting flooded regions from satellite images. It demonstrates the application of deep-learning segmentation techniques to flood mapping.

**3. Rainfall-Based Flood Prediction by Hybrid Deep Architecture with Entropy and Statistical Feature Set (Yogananda et al., 2025)**

This study proposes a hybrid deep-learning approach for rainfall-based flood prediction using entropy and statistical features. It provides a relevant example of using rainfall-related information and deep-learning methods to predict floods. Its focus differs from the proposed project, which combines rainfall sequences with SAR and terrain information for spatial flood-extent prediction.

**4. Quantitative Evaluation of Flood Extent Detection Using Attention U-Net (2025)**

Fakhri and Gkanatsios (2025) investigate the use of Attention U-Net for flood-extent detection using Sentinel-1 imagery. Their study evaluates the model using flood events in Australia and includes an unseen image frame and a separate flood event. The results highlight the importance of evaluating segmentation models beyond their initial test data.

**5. Global Flood Prediction: A Multimodal Machine Learning Approach (2023)**

Zeng and Bertsimas (2023) present a multimodal machine-learning approach for predicting flood risk over future one-to-five-year periods. Their method combines geographical information and historical disaster statistics using text-based and tabular data representations. Unlike satellite-based segmentation approaches, this study focuses on broader geographical flood-risk prediction rather than pixel-level flood-extent masks.

**6. Integrating Remote Sensing and Machine Learning for Flood Modelling: A Systematic Literature Review (2026)**

Manyaka et al. (2026) review research on the integration of remote sensing and machine learning for flood modelling. The review discusses the use of satellite data and machine-learning methods, including CNNs, Random Forest and SVM. It also identifies research challenges such as regional data gaps, uncertainty estimation and inconsistent benchmarking.

### 7.2 Comparison with the Proposed Methodology

The reviewed studies demonstrate the importance of satellite imagery, rainfall information, deep-learning segmentation, multimodal learning and machine-learning techniques in flood-related research.

However, their objectives and input configurations differ from the approach investigated in this project. Some studies focus on detecting existing flooded areas using SAR imagery, while others investigate rainfall-based flood prediction, broader flood-risk prediction or review existing modelling techniques.

The proposed project follows a spatial and temporal multimodal approach. It uses a CNN encoder for SAR data, a CNN encoder for DEM data and a GRU encoder for the pre-flood rainfall sequence. The encoded features are combined and passed to a U-Net-style decoder to generate a predicted flood-extent mask.

The main methodological difference is the integration of pre-flood SAR information, daily rainfall observations and terrain information within a single spatial prediction framework.

### 7.3 Research Gap

The selected studies provide useful foundations for SAR-based flood mapping, rainfall-based flood prediction, deep-learning segmentation and multimodal flood modelling. However, their objectives and input configurations differ from the approach investigated in this project.

This project explores the integration of spatial SAR information, terrain characteristics and a temporal rainfall sequence for future flood-extent prediction. It investigates how these different inputs can be combined within a common deep-learning framework to generate a predicted flood-extent mask.

The current implementation is evaluated using a synthetic dataset. Therefore, the results demonstrate the behaviour of the proposed framework under the designed experimental conditions and do not establish its effectiveness on real-world flood events.

Further evaluation using real satellite observations, measured rainfall data and reliable flood-reference maps would be required to assess its practical generalisation.

## 8. Limitations and Future Work

The experiments conducted in Stage 5 provide an initial analysis of modality contributions, feature-fusion methods and model robustness. However, some limitations need to be considered when interpreting the results.

- **Synthetic dataset:** The experiments use a synthetic flood dataset. The results should not be treated as evidence of performance on real-world flood events.
- **Small performance differences:** Several model configurations achieved similar Dice scores. Repeated experiments and statistical testing would be needed to establish whether these differences are meaningful.
- **Fusion experiment availability:** The original fusion experiment scripts and evaluation logs were not available in the supplied project ZIP. The reported fusion scores were therefore taken from the interim presentation.
- **Temporal rainfall contribution:** The current comparison does not independently establish the benefit of using daily rainfall sequences. A comparison with aggregated rainfall inputs would be required.
- **Real-world evaluation:** Further testing with real Sentinel-1 observations, measured rainfall data, terrain information and reliable flood-reference maps is necessary.

Future work could include testing the framework on real flood events, conducting repeated experiments with different random seeds, comparing alternative rainfall representations and evaluating the model on additional unseen locations.

## 9. Conclusion

Stage 5 examined the contribution of SAR, rainfall and DEM inputs to the proposed multimodal flood prediction framework. The modality comparison showed that rainfall-only achieved the highest reported Dice score of 0.8847, while SAR + DEM achieved the highest score among the two-modality configurations at 0.8788. The full model achieved a Dice score of 0.8762.

The fusion ablation results reported in the interim presentation showed only small differences between the four fusion methods. The robustness experiments indicated that removing SAR caused the largest reduction in mean event-level Dice, while the tested noise conditions produced relatively small changes in performance.

Overall, the analysis provides a clearer understanding of how the different input modalities and fusion methods behave within the current experimental setup. Since the evaluation is based on synthetic data, further testing with real-world flood observations is necessary before drawing conclusions about practical performance.