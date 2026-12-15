# CerviVision AI — Phase 3 Research Summary

## Project objective

Research prototype for cervical lesion classification
using colposcopy images and deep learning.

## Existing research pipeline

- Transformation-zone classification.
- Experimental cervical feature segmentation.
- Histopathology-derived binary lesion classification.
- BUET multimodal representation pretraining.
- Transfer learning to IARC.
- Grad-CAM visualization.
- Experimental input validation.
- Group-based cross-validation and ablation analysis.

## Completed experiments

- Cross-validation runs: 10
- Additional ablation runs: 15
- Total runs: 25
- Outer folds: 5
- Development evaluation groups: 100

## Leading research candidate

- Experiment: EXP49
- Configuration: BUET multimodal concat
- Mean accuracy: 75.00%
- Mean macro F1: 74.05%
- Mean AUROC: 83.07%

## Existing application

The application retains the previously packaged model.

Deployed experiment: EXP28

Application runtime smoke test passed:
True

Start the existing application on Windows using:

    start_research_application.bat

Local address:

    http://127.0.0.1:8001

## Research limitations

- All current model selection is exploratory.
- Independent evaluation of the selected candidate
  has not been completed.
- Patient independence has not been fully verified.
- BUET provisional grades are not established
  histopathology diagnoses.
- Upstream pretraining comparisons do not isolate
  every individual component.
- Segmentation performance is insufficient for
  reliable lesion localization.
- Grad-CAM is not a validated lesion segmentation map.
- Model scores are not established clinical probabilities.
- The application is a research prototype and is
  not intended for clinical diagnosis.

## Data handling

Do not distribute medical images, annotations,
checkpoints or patient-related information without
appropriate authorization.

Review notebook outputs before publishing them.

## Next research phase

- Multi-scale feature fusion.
- Supervised contrastive learning.
- Multimodal teacher-student distillation.
- Image enhancement experiments.
- Uncertainty-aware prediction.
- Matched cross-validation.
- Independent evaluation when available.

Novelty experiments have not started.
