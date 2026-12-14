# Training Guide

## Existing training
Open notebooks/CervicalCancer_Training.ipynb.

Adjust ROOT paths for your computer.
Select a compatible Python Jupyter kernel.

The notebook is a historical experiment log.
Do not execute all cells blindly.

## Training sequence
1. Dataset preparation.
2. Transformation zone classification.
3. CNN ensemble.
4. Segmentation.
5. IARC disease classification.
6. Multi-task learning.
7. Grad-CAM visualization.

## Proposed Phase 3
EXP23 - BUET dataset verification
EXP24 - Single-image baseline
EXP25 - Multimodal fusion
EXP26 - Adaptive attention
EXP27 - Clinical feature pretraining
EXP28 - IARC transfer learning
EXP29 - Hyperparameter optimization
EXP30 - Cross-validation and ablation
EXP31 - Independent evaluation
EXP32 - Application integration

Preserve previous checkpoints.
Use patient-level splits.
Do not optimize using the original test set.
