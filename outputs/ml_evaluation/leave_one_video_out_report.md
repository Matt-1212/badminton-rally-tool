# Leave-One-Video-Out Evaluation Report

**Task:** point_break
**Extractor:** fallback_frame_cnn
**Videos:** 7Q5JTy88JfQ, 9WVwZSzixh0, W5zeHpBLEc8, XVi5mtZYxE4, rqkSe50BloE, s4Gi0ypUobY, smoke_test, z51tRZP-1eQ
**Generated:** 2026-05-21T02:45:52.794067

## ⚠ Warning

LOVO with only 2 videos has high variance. Each fold trains on 1 video and tests on 1 video. Metrics reflect single-video generalization, not population-level performance. Annotate 5+ videos for reliable estimates.

## Average Metrics (across all folds)

| Metric | Value |
|--------|-------|
| Accuracy | 0.8491 |
| F1 (weighted) | 0.8516 |
| ROC-AUC | nan |
| Precision (weighted) | 0.9058 |
| Recall (weighted) | 0.8491 |

## Per-Fold Results

| Held-Out Video | Train Windows | Val Windows | Accuracy | F1 | ROC-AUC |
|----------------|--------------|-------------|----------|----|---------|
| 7Q5JTy88JfQ | 45719 | 6536 | 0.7899 | 0.7501 | 0.9839 |
| 9WVwZSzixh0 | 42118 | 10137 | 0.9604 | 0.9798 | nan |
| W5zeHpBLEc8 | 45831 | 6424 | 0.9538 | 0.9540 | 0.9918 |
| XVi5mtZYxE4 | 43515 | 8740 | 0.7000 | 0.8235 | nan |
| rqkSe50BloE | 46773 | 5482 | 0.8721 | 0.8622 | 0.9566 |
| s4Gi0ypUobY | 46181 | 6074 | 0.6992 | 0.5792 | 0.7127 |
| smoke_test | 52198 | 57 | 0.8947 | 0.9444 | nan |
| z51tRZP-1eQ | 43450 | 8805 | 0.9227 | 0.9195 | 0.9820 |

## Interpretation

- Accuracy/F1/ROC-AUC above 0.70 with 2 videos is promising but not conclusive.
- If metrics vary greatly between folds, the model is sensitive to video-specific features.
- Use the production model (outputs/ml_runs/) for GUI predictions.
- Annotate more videos and re-run to track improvement.

## Is This Model Useful for Annotation Assistance?

- **Yes** if avg F1 ≥ 0.60: predictions can reduce manual labeling effort.
- **Marginal** if avg F1 0.45–0.60: review all predictions carefully.
- **No** if avg F1 < 0.45: annotate more data before using for assistance.