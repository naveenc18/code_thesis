# Authors

## Author

**Naveen Chandraiah**

Master's Thesis — A Comparative Study of Deep Learning Approaches for
Landmark Detection and Multi-Class Disease Classification in
Gastroscopic Images, 2026
Contact: naveen.chandraiah@stud-mail.uni-wuerzburg.de / naveennavi077@gmail.com

## Thesis Supervision

Submitted to the examination board as part of the requirements for the degree of
Master of Science in Computer Science.

## Acknowledgements

- Training infrastructure built on [timm (PyTorch Image Models)](https://github.com/huggingface/pytorch-image-models) by Ross Wightman et al.
- Backbone pretrained weights: GastroNet-5M (DINOv1) and UpperGI-400k,
  provided as part of the thesis research framework.
- Dataset: Combined EGD dataset assembled from publicly available endoscopy
  image sources as described in the thesis.

## Third-Party Code (Adapted)

The following open-source repositories were adapted for this thesis:

- **Training pipeline**: Based on
  [esophagitis-detector](https://github.com/tofriede/esophagitis-detector)
  by Tobias Friedetzki. Extensions added for this thesis: multi-seed training
  and confidence-interval aggregation, two-stage cascading pipeline with oracle
  evaluation, and additional loss function experiments (Focal Loss, label
  smoothing cross-entropy).

- **Data aggregation and harmonization**: Based on
  [endoscopy-data-aggregator](https://github.com/tofriede/endoscopy-data-aggregator)
  by Tobias Friedetzki. Extension added for this thesis: GastroHUN dataset
  preparator (`src/preparators/gastrohun.py`).
