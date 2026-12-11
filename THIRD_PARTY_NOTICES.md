# Third-party notices

Original TRACE-Mel code is licensed under [Apache-2.0](LICENSE), with attribution
in [NOTICE](NOTICE). The components below retain their upstream licenses; the
project license does not replace those terms or grant unrestricted commercial
use of the complete pipeline.

| Component | Attribution and source | License |
|---|---|---|
| CNN models and inference | Copyright (c) 2020 haqishen; [ADAE](https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution) | [MIT](LICENSES/ADAE-MIT.txt) |
| CNN normalization arithmetic | Copyright (c) 2017 Buslaev Alexander, Alexander Parinov, Vladimir Iglovikov; [Albumentations 0.4.6](https://github.com/albumentations-team/albumentations/tree/0.4.6) | [MIT](LICENSES/Albumentations-MIT.txt) |
| Segmentation feature wrapper and CRF | Copyright (c) Meta Platforms, Inc. and affiliates; Xudong Wang; [CutLER/MaskCut](https://github.com/facebookresearch/CutLER/tree/main/maskcut) | [CC BY-NC-SA 4.0](LICENSES/CutLER-CC-BY-NC-SA-4.0.txt) |
| Transformer code within the feature extractor | Copyright (c) Meta Platforms, Inc. and affiliates; Ross Wightman; [DINO](https://github.com/facebookresearch/dino), [timm](https://github.com/huggingface/pytorch-image-models) | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| TokenCut-derived segmentation helpers | Copyright (c) 2021 xshen; [TokenCut](https://github.com/YangtaoWANG95/TokenCut) | [MIT](LICENSES/TokenCut-MIT.txt) |
| CRF example lineage | Copyright (c) 2015 Lucas Beyer; [PyDenseCRF](https://github.com/lucasb-eyer/pydensecrf) | [MIT](LICENSES/PyDenseCRF-MIT.txt) |
| Nearest-neighbor search API | Copyright (c) 2020 PyMatting; [PyMatting](https://github.com/pymatting/pymatting) | [MIT](LICENSES/PyMatting-MIT.txt); external dependency |

The CutLER-derived code is in
`tracem/pipeline/components/segmentation/feat.py` and `crf.py`. TRACE-Mel
modifies checkpoint loading and feature-hook cleanup in the former, and makes
CRF parameters configurable in the latter. Its noncommercial and share-alike
terms remain applicable to those adaptations.

CNN adaptations enforce the complete image-only ensemble, expose scalar JSON
predictions and remove training/CAM paths. Dataset access, downloaded weights
and external Python packages remain subject to their respective terms.

The spectral graph assembly and eigensolver wrappers in `segmentation/spectral.py`
are a TRACE-Mel implementation of the published graph equations using PyMatting's
nearest-neighbor API and SciPy's sparse eigensolver. This release replaces the
previous helper implementation rather than vendoring Deep Spectral Methods code.
The scientific method is credited to Luke Melas-Kyriazi, Christian Rupprecht,
Iro Laina and Andrea Vedaldi, *Deep Spectral Methods: A Surprisingly Strong Baseline
for Unsupervised Semantic Segmentation and Localization*, CVPR 2022
([paper and project](https://github.com/lukemelas/deep-spectral-segmentation)).
PyMatting's MIT-licensed [KNN graph implementation](https://github.com/pymatting/pymatting/blob/master/pymatting/laplacian/knn_laplacian.py)
also documents RGB/spatial nearest-neighbor construction. A paper citation does
not substitute for a code license; no redistribution permission is inferred
from the Deep Spectral Methods repository.
