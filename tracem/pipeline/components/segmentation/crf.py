# Copyright (c) Meta Platforms, Inc. and affiliates.
# modfied by Xudong Wang based on https://github.com/lucasb-eyer/pydensecrf/blob/master/pydensecrf/tests/test_dcrf.py and third_party/TokenCut
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Modified for configurable CRF parameters; see THIRD_PARTY_NOTICES.md.

import numpy as np
import pydensecrf.densecrf as dcrf
import pydensecrf.utils as utils
import torch
import torch.nn.functional as F

DEFAULT_CRF_PARAMS = {
    "max_iter": 10,
    "pos_w": 7,
    "pos_xy_std": 3,
    "bi_w": 10,
    "bi_xy_std": 50,
    "bi_rgb_std": 5
}

def densecrf(image, mask, crf_params=None):
    """
    Apply Conditional Random Field post-processing
    
    Args:
        image: Input image (numpy array)
        mask: Binary mask (numpy array)
        crf_params: Dictionary of CRF parameters (optional)
    """
    if crf_params is None:
        crf_params = DEFAULT_CRF_PARAMS
    max_iter = crf_params.get("max_iter", DEFAULT_CRF_PARAMS["max_iter"])
    pos_w = crf_params.get("pos_w", DEFAULT_CRF_PARAMS["pos_w"])
    pos_xy_std = crf_params.get("pos_xy_std", DEFAULT_CRF_PARAMS["pos_xy_std"])
    bi_w = crf_params.get("bi_w", DEFAULT_CRF_PARAMS["bi_w"])
    bi_xy_std = crf_params.get("bi_xy_std", DEFAULT_CRF_PARAMS["bi_xy_std"])
    bi_rgb_std = crf_params.get("bi_rgb_std", DEFAULT_CRF_PARAMS["bi_rgb_std"])
    
    h, w = mask.shape
    mask = mask.reshape(1, h, w)
    fg = mask.astype(float) 
    bg = 1 - fg
    output_logits = torch.from_numpy(np.concatenate((bg,fg), axis=0))

    H, W = image.shape[:2]
    image = np.ascontiguousarray(image)
    
    output_logits = F.interpolate(output_logits.unsqueeze(0), size=(H, W), mode="bilinear").squeeze()
    output_probs = F.softmax(output_logits, dim=0).cpu().numpy()

    c = output_probs.shape[0]
    h = output_probs.shape[1]
    w = output_probs.shape[2]

    U = utils.unary_from_softmax(output_probs)
    U = np.ascontiguousarray(U)

    d = dcrf.DenseCRF2D(w, h, c)
    d.setUnaryEnergy(U)
    d.addPairwiseGaussian(sxy=pos_xy_std, compat=pos_w)
    d.addPairwiseBilateral(sxy=bi_xy_std, srgb=bi_rgb_std, rgbim=image, compat=bi_w)

    Q = d.inference(max_iter)
    Q = np.array(Q).reshape((c, h, w))
    MAP = np.argmax(Q, axis=0).reshape((h,w)).astype(np.float32)
    return MAP
