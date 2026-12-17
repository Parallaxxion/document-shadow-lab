"""V3: use local illumination deficit to attenuate V2 correction."""
import numpy as np
from .refined import enhance_refined
from .shadow import Config, gray

def blend(image, diagnostics, threshold, strength):
    light = gray(diagnostics['background'].astype(np.float32))
    white = max(float(np.percentile(light, 95)), 1.)
    deficit = 1 - light / white
    t = np.clip((deficit - .025) / (threshold - .025), 0, 1)
    confidence = t*t*(3-2*t)
    gain = 1 + strength * confidence[...,None] * (diagnostics['gain'] - 1)
    return np.rint(np.clip(image * gain, 0, 255)).astype('uint8'), confidence

def adaptive(image, threshold, strength, max_gain=3):
    original, maps = enhance_refined(image, Config(kernel=41,sigma=7,threshold=.88,
        max_gain=max_gain,target_quantile=95), protection=.25, diagnostics=True)
    result, confidence = blend(image, maps, threshold, strength)
    return result, original, maps, confidence
