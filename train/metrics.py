# Evaluation metric helpers for GC-MEBCRN.

import numpy as np


def complex_psnr(x, y, peak='normalized'):


    mse = np.mean((np.abs(x) - np.abs(y)) ** 2)
    if peak == 'max':
        peak2 = np.max(np.abs(x)) ** 2
        if peak2 < 1e-12:

            return float('nan')
    if mse < 1e-12:

        return float('inf')
    if peak == 'max':
        return 10 * np.log10(peak2 / mse)
    return 10 * np.log10(1.0 / mse)
