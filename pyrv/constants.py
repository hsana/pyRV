"""Physical and legacy constants."""
import numpy as np

C_KMS = 299792.458          # speed of light, km/s (CODATA)
C_KMS_LEGACY = 299792.5     # value hardcoded in RVmeas8.pro

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))   # sigma = FWHM * this
FWHM_TO_SIGMA_LEGACY = 1.0 / 2.3548                         # RVmeas8.pro
