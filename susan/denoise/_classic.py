###########################################################################
# This file is part of the Substack Analysis (SUSAN) framework.
# Copyright (c) 2018-2021 Ricardo Miguel Sanchez Loayza.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
###########################################################################

import numpy as _np

from ._base import MapDenoiser


def _check_strength(strength):
    if not float(strength) > 0.0:
        raise ValueError('strength must be > 0 (got %r)' % (strength,))
    return float(strength)


def _sigma(ctx):
    if not ctx.noise_std > 0.0:
        raise ValueError('noise_std must be > 0 (got %r)' % (ctx.noise_std,))
    return float(ctx.noise_std)


class TV(MapDenoiser):
    """Total variation denoising (Chambolle), needs scikit-image.

    Parameters
    ----------
    strength : float
        TV weight relative to the noise level measured from the raw half-map difference
        (``ctx.noise_std``): ``weight = strength * noise_std``.  Default: ``1``.
    """

    def __init__(self, strength: float = 1.0):
        super().__init__()
        self.strength = _check_strength(strength)
        try:
            from skimage.restoration import denoise_tv_chambolle
        except ImportError as e:
            raise ImportError('TV needs scikit-image: pip install susan[analysis] or pip install scikit-image') from e
        self._tv = denoise_tv_chambolle

    def apply(self, vol, ctx):
        s = _sigma(ctx)
        return _np.asarray(self._tv(_np.asarray(vol, dtype=_np.float32), weight=self.strength * s),
                           dtype=_np.float32)


class NLM(MapDenoiser):
    """Non-local means denoising, needs scikit-image.

    Parameters
    ----------
    strength : float
        Filter strength ``h`` relative to the noise level measured from the raw half-map difference
        (``ctx.noise_std``): ``h = strength * noise_std``.  Default: ``1``.
    patch : int
        Patch size in voxels.  Default: ``5``.
    distance : int
        Maximal search distance in voxels.  Default: ``6``.
    """

    def __init__(self, strength: float = 1.0, patch: int = 5, distance: int = 6):
        super().__init__()
        self.strength = _check_strength(strength)
        self.patch = int(patch)
        self.distance = int(distance)
        try:
            from skimage.restoration import denoise_nl_means
        except ImportError as e:
            raise ImportError('NLM needs scikit-image: pip install susan[analysis] or pip install scikit-image') from e
        self._nlm = denoise_nl_means

    def apply(self, vol, ctx):
        s = _sigma(ctx)
        y = self._nlm(_np.asarray(vol, dtype=_np.float32), h=self.strength * s, sigma=s, patch_size=self.patch,
                      patch_distance=self.distance, fast_mode=True, channel_axis=None)
        return _np.asarray(y, dtype=_np.float32)


class BM4D(MapDenoiser):
    """BM4D denoising, needs bm4d.  Slow on the CPU: set :attr:`crop_pad` to work on the mask box only.

    Parameters
    ----------
    strength : float
        ``sigma_psd`` relative to the noise level measured from the raw half-map difference
        (``ctx.noise_std``): ``sigma = strength * noise_std``.  Default: ``1``.
    """

    def __init__(self, strength: float = 1.0):
        super().__init__()
        self.strength = _check_strength(strength)
        try:
            import bm4d
        except ImportError as e:
            raise ImportError('BM4D needs bm4d: pip install susan[analysis] or pip install bm4d') from e
        self._bm4d = bm4d.bm4d

    def apply(self, vol, ctx):
        s = _sigma(ctx)
        return _np.asarray(self._bm4d(_np.asarray(vol, dtype=_np.float32), sigma_psd=self.strength * s),
                           dtype=_np.float32)
