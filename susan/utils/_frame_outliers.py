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
"""Outlier suppression in tilt-series frames (gold beads, metal, ice and dense deposits, hot pixels)."""

import threading as _threading
from concurrent.futures import ThreadPoolExecutor as _Pool

import numpy as np

import susan.io.mrc as mrc
from susan.utils._frame_outliers_core import FrameOutliersCore as _Core

__all__ = ['remove_frame_outliers', 'remove_stack_outliers']

OUTLIER_THRESHOLD = 6.0          # seed: robust z of a band beyond this
OUTLIER_THRESHOLD_GROW = 4.0     # region growing down to this
OUTLIER_PASSES = 2               # second pass: statistics without the first detections
OUTLIER_MARGIN_PX = 1            # default px added around each region
OUTLIER_SCALE_MAX_FRAC = 1.0 / 16  # largest scale: this fraction of the short frame side
OUTLIER_SCALE_MIN_MAX = 4.0      # ... but at least this (px)
OUTLIER_TARGET = 2.0             # regions scaled to this robust z (0: removed)
OUTLIER_BLEND = 2.0              # px, smooth transition of the gain
OUTLIER_GAIN_SNAP = 1e-4         # gain within this of 1 is 1 (pixel untouched)
OUTLIER_BRIGHT_MAX_A = 40.0      # bright outliers only at scales up to this (A) in remove_stack_outliers
OUTLIER_BRIGHT_MAX_PX = 4.0      # ... and this (px) in remove_frame_outliers
BACKGROUND_A = 500.0             # A, default sigma of the optional background removal (remove_stack_outliers)
BG_SIGMA0 = 4.0                  # px, first level of the local-background cascade
BG_WMIN = 0.2                    # kept weight needed at a level
NOISE_SD_CAP = 1.5               # local noise std capped at this x its frame median
NOISE_TILE = 32                  # px, tiles of the noise spectrum
NOISE_MAX_TILES = 4096
NOISE_KERNEL_ENERGY = 0.999      # kernel cropped to the centred window holding this energy
BLUR_DIRECT_MAX = 3.0            # sigma up to which blurs use a direct kernel (box passes above)
MEDIAN_SAMPLES = 1 << 20         # robust statistics from at most this many pixels
FILL_TOL = 1e-5                  # as datatypes.h
FILL_MIN_RUN = 8


def _scales(H, W):
    """0, 1, 1.5, 2, 3, 4, 6, ... up to max(min(H, W) / 16, 4); blurs: the positive scales and two more doublings
    (band k uses blur k - 1 and k + 1, since 2 s_k = s_k+2)."""
    smax = max(min(H, W) * OUTLIER_SCALE_MAX_FRAC, OUTLIER_SCALE_MIN_MAX)
    s, v, i = [0.0], 1.0, 0
    while v <= smax * (1 + 1e-9):
        s.append(v)
        v *= (1.5, 4.0 / 3.0)[i % 2]
        i += 1
    blurs = s[1:] + [2 * s[-2], 2 * s[-1]]
    return np.array(s), np.array(blurs)


def _noise_kernel(r, keep):
    """Kernel shaping white noise to the frame's noise spectrum: mean power spectrum of fully kept tiles of the
    residual, h = ifft(sqrt(PSD)) centred, cropped to the window holding NOISE_KERNEL_ENERGY, unit sum of squares."""
    T = NOISE_TILE
    Hc, Wc = (r.shape[0] // T) * T, (r.shape[1] // T) * T
    if Hc == 0 or Wc == 0:
        return np.ones((1, 1), np.float32)
    t = r[:Hc, :Wc].reshape(Hc // T, T, Wc // T, T).transpose(0, 2, 1, 3).reshape(-1, T, T)
    ok = keep[:Hc, :Wc].reshape(Hc // T, T, Wc // T, T).transpose(0, 2, 1, 3).reshape(-1, T * T).min(1) > 0
    t = t[ok]
    if len(t) == 0:
        return np.ones((1, 1), np.float32)
    if len(t) > NOISE_MAX_TILES:
        t = t[np.linspace(0, len(t) - 1, NOISE_MAX_TILES).astype(int)]
    t = t.astype(np.float64) - t.mean((1, 2), keepdims=True)
    P = (np.abs(np.fft.fft2(t)) ** 2).mean(0)
    h = np.real(np.fft.fftshift(np.fft.ifft2(np.sqrt(P))))
    e = h * h
    c = T // 2
    tot = e.sum()
    for rad in range(c + 1):
        if e[max(c - rad, 0):c + rad + 1, max(c - rad, 0):c + rad + 1].sum() >= NOISE_KERNEL_ENERGY * tot:
            break
    h = h[max(c - rad, 0):c + rad + 1, max(c - rad, 0):c + rad + 1]
    return np.ascontiguousarray(h / np.sqrt((h * h).sum()), dtype=np.float32)


def _check_background(background):
    if background not in (None, 'flatten', 'highpass'):
        raise ValueError("background: None, 'flatten' or 'highpass', got %r" % (background,))


class _Remover:
    """One workspace per frame shape, reused across frames (and per thread in remove_stack_outliers)."""

    def __init__(self, H, W):
        self.shape = (H, W)
        self.core = _Core(H, W, BLUR_DIRECT_MAX, MEDIAN_SAMPLES, FILL_TOL, FILL_MIN_RUN)
        self.scales, self.blurs = _scales(H, W)
        self._nonoise = np.zeros((0, 0), np.float32)

    def run(self, x, out, mask_out, target, threshold, threshold_grow, bright_max_scale, margin, blend, noise, seed,
            background, background_sigma):
        c = self.core
        if bright_max_scale is None:
            n_bright = len(self.scales)
        elif bright_max_scale < 0:
            n_bright = 0
        else:
            n_bright = int(np.sum(self.scales <= bright_max_scale))
        c.detect(x, self.scales, self.blurs, n_bright, threshold, threshold_grow, OUTLIER_PASSES, max(int(margin), 0),
                 BG_SIGMA0, BG_WMIN)
        c.gain(target, blend, OUTLIER_GAIN_SNAP)
        c.background(BG_SIGMA0, BG_WMIN, NOISE_SD_CAP)
        h = _noise_kernel(*c.residual()) if noise else self._nonoise
        c.compose(x, out, h, int(seed) & 0xFFFFFFFFFFFFFFFF)
        if background:
            c.remove_background(out, float(background_sigma), background == 'flatten')
        if mask_out is not None:
            c.mask(mask_out)
        return c.n_regions


def remove_frame_outliers(frame, target=OUTLIER_TARGET, threshold=OUTLIER_THRESHOLD,
                          threshold_grow=OUTLIER_THRESHOLD_GROW, bright_max_scale=OUTLIER_BRIGHT_MAX_PX,
                          margin=OUTLIER_MARGIN_PX, blend=OUTLIER_BLEND, noise=True, seed=0, background=None,
                          background_sigma=None, return_mask=False):
    """Suppress outliers in one 2D frame: gold beads, metal specks, ice and dense deposits, hot pixels.

    Detection is a two-sided multi-scale band-pass (gaussian of scale s minus scale 2s, s = 0, 1, 1.5, 2, 3, ...
    up to 1/16 of the short side), each band turned into a robust z (median, MAD) measured on the frame itself;
    a region holds a pixel beyond ``threshold`` and grows to ``threshold_grow``. Each region is scaled towards
    its local background, so its strongest z becomes ``target``, with a smooth gain and, optionally, noise with
    the frame's spectrum restoring the noise level. Pixels away from the regions are returned unchanged; constant
    fill (frame border) is kept.

    Parameters
    ----------
    frame : ndarray (H, W)
        Converted to float32.
    target : float
        Robust z of the scaled regions; 0 removes them (background plus noise).
    threshold, threshold_grow : float
        Seed and region-growing robust z.
    bright_max_scale : float or None
        Bright outliers only at scales up to this (px); None: all scales, negative: dark outliers only.
    margin : int
        Pixels added around each region (round), e.g. to include the bright halo around gold beads that is too
        weak to join the region.  Default 1.
    blend : float
        Width (px) of the gain transition.
    noise : bool
        Add noise with the frame's spectrum where the gain is below 1.
    seed : int
        Noise seed.
    background : {None, 'flatten', 'highpass'}
        Remove a local background from the result (masked gaussian of the untouched pixels): 'flatten' adds back
        its mean, 'highpass' leaves the result around 0; None keeps the background.
    background_sigma : float
        Sigma (px) of that background; required with ``background``.
    return_mask : bool
        Also return the outlier mask (int8, 0/1).

    Returns
    -------
    out : ndarray (H, W) float32
    mask : ndarray (H, W) int8, if return_mask
    """
    _check_background(background)
    if background and not background_sigma:
        raise ValueError('background_sigma (px) is required with background')
    x = np.ascontiguousarray(frame, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError('frame must be 2D')
    out = np.empty_like(x)
    mask = np.empty(x.shape, np.int8) if return_mask else None
    _Remover(*x.shape).run(x, out, mask, target, threshold, threshold_grow, bright_max_scale, margin, blend, noise,
                           seed, background, background_sigma)
    return (out, mask) if return_mask else out


def remove_stack_outliers(in_file, out_file, mask_file=None, target=OUTLIER_TARGET, threshold=OUTLIER_THRESHOLD,
                          threshold_grow=OUTLIER_THRESHOLD_GROW, bright_max_A=OUTLIER_BRIGHT_MAX_A, margin_A=None,
                          blend=OUTLIER_BLEND, noise=True, seed=0, background=None, background_A=BACKGROUND_A,
                          pix_size=None, n_threads=1, verbose=1):
    """:func:`remove_frame_outliers` on every frame of an MRC stack, streamed frame by frame.

    Parameters
    ----------
    in_file, out_file : str
        Input stack and the float32 output (same shape and pixel size).
    mask_file : str, optional
        If set, the outlier masks are written there (int8, 0/1).
    bright_max_A : float or None
        Bright outliers only at scales up to this (A); None: all scales, negative: dark only.
    margin_A : float or None
        Margin (A) added around each region, as ``margin`` of :func:`remove_frame_outliers`; None: 1 px.  About
        15 A covers the bright halo around 10 nm gold beads (EMPIAR-10164 TS_01, 1.35 A/px).
    background : {None, 'flatten', 'highpass'}
        Remove a local background from the result, as :func:`remove_frame_outliers`.
    background_A : float
        Sigma (A) of that background (default BACKGROUND_A, 500 A).
    pix_size : float, optional
        Pixel size (A); default from the header.
    seed : int
        Base seed; frame k uses seed * 1000003 + k (reproducible, independent of n_threads).
    n_threads : int
        Frames processed in parallel; each thread holds a workspace of about 50 bytes per pixel.
    target, threshold, threshold_grow, blend, noise
        As :func:`remove_frame_outliers`.

    Returns
    -------
    n_regions : list of int
        Outlier regions per frame.
    """
    from susan.utils._functions import RunningStats
    _check_background(background)
    shape, apix, _ = mrc.get_info(in_file)
    W, H, K = (int(v) for v in shape)
    pix = float(pix_size) if pix_size else float(apix[0])
    if pix <= 0:
        raise ValueError('pixel size unknown, set pix_size')
    bright = None if bright_max_A is None else (bright_max_A / pix if bright_max_A >= 0 else -1.0)
    bg_sigma = background_A / pix if background else None
    margin = OUTLIER_MARGIN_PX if margin_A is None else int(round(margin_A / pix))
    mrc.create(out_file, (K, H, W), np.float32, apix=apix)
    if mask_file:
        mrc.create(mask_file, (K, H, W), np.int8, apix=apix)
    local = _threading.local()
    lock = _threading.Lock()
    stats = RunningStats()
    n_reg = [0] * K
    done = [0]

    def work(k):
        if getattr(local, 'rem', None) is None:
            local.rem = _Remover(H, W)
            local.buf = np.empty((1, H, W), dtype=mrc.get_info(in_file)[2])
            local.out = np.empty((H, W), np.float32)
            local.mask = np.empty((H, W), np.int8) if mask_file else None
        mrc.read_slices(in_file, k, k + 1, out=local.buf)
        x = np.ascontiguousarray(local.buf[0], dtype=np.float32)
        n_reg[k] = local.rem.run(x, local.out, local.mask, target, threshold, threshold_grow, bright, margin, blend,
                                 noise, seed * 1000003 + k, background, bg_sigma)
        mrc.write_slices(out_file, local.out, k)
        if mask_file:
            mrc.write_slices(mask_file, local.mask, k)
        with lock:
            stats.add(local.out)
            done[0] += 1
            if verbose:
                print('  remove_stack_outliers: frame %d/%d, %d regions' % (done[0], K, n_reg[k]), flush=True)

    with _Pool(max(1, int(n_threads))) as pool:
        list(pool.map(work, range(K)))
    mrc.set_statistics(out_file, stats=stats.stats())
    return n_reg
