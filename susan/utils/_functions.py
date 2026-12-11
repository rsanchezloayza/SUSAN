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

__all__ = ['dose_from_fsc',
           'radial_average',
           'radial_expansion',
           'fsc_get',
           'fsc_analyse',
           'fsc_get_fpix',
           'ssnr_from_fsc',
           'bandpass',
           'apply_FOM',
           'spectral_weight_CFSC',
           'apply_spectral_weight',
           'phase_randomize',
           'null_map',
           'fsc_sharpen',
           'fsc_sharpen_filter',
           'euDYN_rotm',
           'euZYZ_rotm',
           'rotm_euZYZ',
           'euZYZ_to_rotm',
           'euDYN_to_rotm',
           'rotm_to_euZYZ',
           'euZYZ_to_euDYN',
           'euDYN_to_euZYZ',
           'euZYZ_to_euREL',
           'euREL_to_euZYZ',
           'euZYZ_flip_hand',
           'get_extension',
           'is_extension',
           'force_extension',
           'time_now',
           'create_sphere',
           'bin_vol',
           'bin_frame',
           'bin_frame_shape',
           'suppress_peaks',
           'local_maxima',
           'RunningStats',
           'mask_diameter',
           'angular_step_from_fsc',
           'is_odd',
           'is_even',
          ]

import datetime
import functools as _functools
import warnings as _warnings
import susan.io.mrc as mrc
import numpy as np
import scipy.fft as _sfft
from functools import lru_cache as _lru_cache

def _warn(msg):
    _warnings.warn(msg,RuntimeWarning,stacklevel=3)

def _renamed_kw(**renames):
    """Decorator: accept the old keyword names (old='new') with a DeprecationWarning."""
    def deco(f):
        @_functools.wraps(f)
        def wrapper(*args, **kw):
            for old, new in renames.items():
                if old in kw:
                    _warnings.warn('%s: keyword %r is deprecated, use %r.' % (f.__name__, old, new), DeprecationWarning, stacklevel=2)
                    kw[new] = kw.pop(old)
            return f(*args, **kw)
        return wrapper
    return deco

from os.path import splitext as split_ext
from susan.utils._functions_core import (
    radial_average as _radial_average_cy,
    radial_expansion,
    _core_apply_fourier_rad_wgt,
    _fsc_get_core,
    euDYN_rotm,
    euZYZ_rotm,
    rotm_euZYZ,
    _euZYZ_to_rotm_n,
    _euDYN_to_rotm_n,
    _rotm_to_euZYZ_n,
    bin_frame as _bin_frame_cy,
    bin_frame_shape as _bin_frame_shape_cy,
    suppress_peaks as _suppress_peaks_cy,
    local_maxima as _local_maxima_cy,
)
import susan.utils.datatypes as datatypes

###########################################

def radial_average(v):
    """Compute the radial (shell) average of a 3-D volume.

    Each output bin k contains the mean of all voxels at radius r ≈ k pixels
    from the volume centre.  The output length is set by the largest dimension
    so that all voxels are included.

    Parameters
    ----------
    v : ndarray, shape (Z, Y, X)
        Input 3-D volume.

    Returns
    -------
    ndarray, shape (N,)
        Radially averaged values.  N = max(Z, Y, X) // 2 + 1.
    """
    assert v.ndim == 3, "Volume must be three-dimensional"
    return _radial_average_cy(np.ascontiguousarray(v, dtype=np.float64))

###########################################


def _apply_fourier_rad_wgt(v,wgt):
    v_f = np.ascontiguousarray(_sfft.fftshift(_sfft.rfftn(v.astype(float),norm='ortho',workers=-1),axes=(0,1)))
    _core_apply_fourier_rad_wgt(v_f, np.ascontiguousarray(wgt, dtype=np.float32))
    rslt = _sfft.irfftn(_sfft.ifftshift(v_f,axes=(0,1)),s=v.shape,norm='ortho',workers=-1)
    rslt = np.float32(rslt)
    return rslt

def _gen_bandpass_wgt(box_size,lowpass,highpass=0,rolloff=1):
    t = np.arange(box_size//2+1)
    wgt = np.ones(t.shape,np.float32)
    
    rolloff = max(rolloff,1)
    if lowpass > 0:
        x = (t-lowpass)/rolloff
        x = np.pi*x.clip(0,1)
        m = 0.5*np.cos(x)+0.5
        wgt = wgt*m
    if highpass > 0:
        x = (highpass-t)/rolloff
        x = np.pi*x.clip(0,1)
        m = 0.5*np.cos(x)+0.5
        wgt = wgt*m
    return wgt

def bandpass(v,lowpass,highpass=0,rolloff=1):
    """Apply a bandpass filter to a 3-D volume in Fourier space.

    Both the low-pass and high-pass edges use a cosine rolloff, giving a
    smooth (Hann-like) transition rather than a hard cut.

    Parameters
    ----------
    v        : ndarray, shape (Z, Y, X)
        Input volume.
    lowpass  : float
        Low-pass cutoff in Fourier pixels (0 = no low-pass).  Shells above
        this radius are attenuated.
    highpass : float, optional
        High-pass cutoff in Fourier pixels (0 = no high-pass, default).
        Shells below this radius are attenuated.
    rolloff  : int, optional
        Width of the cosine rolloff in Fourier pixels.  Default 1.

    Returns
    -------
    ndarray, float32
        Filtered volume, same shape as ``v``.
    """
    bp  = _gen_bandpass_wgt(v.shape[1],lowpass,highpass,rolloff)
    return _apply_fourier_rad_wgt(v,bp)

def apply_FOM(v,fsc_array):
    """Apply a figure-of-merit (FOM) filter derived from an FSC curve.

    Multiplies each Fourier shell by :math:`\\sqrt{FSC}`:

    .. math::
        v_{\\text{FOM}} = \\mathcal{F}^{-1}\\!\\left\\{
            \\mathcal{F}\\{v\\} \\cdot \\sqrt{\\text{fsc\\_array}}
        \\right\\}

    See `Rosenthal & Henderson (2003)
    <https://www.sciencedirect.com/science/article/pii/S104784771200144X>`_.

    Parameters
    ----------
    v         : ndarray, shape (Z, Y, X)
        Input volume.
    fsc_array : array_like, shape (N,)
        FSC curve as returned by ``fsc_get``.  Values are clipped to [0, 1]
        before taking the square root.

    Returns
    -------
    ndarray, float32
        FOM-weighted volume, same shape as ``v``.
    """
    wgt = np.sqrt(fsc_array.clip(0,1))
    return _apply_fourier_rad_wgt(v,wgt)


def _check_cubic_even(v,name='v'):
    v = np.asarray(v)
    if v.ndim != 3:
        raise ValueError('%s must be three-dimensional, got %d dimensions' % (name,v.ndim))
    if not (v.shape[0] == v.shape[1] == v.shape[2]):
        raise ValueError('%s must be cubic, got shape %s' % (name,str(v.shape)))
    if v.shape[0] % 2 != 0:
        raise ValueError('%s must have an even box size, got %d' % (name,v.shape[0]))
    return v


@_lru_cache(maxsize=1)
def _rfft_radial_index(shape_f):
    z = np.arange(shape_f[0]) - shape_f[0]//2
    y = np.arange(shape_f[1]) - shape_f[1]//2
    x = np.arange(shape_f[2])
    r = np.sqrt(x[None,None,:]**2 + y[None,:,None]**2 + z[:,None,None]**2)
    r = np.round(r).astype(np.int32)
    r.setflags(write=False)
    return r


def spectral_weight_CFSC(v,apix=0.0,ssnr=(0.0,0.0)):
    """Compute the CFSC radial spectral weight of a volume.

    This is the Python equivalent of the ``cfsc`` whitening the GPU code
    applies to a 3-D reference (``RadialAverager::preset_FRC_vol``), returned
    as a profile instead of being applied in place, so the weight measured on
    one map can be applied to another with :func:`apply_spectral_weight`.

    For each shell ``r = round(|k|)`` of the half-spectrum:

    .. math::
        w[r] = \\sqrt{\\sum_{|k| \\in r} \\frac{|F(k)|^2}{\\max(r,1)}}
               \\cdot \\mathrm{gain}[r] \\cdot \\sqrt{N/2}

    with ``w[0] = sqrt(N/2)``.  The division by ``r`` makes the 3-D shell sum
    scale like the 2-D ring sum used on the substack, keeping the reference and
    the data whitened consistently.  The optional ad-hoc SSNR gain is
    ``(s+1)/max(s,1e-6)`` with ``s = 10^(3 S) exp(-100 F r / (N apix))``, active
    only when ``10^(3 S) > 1``.

    No masking is performed: apply the mask to *v* beforehand if the weight
    should be measured over the masked region only.

    Parameters
    ----------
    v : ndarray, shape (N, N, N)
        Input volume.  Must be cubic with an even box size.
    apix : float, optional
        Pixel size in Angstroms, used only by the SSNR gain.  Default: ``0``
        (gain disabled).
    ssnr : tuple of float, optional
        Ad-hoc SSNR parameters ``(F, S)``, matching ``-ssnr_param``.
        Default: ``(0, 0)`` (gain disabled).

    Returns
    -------
    ndarray, float32, shape (N//2+1,)
        Radial weight to be divided out, as consumed by
        :func:`apply_spectral_weight`.
    """
    v = _check_cubic_even(v,'v')
    N = v.shape[-1]
    M = N//2 + 1

    v_f = _sfft.fftshift(_sfft.rfftn(v.astype(np.float64),norm='ortho',workers=-1),axes=(0,1))
    r   = _rfft_radial_index(v_f.shape)
    msk = r < M

    pwr = (v_f.real*v_f.real + v_f.imag*v_f.imag)/np.maximum(r,1)
    acc = np.bincount(r[msk],weights=pwr[msk],minlength=M)[:M]

    wgt = np.sqrt(acc)

    ssnr_S = 10.0**(3.0*ssnr[1])
    if ssnr_S > 1:
        ssnr_F = (-100.0*ssnr[0]/(N*apix)) if apix > 0 else 0.0
        s   = ssnr_S*np.exp(np.arange(M)*ssnr_F)
        wgt = wgt*((s+1)/np.maximum(s,1e-6))

    scale  = np.sqrt(N/2.0)
    wgt    = wgt*scale
    wgt[0] = scale

    return np.float32(wgt)


def apply_spectral_weight(v,wgt):
    """Divide a volume by a radial spectral weight in Fourier space.

    The counterpart of :func:`spectral_weight_CFSC`.  Note the direction: the
    weight is **divided** out, unlike :func:`apply_FOM` and :func:`bandpass`,
    which multiply.  Shells where the weight is not positive are zeroed, as is
    the DC term and everything beyond the end of *wgt*, matching
    ``radial_frc_norm_vol``.  The result therefore has zero mean.

    No masking is performed: re-apply the mask afterwards if needed.

    Parameters
    ----------
    v : ndarray, shape (N, N, N)
        Volume to weight.  Must be cubic with an even box size.
    wgt : array_like, shape (N//2+1,)
        Radial weight to divide out, typically from
        :func:`spectral_weight_CFSC`.

    Returns
    -------
    ndarray, float32
        Weighted volume, same shape as *v*.
    """
    v   = _check_cubic_even(v,'v')
    wgt = np.asarray(wgt,dtype=np.float64).ravel()
    M   = wgt.shape[0]

    v_f = _sfft.fftshift(_sfft.rfftn(v.astype(np.float64),norm='ortho',workers=-1),axes=(0,1))
    r   = _rfft_radial_index(v_f.shape)

    inv     = np.zeros(M)
    nz      = wgt > 1e-8
    inv[nz] = 1.0/wgt[nz]

    gain = np.where((r > 0) & (r < M), inv[np.clip(r,0,M-1)], 0.0)
    v_f  = v_f*gain

    rslt = _sfft.irfftn(_sfft.ifftshift(v_f,axes=(0,1)),s=v.shape,norm='ortho',workers=-1)
    return np.float32(rslt)


def phase_randomize(v,fpix=0,seed=None):
    """Randomize the Fourier phases of a volume, preserving its amplitudes.

    Builds a null map that shares the radial (and full 3-D) amplitude spectrum
    of *v* but carries no structural information above *fpix*.  Correlating
    data against such a map measures the correlation obtainable by chance,
    which is the empirical noise floor for CC-based resolution cut-offs.

    Phases are borrowed from the transform of a random real volume rather than
    drawn directly, so Hermitian symmetry is satisfied by construction and the
    result is exactly real.  Because the amplitudes are untouched, spectral
    weighting and energy normalisation behave identically on the randomized
    map and on the original.

    No masking is performed.  Apply the same mask to the result that the
    original carries if the comparison is meant to be like for like.

    Parameters
    ----------
    v : ndarray, shape (N, N, N)
        Input volume.  Must be cubic with an even box size.
    fpix : float, optional
        Radius in Fourier pixels at which randomization starts.  Shells with
        ``r >= fpix`` are randomized, shells below keep their original phases.
        Default: ``0``, which randomizes every frequency including DC.
    seed : int or None, optional
        Seed for the random phases.  Default: ``None`` (non-reproducible).

    Returns
    -------
    ndarray, float32
        Phase-randomized volume, same shape as *v*.
    """
    v = _check_cubic_even(v,'v')
    rng = np.random.default_rng(seed)

    v_f = _sfft.fftshift(_sfft.rfftn(v.astype(np.float64),norm='ortho',workers=-1),axes=(0,1))
    n_f = _sfft.fftshift(_sfft.rfftn(rng.standard_normal(v.shape),norm='ortho',workers=-1),axes=(0,1))

    n_abs = np.abs(n_f)
    ph    = np.divide(n_f,n_abs,out=np.ones_like(n_f),where=n_abs > 0)

    if fpix > 0:
        r   = _rfft_radial_index(v_f.shape)
        out = np.where(r >= fpix, np.abs(v_f)*ph, v_f)
    else:
        out = np.abs(v_f)*ph

    rslt = _sfft.irfftn(_sfft.ifftshift(out,axes=(0,1)),s=v.shape,norm='ortho',workers=-1)
    return np.float32(rslt)


def fsc_sharpen(v, fsc, apix, bfactor, fom='rosenthal',
                lowpass=True, thres=0.143, rolloff=2):
    """FSC-weighted B-factor sharpening of a map from its half-map FSC.

    Builds a single radial Fourier weight combining up to three per-shell
    terms and applies it to *v*:

    1. **B-factor amplification** ``exp(-bfactor * s^2 / 4)`` where
       ``s = k / (N * apix)`` is the spatial frequency (1/Angstrom) of shell
       ``k``.  A **negative** *bfactor* sharpens (boosts high frequencies); a
       positive one blurs.
    2. **FOM weighting** derived from the FSC, which tapers the amplification
       to zero where the half-maps stop correlating, so noise beyond the
       resolution limit is not amplified.  ``'rosenthal'`` uses the full-map
       figure of merit :math:`\\sqrt{2\\,FSC/(1+FSC)}` (appropriate for the
       combined map; Rosenthal & Henderson, 2003); ``'sqrt'`` uses
       :math:`\\sqrt{FSC}` (matches :func:`apply_FOM`); ``None`` disables it.
    3. **Cosine low-pass** at the FSC resolution (:func:`fsc_analyse` with
       *thres*), a safety cut so shells past the resolution are not boosted.

    This is the principled alternative to a blind (FSC-agnostic) B-factor:
    the amplification is gated by where there is real, reproducible signal.

    Parameters
    ----------
    v : ndarray, shape (Z, Y, X)
        Map to sharpen (typically the combined reconstruction).
    fsc : array_like, shape (N//2+1,)
        Half-map FSC curve, as returned by :func:`fsc_get`.
    apix : float
        Pixel size in Angstroms.
    bfactor : float
        B-factor in Angstrom^2.  Negative sharpens, positive blurs.
    fom : {'rosenthal', 'sqrt', None}, optional
        FSC figure-of-merit weighting.  Default ``'rosenthal'``.
    lowpass : bool, optional
        Apply a cosine low-pass at the FSC resolution.  Default ``True``.
    thres : float, optional
        FSC threshold used to locate the low-pass edge.  Default ``0.143``.
    rolloff : int, optional
        Cosine rolloff width (Fourier pixels) of the low-pass.  Default ``2``.

    Returns
    -------
    ndarray, float32
        Sharpened volume, same shape as *v*.

    See Also
    --------
    apply_FOM : FSC figure-of-merit weighting only (no B-factor).
    fsc_sharpen_filter : wrap this as a callable for
        :attr:`SubtomoAvg.map_denoiser <susan.project.SubtomoAvg.SubtomoAvg>`.
    """
    apix = float(np.asarray(apix).flatten()[0])
    fsc  = np.asarray(fsc, dtype=np.float64)
    N    = v.shape[-1]
    k    = np.arange(N // 2 + 1)
    if fsc.size != k.size:
        raise ValueError('fsc length (%d) does not match box size (expected %d)'
                         % (fsc.size, k.size))

    s   = k / (N * apix)                       # spatial frequency [1/A]
    wgt = np.exp(-bfactor * s * s / 4.0)       # bfactor < 0 -> amplify

    if fom is not None:
        f = fsc.clip(0, 1)
        if fom == 'rosenthal':
            c = np.sqrt(np.clip(2 * f / (1 + f), 0, 1))
        elif fom == 'sqrt':
            c = np.sqrt(f)
        else:
            raise ValueError("fom must be 'rosenthal', 'sqrt', or None")
        wgt = wgt * c

    if lowpass:
        fpix = fsc_analyse(fsc, apix, thres).fpix
        wgt  = wgt * _gen_bandpass_wgt(N, fpix, 0, rolloff)

    return _apply_fourier_rad_wgt(v, wgt.astype(np.float32))


def fsc_sharpen_filter(apix, bfactor, **kwargs):
    """Build a map denoiser function that applies :func:`fsc_sharpen`.

    The returned function has signature ``filter(vol, ctx) -> vol``; *ctx* is the
    :class:`~susan.denoise.MapContext` of the volume (its ``fsc`` is used) or the
    FSC array itself.  Assigned to :attr:`SubtomoAvg.map_denoiser
    <susan.project.SubtomoAvg.SubtomoAvg>` it is wrapped in
    :class:`~susan.denoise.Function`, and the project passes the per-reference FSC
    of the raw half maps each iteration.

    Parameters
    ----------
    apix : float
        Pixel size in Angstroms (e.g. ``sta.pix_size``).
    bfactor : float
        B-factor in Angstrom^2 (negative sharpens).
    **kwargs
        Forwarded to :func:`fsc_sharpen` (``fom``, ``lowpass``, ``thres``,
        ``rolloff``).

    Returns
    -------
    callable
        ``filter(vol, ctx) -> fsc_sharpen(vol, ctx.fsc, apix, bfactor, **kwargs)``.

    Examples
    --------
    >>> sta.map_denoiser = fsc_sharpen_filter(sta.pix_size, bfactor=-120)
    """
    def _filter(vol, ctx):
        return fsc_sharpen(vol, getattr(ctx, 'fsc', ctx), apix, bfactor, **kwargs)
    return _filter


def null_map(vol, mask, kind='rot90', seed=None):
    """A reference without the structure of ``vol``, for null alignments.

    ``kind`` ``'rot90'``: ``vol`` rotated 90 degrees about y; ``'phase_random'``: :func:`phase_randomize` of ``vol``
    (all frequencies: same amplitudes, random phases).  Then masked and rescaled to the mean and std of ``vol`` inside
    the mask (``mask > 0.5``).  Returns a float64 volume.

    Parameters
    ----------
    vol, mask : numpy.ndarray
        Reference map and its mask (same shape; the mask is clipped to [0, 1]).
    kind : str
        ``'rot90'`` or ``'phase_random'``.
    seed : int, optional
        Seed of the phases (``'phase_random'``).
    """
    vol = np.asarray(vol).astype(np.float64)
    msk = np.clip(np.asarray(mask).astype(np.float64),0,1)
    if kind == 'rot90':
        dec = np.ascontiguousarray(np.rot90(vol,1,axes=(0,2)))*msk
    elif kind == 'phase_random':
        dec = phase_randomize(vol,fpix=0,seed=seed).astype(np.float64)*msk
    else:
        raise ValueError('kind: "rot90" or "phase_random"')
    inm = msk > 0.5
    return ((dec - dec[inm].mean())/dec[inm].std()*vol[inm].std() + vol[inm].mean())*msk

###########################################


def fsc_get(v1,v2,msk=None):
    """Compute the Fourier Shell Correlation (FSC) between two half-maps.

    .. math::
        FSC(r) = \\frac{
            \\text{RadialAvg}_r\\!\\left(
                \\mathcal{F}\\{v_1 \\cdot m\\} \\cdot
                \\overline{\\mathcal{F}\\{v_2 \\cdot m\\}}
            \\right)
        }{\\sqrt{
            \\text{RadialAvg}_r\\!\\left(|\\mathcal{F}\\{v_1 \\cdot m\\}|^2\\right)
            \\cdot
            \\text{RadialAvg}_r\\!\\left(|\\mathcal{F}\\{v_2 \\cdot m\\}|^2\\right)
        }}

    where *m* is the mask (1 everywhere if not provided).

    Parameters
    ----------
    v1, v2 : ndarray or str
        Input half-maps.  Can be 3-D numpy arrays or paths to MRC files.
        Both must have the same shape.
    msk    : ndarray or str or None, optional
        Real-space mask applied to both half-maps before the FFT.  Can be
        a numpy array or a path to an MRC file.  None (default) uses no mask.

    Returns
    -------
    ndarray, shape (N,)
        FSC curve.  Shell 0 is set to 1.0; N = v1.shape[2] // 2 + 1.
    """
    apix = 1
    if isinstance(v1,str):
        v1,apix = mrc.read(v1)
    
    if isinstance(v2,str):
        v2,_ = mrc.read(v2)
    
    if msk is not None:
        if isinstance(msk,str):
            msk,_ = mrc.read(msk)
        
        v1 = v1*msk
        v2 = v2*msk

    V1 = _sfft.fftshift( _sfft.rfftn(v1,norm='ortho',workers=-1), axes=(0,1))
    V2 = _sfft.fftshift( _sfft.rfftn(v2,norm='ortho',workers=-1), axes=(0,1))
    
    num = np.ascontiguousarray(np.real(V1*np.conjugate(V2)), dtype=np.float32)
    d_1 = np.ascontiguousarray(np.real(V1*np.conjugate(V1)), dtype=np.float32)
    d_2 = np.ascontiguousarray(np.real(V2*np.conjugate(V2)), dtype=np.float32)
    
    fsc = _fsc_get_core(num,d_1,d_2)
    
    return fsc

def fsc_analyse(fsc,apix=1.0,thres=0.143):
    """Find the resolution where the FSC drops below a threshold.

    Parameters
    ----------
    fsc   : array_like
        FSC curve as returned by ``fsc_get``.
    apix  : float or array_like, optional
        Pixel size in Angstroms.  Default 1.0 (returns resolution in pixels).
    thres : float, optional
        FSC threshold.  Default 0.143 (gold-standard half-map criterion).

    Returns
    -------
    datatypes.fsc_info
        Named tuple with fields:

        * ``fpix``  — resolution in Fourier pixels (int).
        * ``res``   — resolution in Angstroms (float).  0.0 if the FSC never
          drops below ``thres``.
    """
    apix = np.array(apix)
    if( apix.size > 1 ):
        apix = apix[0]
    fpix = np.argwhere(fsc<thres)
    if fpix.size > 0:
        fpix = fpix[0,0]
    else:
        fpix = fsc.size-1
    if fpix == 0:
        res = 0
    else:
        res  = (2*(fsc.size-1)*apix)/fpix
    rslt = datatypes.fsc_info(fpix,res)
    return rslt

###########################################

def fsc_get_fpix(fsc,th_list=(0.5,0.143),interp=True):
    """Resolution in Fourier pixels at each of several FSC thresholds.

    Unlike :func:`fsc_analyse`, this always returns a list, one entry per
    threshold, and can interpolate the crossing to sub-shell precision.

    Parameters
    ----------
    fsc : array_like
        FSC curve as returned by :func:`fsc_get` (``n = box//2 + 1`` shells).
    th_list : float or sequence of float, optional
        FSC threshold(s).  A scalar is accepted and treated as a 1-element
        list.  Default ``(0.5, 0.143)``.
    interp : bool, optional
        If True (default) linearly interpolate between the two shells
        bracketing the crossing.  Matters when the crossings are only a few
        shells apart, which is typical of CryoET half-map FSCs: with integer
        crossings the anchors used by :func:`ssnr_from_fsc` can be off by
        more than 15%.

    Returns
    -------
    list of float
        One entry per threshold, always a list even for a single threshold.

        Sentinels:

        * ``nan`` — the FSC never drops below the threshold.
        * ``0.0`` — the FSC is already below the threshold at shell 0.
    """
    fsc     = np.asarray(fsc,dtype=np.float64)
    th_list = np.atleast_1d(np.asarray(th_list,dtype=np.float64))

    rslt = []
    for th in th_list:
        below = fsc < th
        if not below.any():
            rslt.append(float('nan'))
            continue
        i = int(np.argmax(below))
        if i == 0:
            rslt.append(0.0)
            continue
        if interp:
            f0,f1 = fsc[i-1],fsc[i]
            frac  = (f0-th)/(f0-f1) if f0 > f1 else 0.0
            rslt.append(float(i-1+frac))
        else:
            rslt.append(float(i))
    return rslt

###########################################

def get_extension(filename):
    """Return the file extension including the leading dot.

    Parameters
    ----------
    filename : str

    Returns
    -------
    str
        Extension, e.g. ``'.mrc'``.  Empty string if there is no extension.
    """
    _,ext = split_ext(filename)
    return ext

def is_extension(filename,extension):
    """Check whether ``filename`` has the given extension (case-sensitive).

    Parameters
    ----------
    filename  : str
    extension : str
        With or without a leading dot (both forms are accepted).

    Returns
    -------
    bool
    """
    _,ext = split_ext(filename)
    if( extension[0] == '.' ):
        return ext == extension
    else:
        return ext == '.'+extension

def force_extension(filename,extension):
    """Return ``filename`` with its extension replaced by ``extension``.

    Parameters
    ----------
    filename  : str
    extension : str
        With or without a leading dot (both forms are accepted).

    Returns
    -------
    str
        Path with the new extension.
    """
    base,ext = split_ext(filename)
    new_ext = extension
    if new_ext[0] != '.':
        new_ext = '.' + extension
    return base + new_ext

###########################################

def time_now():
    """Return the current local date and time.

    Returns
    -------
    datetime.datetime
    """
    return datetime.datetime.now()

###########################################

def create_sphere(r,N,center=None):
    """Create a soft spherical mask of radius ``r`` in a cube of side ``N``.

    The mask value at each voxel is ``clip(r - radius, 0, 1)``, giving a
    smooth 1-pixel-wide transition at the sphere boundary.

    Parameters
    ----------
    r : float
        Sphere radius in pixels.
    N : int
        Side length of the output cube.
    center : array-like of 3 floats, optional
        Voxel coordinates ``(z, y, x)`` of the sphere centre.  ``None``
        (default) places it at the geometric centre ``(N//2, N//2, N//2)``,
        reproducing the original behaviour.  Use this to place a mask at an
        arbitrary location (e.g. a tile centre in local processing).

    Returns
    -------
    ndarray, shape (N, N, N), float32
        Soft spherical mask; 1 inside, 0 outside, linear transition at edge.
    """
    M = N//2
    if center is None:
        center = (M, M, M)
    a0 = np.arange(N) - center[0]
    a1 = np.arange(N) - center[1]
    a2 = np.arange(N) - center[2]
    x0, x1, x2 = np.meshgrid(a0, a1, a2, indexing='ij')
    rad = np.sqrt( x0**2 + x1**2 + x2**2 )
    return np.float32((r-rad).clip(0,1))

###########################################

def bin_vol(vol,bin_level):
    """Low-pass filter and downsample a volume by a power of two.

    Applies a low-pass filter at the new Nyquist frequency before
    downsampling to prevent aliasing.

    Parameters
    ----------
    vol       : ndarray, shape (N, N, N)
        Input volume.
    bin_level : int
        Downsampling factor as a power of two.  bin_level=1 halves each
        dimension; bin_level=2 quarters it, etc.

    Returns
    -------
    ndarray, float32
        Downsampled volume of shape (N//s, N//s, N//s) where s = 2**bin_level.
    """
    s = (2**bin_level)
    v = bandpass(vol,vol.shape[0]//(2*s)-1)
    v = v[::s,::s,::s]
    return np.float32(v)

###########################################
# Rotations. SUSAN ZYZ (euZYZ): R = Rz(eu0) Ry(eu1) Rz(eu2), R maps the reference to the tomogram.
# Dynamo / ArtiaX (euDYN, tdrot / tilt / narot = phi / the / psi): R = Rz(eu2) Rx(eu1) Rz(eu0).
# RELION (euREL, rot / tilt / psi): R = Rz(-psi) Ry(-tilt) Rz(-rot).
# dtype: float64 only for float64 arrays (or a float64 out); anything else (lists, ints, float32) is float32.

def _as_real(x, dtype=None):
    if dtype is None:
        dtype = np.float64 if isinstance(x, np.ndarray) and x.dtype == np.float64 else np.float32
    return np.asarray(x, dtype)

def _rot_in(x, n, degrees, dtype):
    x = _as_real(x, dtype)
    if degrees:
        x = np.deg2rad(x)
    if x.shape[-n:] != (3,)*n:
        raise ValueError('expected shape (..., %s), got %s' % (', '.join(['3']*n), x.shape))
    return np.ascontiguousarray(x)

def _rot_out(out, shape, dtype):
    if out is None:
        return np.empty(shape, dtype)
    if out.shape != shape or out.dtype != dtype or not out.flags.c_contiguous:
        raise ValueError('out must be C-contiguous %s with shape %s' % (np.dtype(dtype).name, shape))
    return out

def _eu_rotm(kernel, eu, degrees, out):
    e = _rot_in(eu, 1, degrees, None if out is None else out.dtype)
    R = _rot_out(out, e.shape + (3,), e.dtype)
    kernel(e.reshape(-1,3), R.reshape(-1,3,3))
    return R

def euZYZ_to_rotm(eu, degrees=False, out=None):
    """SUSAN ZYZ angles ``(..., 3)`` to rotation matrices ``(..., 3, 3)``.

    ``out``: preallocated C-contiguous float32 / float64 array, filled and returned.
    For single calls in tight loops :func:`euZYZ_rotm` (preallocated, float32) is faster.
    """
    return _eu_rotm(_euZYZ_to_rotm_n, eu, degrees, out)

def euDYN_to_rotm(eu, degrees=False, out=None):
    """Dynamo / ArtiaX ZXZ angles (phi, the, psi) ``(..., 3)`` to rotation matrices ``(..., 3, 3)``."""
    return _eu_rotm(_euDYN_to_rotm_n, eu, degrees, out)

def rotm_to_euZYZ(R, degrees=False, out=None):
    """Rotation matrices ``(..., 3, 3)`` to SUSAN ZYZ angles ``(..., 3)``, beta in [0, pi].

    At gimbal lock (``abs(R22)`` within 1e-6 of 1) the in-plane angle goes to slot 2 and slot 0 is 0, as the C++ engine.
    """
    M = _rot_in(R, 2, False, None if out is None else out.dtype)
    e = _rot_out(out, M.shape[:-1], M.dtype)
    _rotm_to_euZYZ_n(M.reshape(-1,3,3), e.reshape(-1,3))
    if degrees:
        np.rad2deg(e, out=e)
    return e

def _wrap_angle(a, degrees):
    h = 180.0 if degrees else np.pi
    return a - 2*h*np.ceil((a - h)/(2*h))

def _zyz_canonical(a, b, g, degrees):
    """Same rotation with beta >= 0: Rz(a) Ry(-b) Rz(g) = Rz(a+180) Ry(b) Rz(g+180); angles wrapped to (-180, 180]."""
    h = 180.0 if degrees else np.pi
    b = _wrap_angle(b, degrees)
    neg = b < 0
    a, b, g = np.where(neg, a + h, a), np.abs(b), np.where(neg, g + h, g)
    return np.concatenate((_wrap_angle(a, degrees), b, _wrap_angle(g, degrees)), -1)

def _eu_split(eu):
    e = _as_real(eu)
    if e.shape[-1] != 3:
        raise ValueError('expected shape (..., 3), got %s' % (e.shape,))
    return e[...,0:1], e[...,1:2], e[...,2:3]

def euZYZ_to_euDYN(eu, degrees=False):
    """SUSAN ZYZ (alpha, beta, gamma) to Dynamo / ArtiaX (phi, the, psi) = (gamma - 90, beta, alpha + 90).

    Closed form, no matrices; the input is first taken to beta >= 0, results wrapped to (-180, 180] (deg or rad).
    """
    q = 90.0 if degrees else np.pi/2
    a, b, g = _eu_split(_zyz_canonical(*_eu_split(eu), degrees))
    return _zyz_canonical(g - q, b, a + q, degrees)

def euDYN_to_euZYZ(eu, degrees=False):
    """Dynamo / ArtiaX (phi, the, psi) to SUSAN ZYZ (alpha, beta, gamma) = (psi - 90, the, phi + 90), beta >= 0."""
    q = 90.0 if degrees else np.pi/2
    phi, the, psi = _eu_split(eu)
    return _zyz_canonical(psi - q, the, phi + q, degrees)

def euZYZ_to_euREL(eu, degrees=False):
    """SUSAN ZYZ (alpha, beta, gamma) to RELION (rot, tilt, psi) = (180 - gamma, beta, 180 - alpha), tilt in [0, 180]."""
    h = 180.0 if degrees else np.pi
    a, b, g = _eu_split(_zyz_canonical(*_eu_split(eu), degrees))
    return np.concatenate((_wrap_angle(h - g, degrees), b, _wrap_angle(h - a, degrees)), -1)

def euREL_to_euZYZ(eu, degrees=False):
    """RELION (rot, tilt, psi) to SUSAN ZYZ (alpha, beta, gamma) = (180 - psi, tilt, 180 - rot), beta >= 0."""
    h = 180.0 if degrees else np.pi
    rot, tilt, psi = _eu_split(eu)
    return _zyz_canonical(h - psi, tilt, h - rot, degrees)

def euZYZ_flip_hand(eu, degrees=False):
    """Angles of M R M, M = diag(1, 1, -1) (z mirror of the reference and the tomogram): (alpha + 180, beta, gamma + 180).

    Angles only: flipping a particle set also needs z -> -z of the positions and shifts, and the reference flipped in z.
    """
    h = 180.0 if degrees else np.pi
    a, b, g = _eu_split(eu)
    return _zyz_canonical(a + h, b, g + h, degrees)

###########################################

class RunningStats:
    """Min, max, mean and std of values seen in chunks (Chan et al. merge of per-chunk moments, float64).

    Example: one accumulator per volume written by :func:`susan.io.mrc.write_slices`, then
    ``susan.io.mrc.set_statistics(filename, stats=rs.stats())``.
    """
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0
        self.min, self.max = np.inf, -np.inf

    def add(self, values):
        """Add the finite values of an array (any shape)."""
        v = np.asarray(values)
        if np.issubdtype(v.dtype, np.floating):
            ok = np.isfinite(v)
            if not ok.all():
                v = v[ok]
        if v.size == 0:
            return self
        n_b = v.size
        mean_b = v.mean(dtype=np.float64)
        m2_b = float(v.var(dtype=np.float64))*n_b
        n = self.n + n_b
        d = mean_b - self.mean
        self.mean += d*n_b/n
        self.m2 += m2_b + d*d*self.n*n_b/n
        self.n = n
        self.min = min(self.min, float(v.min()))
        self.max = max(self.max, float(v.max()))
        return self

    def stats(self):
        """(min, max, mean, std) float32, population std; zeros when nothing was added."""
        if self.n == 0:
            return np.zeros(4, np.float32)
        return np.array((self.min, self.max, self.mean, np.sqrt(self.m2/self.n)), np.float32)

###########################################

def local_maxima(vol, threshold):
    """Voxels of a 3D volume at or above ``threshold`` that are >= their 26 neighbours (ties kept; NaN never).

    Returns
    -------
    numpy.ndarray, (N, 3) int32
        z, y, x of the maxima, in raster order.
    """
    v = np.ascontiguousarray(vol,dtype=np.float32)
    if v.size and np.isnan(v.max()):                  # max propagates NaN without a temporary
        v = np.where(np.isnan(v),np.float32(-np.inf),v)
    return _local_maxima_cy(v,np.float32(threshold))

###########################################

def suppress_peaks(zyx, shape, radius, max_peaks=None):
    """Greedy non-maximum suppression of peaks on a voxel grid.

    Parameters
    ----------
    zyx : array_like, (N, 3) int
        Peak voxels (z, y, x), sorted by decreasing score.
    shape : tuple of int
        Grid shape (Z, Y, X).
    radius : float
        A peak is dropped when an already kept one lies within this distance
        (Euclidean, inclusive), in voxels.
    max_peaks : int, optional
        Stop after this many kept peaks.

    Returns
    -------
    numpy.ndarray of int32
        Indices into ``zyx`` of the kept peaks, in order.
    """
    r = int(np.floor(radius))
    g = np.arange(-r,r+1)
    d = np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)
    offs = np.ascontiguousarray(d[(d**2).sum(1) <= radius**2],dtype=np.int32)
    return _suppress_peaks_cy(np.ascontiguousarray(zyx,dtype=np.int32),offs,int(shape[0]),int(shape[1]),int(shape[2]),
                              -1 if max_peaks is None else int(max_peaks))

###########################################

def bin_frame_shape(H, W, scale):
    """Return the (H_b, W_b) shape that :func:`bin_frame` would produce."""
    return _bin_frame_shape_cy(int(H), int(W), float(scale))

def bin_frame(in_frame, scale, out_frame=None):
    """Area-weighted downsample of a single 2-D frame by a float ``scale``.

    Output dimensions are ``ceil(H/scale)`` and ``ceil(W/scale)``.  The window
    offset ``(N - N_b*scale)/2 - (scale-1)/2`` keeps the sampling origin on
    SUSAN's pixel-centre convention (input index ``i`` at coordinate ``i``,
    tomogram centre at ``stk_center = N/2``), so the same particle position
    projects to the same physical point across binning levels.  Preserving the
    geometric box-edge centre instead would shift binned content by
    ``(scale-1)/2`` input pixels and blur the reconstruction across tilts.

    Edge bins extend past the input boundary; out-of-bounds contributions are
    skipped and each output pixel is normalised by the actual in-bounds
    weight, so no artificial padding is introduced.

    Parameters
    ----------
    in_frame  : ndarray, shape (H, W)
        Input frame; converted to contiguous float32 if needed.
    scale     : float, > 1.0
        Downsampling factor (input pixels per output pixel).
    out_frame : ndarray, optional
        Pre-allocated output buffer of shape ``(ceil(H/scale), ceil(W/scale))``,
        dtype float32, contiguous.  Allocated internally if not given.

    Returns
    -------
    ndarray, float32, shape (ceil(H/scale), ceil(W/scale))
        The downsampled frame.
    """
    if scale <= 1.0:
        raise ValueError("scale must be > 1.0")
    in_frame = np.ascontiguousarray(in_frame, dtype=np.float32)
    if in_frame.ndim != 2:
        raise ValueError("in_frame must be 2-D")
    H_b, W_b = _bin_frame_shape_cy(in_frame.shape[0], in_frame.shape[1], float(scale))
    if out_frame is None:
        out_frame = np.empty((H_b, W_b), dtype=np.float32)
    elif out_frame.shape != (H_b, W_b) or out_frame.dtype != np.float32 \
         or not out_frame.flags['C_CONTIGUOUS']:
        raise ValueError(
            "out_frame must be C-contiguous float32 of shape (%d, %d)"
            % (H_b, W_b)
        )
    _bin_frame_cy(out_frame, in_frame, float(scale))
    return out_frame

###########################################

def mask_diameter(mask_file, threshold=0.5):
    """Estimate the particle diameter in pixels from a soft mask MRC file.

    The diameter is that of the sphere whose volume equals the volume of mask
    voxels above *threshold*.  Returning pixels (not Angstroms).

    Parameters
    ----------
    mask_file : str
        Path to the mask MRC file.
    threshold : float, optional
        Voxel values above this level are considered 'inside' the mask.
        Default 0.5 works for all standard soft masks.

    Returns
    -------
    float
        Equivalent-sphere diameter in pixels.
    """
    mask, _ = mrc.read(mask_file)
    n_inside    = float(np.sum(mask > threshold))
    # V_pix = n_inside voxels  →  D_pix = 2·(3·V/(4π))^(1/3)
    diameter_px = 2.0 * (3.0 * n_inside / (4.0 * np.pi)) ** (1.0 / 3.0)
    return diameter_px

###########################################

def angular_step_from_fsc(fsc_fpix):
    """Angular step from an FSC resolution in Fourier pixels.

    Returns the angle subtended by one Fourier pixel at the resolution shell
    ``fsc_fpix``::

        Δθ = atan2(1, fsc_fpix)   [degrees]

    This is the smallest orientation change that moves the projected signal
    by one pixel at the resolution limit — i.e. the Nyquist angular step for
    the given resolution.  No pixel size or particle diameter is needed.

    Parameters
    ----------
    fsc_fpix : int or float
        Resolution in Fourier pixels as returned by ``fsc_analyse``.

    Returns
    -------
    float
        Suggested angular step in degrees.
    """
    if fsc_fpix <= 0:
        return float('inf')
    return float(np.degrees(np.arctan2(1.0, float(fsc_fpix))))

###########################################

def dose_from_fsc(fsc, apix, freq_range=(0.1, 0.8), fsc_min=0.1):
    """Estimate effective dose from the Guinier slope of the FSC curve.

    The ExpFilt dose is applied in reconstruction as exp(−s²·dose/4), where s
    is in 1/Å.  In the intermediate frequency range the FSC decays as the same
    Gaussian envelope, so fitting ln(FSC) vs s² gives slope = −dose/4, and:

        dose = −4 · d(ln FSC)/d(s²)

    The result can be used to set ``ptcls.def_ExFl``.

    Parameters
    ----------
    fsc : array_like
        FSC curve as returned by ``fsc_get``.  Assumed to have n shells
        spanning a box of side 2(n-1), i.e. shell k → s = k / (2(n-1)·apix),
        matching ``fsc_get`` and ``fsc_analyse``.
    apix : float
        Pixel size in Angstroms.
    freq_range : tuple of float
        (low, high) as fractions of Nyquist over which to fit.  The default
        (0.1, 0.8) covers the Guinier decay while stopping before the
        noise-dominated tail.
    fsc_min : float
        Minimum FSC value included in the fit.  Shells at or below the noise
        floor would bias the slope.  Default 0.1.

    Returns
    -------
    float
        Effective dose in Å² consistent with the ExpFilt convention.
        Returns NaN if the fit cannot be performed.
    """
    fsc   = np.asarray(fsc, dtype=np.float64)
    n     = len(fsc)
    if n < 2:
        return float('nan')
    box   = 2*(n-1)
    s_nyq = 1.0 / (2.0 * float(apix))
    s     = np.arange(n) / (box * float(apix))   # shell k → s = k/(box·apix); s[n-1] = s_nyq
    s2    = s * s

    lo, hi = freq_range
    mask   = (s >= lo * s_nyq) & (s <= hi * s_nyq) & (fsc > fsc_min)
    if mask.sum() < 3:
        return float('nan')

    slope, _ = np.polyfit(s2[mask], np.log(fsc[mask]), 1)
    return -4.0 * slope   # dose = −4 · slope  (matches exp(−s²·dose/4) convention)

###########################################

def ssnr_from_fsc(fsc,apix,th_list=(0.5,0.143),n_eff=None,fallback=True):
    """Estimate the ad-hoc SSNR parameters (S, F) from an FSC curve.

    SUSAN models the spectral SNR as (see :class:`susan.utils.datatypes.ssnr`)

    .. math::
        SSNR(s) = 10^{3S} \\cdot e^{-100 F s}, \\quad s \\text{ in } 1/\\text{\\AA}

    so :math:`\\ln SSNR` is linear in *s* and two points determine it.  The
    two anchors are taken from the FSC itself, converting each threshold *t*
    to the map SSNR it corresponds to, :math:`SSNR = 2t/(1-t)`:

    .. math::
        F = \\frac{\\ln(q_1/q_2)\\,(box \\cdot apix)}{100\\,(r_2-r_1)}, \\quad
        S = \\frac{\\ln q_1 + \\ln(q_1/q_2)\\, r_1/(r_2-r_1)}{3 \\ln 10}

    with :math:`r_i` the crossing radii in Fourier pixels and
    :math:`q_i = 2t_i/(1-t_i)`.  Note that *S* depends only on the ratio
    :math:`r_1/(r_2-r_1)` and so is independent of the pixel size; *F* scales
    with ``box*apix``.

    The two-anchor solve is used rather than a least-squares fit because the
    applied weight, ``SSNR/(1+SSNR)``, saturates at 0 and 1: only the location
    and sharpness of the turnover matter, and those are what the anchors fix.

    Parameters
    ----------
    fsc : array_like
        FSC curve as returned by :func:`fsc_get` (``n = box//2 + 1`` shells,
        so the box side is ``2*(n-1)``).
    apix : float
        Pixel size in Angstroms of the maps the FSC was computed from.
        Needed for *F*; *S* does not depend on it.
    th_list : sequence of two float, optional
        The two FSC anchors, in decreasing order.  Default ``(0.5, 0.143)``.
    n_eff : float or None, optional
        Effective number of independent 2D measurements contributing to the
        map, roughly ``n_particles * n_tilts`` (times the symmetry order; use
        ``sum(prj_w)`` in place of ``n_tilts`` if the weights are not all 1).
        The FSC measures the SSNR of the *map*, while the model is defined as
        the SSNR of a *single projection*, so ``S`` is reduced by
        ``log10(n_eff)/3`` (``F`` is unchanged).  Pass it when the result is
        destined for the substack whitening or the reconstruction Wiener
        filter, both of which apply the SSNR once per projection.  ``None``
        (default) returns the map SSNR unconverted.

        Note that with ``n_eff=None`` the returned ``S`` is always positive
        (every term of its formula is, as long as ``th_list[0] > 1/3``), so
        the ``10^(3S) > 1`` gate in the C++ ``radial_frc_acc`` always engages.
        Applying the conversion can push ``S`` below 0 on a low-SSNR dataset,
        which that gate reads as "disabled" and silently reverts to pure
        whitening.
    fallback : bool, optional
        What to do when the requested anchors are not both reached.  Default
        True, which walks down this ladder:

        1. Both ``th_list`` crossings usable — solve directly.
        2. Only ``th_list[0]`` crossed — re-anchor on
           ``((1+th_list[0])/2, th_list[0])``, i.e. ``(0.75, 0.5)`` for the
           defaults.  The estimate is then extrapolated past the data, and a
           warning is issued.
        3. Neither crossed — the map is Nyquist-limited rather than
           SNR-limited.  Anchor on the curve itself (first shell below 0.99
           and the outermost shell) so the taper follows the FSC value at
           Nyquist.  It is correspondingly mild, tending to no taper at all
           as the FSC flattens.  A warning is issued.

        Set False to get ``nan`` instead of any fallback.

    Returns
    -------
    datatypes.ssnr
        Named tuple with fields ``S`` and ``F``.

        Both fields are ``nan`` if no usable pair of anchors exists: the
        crossings are out of order or coincident, the first anchor sits at
        shell 0, the curve has fewer than 2 shells, or ``fallback`` is False
        and the requested anchors were not both reached.  Check with
        ``math.isnan(rslt.F)`` before use.

    Raises
    ------
    ValueError
        If ``th_list`` does not hold exactly two decreasing values in (0, 1),
        or if ``apix`` is not positive.
    """
    fsc = np.asarray(fsc,dtype=np.float64)

    th_list = np.atleast_1d(np.asarray(th_list,dtype=np.float64))
    if th_list.size != 2:
        raise ValueError('ssnr_from_fsc needs exactly 2 thresholds (the two anchors).')
    t1,t2 = float(th_list[0]),float(th_list[1])
    if not (0.0 < t2 < t1 < 1.0):
        raise ValueError('The thresholds must satisfy 0 < th_list[1] < th_list[0] < 1.')
    if not (float(apix) > 0.0):
        raise ValueError('apix must be larger than 0.')
    if n_eff is not None and not (float(n_eff) > 0.0):
        raise ValueError('n_eff must be larger than 0 (or None to skip the conversion).')
    if fsc.size < 2:
        return datatypes.ssnr(float('nan'),float('nan'))

    def _q(t):                       # FSC threshold -> SSNR of the map
        t = min(float(t),1.0-1e-6)   # clamp: FSC == 1 would give an infinite SSNR
        return 2.0*t/(1.0-t)

    r1,r2 = fsc_get_fpix(fsc,(t1,t2),interp=True)
    q1,q2 = _q(t1),_q(t2)

    ok1 = bool(np.isfinite(r1)) and (r1 > 0.0)
    ok2 = bool(np.isfinite(r2))

    if ok1 and ok2 and (r2 > r1):
        pass                         # level 1: both requested anchors usable
    elif not fallback:
        return datatypes.ssnr(float('nan'),float('nan'))
    elif ok1:
        # Level 2: the outer anchor was never reached, but the inner one was.
        # Move both anchors up: t1 becomes the FSC halfway between 1 and t1
        # (0.75 for the default t1 = 0.5) and the old t1 becomes the outer one.
        t1b,t2b = 0.5*(1.0+t1),t1
        r1,r2   = fsc_get_fpix(fsc,(t1b,t2b),interp=True)
        q1,q2   = _q(t1b),_q(t2b)
        if (not np.isfinite(r1)) or (not np.isfinite(r2)) or (r2 <= r1):
            return datatypes.ssnr(float('nan'),float('nan'))
        _warn('ssnr_from_fsc: FSC never reaches %g; anchoring on (%g, %g) instead.'%(t2,t1b,t2b))
    else:
        # Level 3: not even the inner anchor was reached, so the map is
        # Nyquist-limited rather than SNR-limited.  Anchor on the curve
        # itself: the first shell safely below 1 and the outermost shell.
        # The taper this yields is set by the FSC value at Nyquist, and is
        # correspondingly mild (it tends to no taper as the FSC flattens).
        usable = np.argwhere(fsc < 0.99)
        if usable.size == 0:
            return datatypes.ssnr(float('nan'),float('nan'))
        r1,r2  = float(usable[0,0]),float(fsc.size-1)
        q1,q2  = _q(fsc[int(r1)]),_q(fsc[-1])
        if r2 <= r1:
            return datatypes.ssnr(float('nan'),float('nan'))
        _warn('ssnr_from_fsc: FSC never reaches %g; anchoring on the curve '
              '(shells %d and %d, FSC %.3f and %.3f). The taper will be mild.'
              %(t1,int(r1),int(r2),fsc[int(r1)],fsc[-1]))

    # q1 == q2 (a flat FSC) is fine and yields F = 0, i.e. no taper.  A
    # non-positive SSNR carries no information, and q1 < q2 would mean the
    # SSNR rises with frequency; neither is a usable anchor pair.
    if (not (q1 > 0.0)) or (not (q2 > 0.0)) or (q1 < q2):
        return datatypes.ssnr(float('nan'),float('nan'))

    lq  = np.log(q1/q2)
    box = 2*(fsc.size-1)
    F   = lq*(box*float(apix))/(100.0*(r2-r1))
    S   = (np.log(q1) + lq*r1/(r2-r1))/(3.0*np.log(10.0))

    if n_eff is not None:
        S -= np.log10(float(n_eff))/3.0

    return datatypes.ssnr(float(S),float(F))

###########################################

def is_odd(v):
    """Check whether an integer is odd.

    Parameters
    ----------
    v : int

    Returns
    -------
    bool
        True if ``v`` is odd, False otherwise.
    """
    return int(v) % 2 == 1

def is_even(v):
    """Check whether an integer is even.

    Parameters
    ----------
    v : int

    Returns
    -------
    bool
        True if ``v`` is even, False otherwise.
    """
    return int(v) % 2 == 0
