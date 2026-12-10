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

import inspect  as _inspect
import warnings as _warnings
from os.path import exists as _file_exists

import numpy as _np

import susan.data  as _ssa_data
import susan.utils as _ssa_utils
from susan.utils._functions import _apply_fourier_rad_wgt
from susan.io.mrc import read  as _mrc_read
from susan.io.mrc import write as _mrc_write

MODES       = ('map', 'map_halves', 'halves')
CROP_FILLS  = ('solvent', 'zero')
PREWHITENS  = (None, 'cfsc')
FOM_WEIGHTS = ('fom', 'sqrt_fsc')


def raw_name(map_file: str) -> str:
    """``map_class001.mrc`` -> ``map_class001.raw.mrc``."""
    return map_file[:-4] + '.raw.mrc' if map_file.endswith('.mrc') else map_file + '.raw'


def fom_weight(fsc, half: int, kind: str = 'fom') -> _np.ndarray:
    """Radial FOM weight from an FSC curve; ``f = clip(FSC, 0, 1)``.

    ``'fom'``: ``sqrt(f)`` on a half map (``half`` 1 or 2), ``sqrt(2 f / (1 + f))`` on the full map
    (``half`` 0); the denominator is in [1, 2].  ``'sqrt_fsc'``: ``sqrt(f)`` on every map.
    """
    if kind not in FOM_WEIGHTS:
        raise ValueError('FOM weight must be one of %s (got %r)' % (FOM_WEIGHTS, kind))
    f = _np.clip(_np.asarray(fsc, dtype=_np.float64), 0.0, 1.0)
    if kind == 'fom' and half == 0:
        f = 2.0 * f / (1.0 + f)
    return _np.sqrt(f).astype(_np.float32)


class MapContext:
    """What a denoiser knows about the volume it is given.

    Attributes
    ----------
    fsc : numpy.ndarray
        FSC of the raw half maps (``box // 2 + 1`` shells, masked with the reference mask).
    pix_size : float
        Pixel size in Angstroms.
    ref_index : int
        0-based reference (class) index.
    n_refs : int
        Number of references.
    half : int
        0 the full map, 1 or 2 a half map.
    noise_std : float
        Noise standard deviation of this volume, from the raw half difference inside the mask:
        ``std(h1 - h2) / 2`` for the full map, ``std(h1 - h2) / sqrt(2)`` for a half.
    mask : numpy.ndarray or None
        Reference mask, cropped like the volume given to :meth:`MapDenoiser.apply`.
    raw : numpy.ndarray
        Raw (not denoised) full-box volume of this target.
    prj, cur, prv
        Project and iteration files when called from a project; ``None`` otherwise.
    """

    def __init__(self, **kw):
        self.fsc = None
        self.pix_size = 1.0
        self.ref_index = 0
        self.n_refs = 1
        self.half = 0
        self.noise_std = 0.0
        self.mask = None
        self.raw = None
        self.prj = self.cur = self.prv = None
        for k, v in kw.items():
            setattr(self, k, v)


class MapDenoiser:
    """Base class of the map denoisers called by :class:`~susan.project.SubtomoAvg` after the FSC.

    Set it as ``mngr.map_denoiser``.  Each iteration :meth:`__call__` (not overridden) keeps raw copies of
    the maps (``map_classNNN.raw.mrc``, halves too), calls :meth:`prepare` once, then for every reference
    and every volume selected by :attr:`mode`: sign flip (:attr:`invert`), crop (:attr:`crop_pad`),
    :meth:`apply`, pad back (:attr:`crop_fill`), sign flip back, :attr:`prewhiten`; MACE (:attr:`rho`);
    finally :meth:`release`.  The FSC and the resolution of the iteration always come from the raw maps.

    Subclasses implement :meth:`apply` and optionally :meth:`prepare`, :meth:`release` and set
    :attr:`last_summary` (stored in the history entry).

    Attributes
    ----------
    mode : str
        ``'map'`` (default): the full map only; ``'map_halves'``: the full map and both halves;
        ``'halves'``: each half, and the full map becomes ``(h1 + h2) / 2``.
    invert : bool
        Flip the sign before :meth:`apply` and back after it.  Default: ``False``.
    crop_pad : int or None
        Crop to the bounding box of the reference mask plus this many voxels before :meth:`apply`.
        ``None`` (default): the full box.
    crop_fill : str
        Value outside the crop: ``'solvent'`` (default), the mean of the denoised crop outside the mask;
        ``'zero'``.
    prewhiten : None, 'cfsc' or callable
        Radial weight measured on the raw volume and divided out of the output
        (:func:`~susan.utils.apply_spectral_weight`).  ``'cfsc'``:
        :func:`~susan.utils.spectral_weight_CFSC`; a callable ``f(raw, ctx) -> weight (box // 2 + 1,)``.
        Default: ``None``.
    rho : float
        MACE consensus weight in ``(0, 1]``; ``< 1`` only with ``mode = 'map'``: the denoiser sees
        ``V + U``, the map becomes ``rho V + (1 - rho) D(V + U)`` and the residual ``U`` is kept in
        ``map_classNNN.residual.mrc``.  Default: ``1``.
    verbose : bool
        Print one line per volume.  Default: ``True``.
    last_summary : dict or None
        Summary of the last call, stored in the iteration history.
    """

    def __init__(self):
        self.mode = 'map'
        self.invert = False
        self.crop_pad = None
        self.crop_fill = 'solvent'
        self.prewhiten = None
        self.rho = 1.0
        self.verbose = True
        self.last_summary = None

    # ------------------------------------------------------------------ overridables

    def prepare(self, prj, cur, prv):
        """Called once per iteration before any :meth:`apply` (training, for learned denoisers)."""
        pass

    def apply(self, vol: _np.ndarray, ctx: MapContext) -> _np.ndarray:
        """Denoise one volume (cropped when :attr:`crop_pad` is set); return an array of the same shape."""
        raise NotImplementedError

    def release(self):
        """Called at the end of every :meth:`__call__` (free GPU memory)."""
        pass

    # ------------------------------------------------------------------ checks

    def _check(self):
        if self.mode not in MODES:
            raise ValueError('mode must be one of %s (got %r)' % (MODES, self.mode))
        if self.crop_fill not in CROP_FILLS:
            raise ValueError('crop_fill must be one of %s (got %r)' % (CROP_FILLS, self.crop_fill))
        if not (callable(self.prewhiten) or self.prewhiten in PREWHITENS):
            raise ValueError("prewhiten must be None, 'cfsc' or a callable (got %r)" % (self.prewhiten,))
        if not (0.0 < float(self.rho) <= 1.0):
            raise ValueError('rho must be in (0, 1] (got %g)' % self.rho)
        if self.rho < 1.0 and self.mode != 'map':
            raise ValueError("rho < 1 (MACE) needs mode = 'map' (got %r)" % self.mode)
        if self.crop_pad is not None and int(self.crop_pad) < 0:
            raise ValueError('crop_pad must be None or >= 0 (got %r)' % self.crop_pad)

    # ------------------------------------------------------------------ one volume

    @staticmethod
    def crop_box(mask: _np.ndarray, pad: int):
        """Slices of the bounding box of ``mask > 0`` grown by ``pad`` voxels (clipped to the box)."""
        pts = _np.nonzero(mask > 0)
        if pts[0].size == 0:
            raise ValueError('The mask is empty: no crop box')
        return tuple(slice(max(0, int(p.min()) - pad), min(n, int(p.max()) + pad + 1))
                     for p, n in zip(pts, mask.shape))

    def _weight(self, ctx: MapContext):
        if self.prewhiten is None:
            return None
        if self.prewhiten == 'cfsc':
            return _ssa_utils.spectral_weight_CFSC(ctx.raw)
        return _np.asarray(self.prewhiten(ctx.raw, ctx), dtype=_np.float32)

    def process(self, vol: _np.ndarray, ctx: MapContext) -> _np.ndarray:
        """Run one volume through invert, crop, :meth:`apply`, fill, invert back and prewhiten."""
        w = self._weight(ctx)
        x = -vol if self.invert else vol
        full_mask = ctx.mask
        if self.crop_pad is not None:
            if full_mask is None:
                raise ValueError('crop_pad needs a reference mask')
            box = self.crop_box(full_mask, int(self.crop_pad))
            ctx.mask = full_mask[box]
            try:
                y = _np.asarray(self.apply(_np.ascontiguousarray(x[box]), ctx), dtype=_np.float32)
            finally:
                ctx.mask = full_mask
            if y.shape != x[box].shape:
                raise ValueError('%s.apply changed the volume shape' % type(self).__name__)
            fill = 0.0
            if self.crop_fill == 'solvent':
                out = full_mask[box] <= 0
                fill = float(y[out].mean()) if out.any() else 0.0
            z = _np.full(x.shape, fill, dtype=_np.float32)
            z[box] = y
            y = z
        else:
            y = _np.asarray(self.apply(x, ctx), dtype=_np.float32)
            if y.shape != x.shape:
                raise ValueError('%s.apply changed the volume shape' % type(self).__name__)
        if self.invert:
            y = -y
        if w is not None:
            y = _ssa_utils.apply_spectral_weight(y, w)
        return y.astype(_np.float32)

    # ------------------------------------------------------------------ the hook

    def __call__(self, prj, cur, prv):
        """Denoise the maps of iteration ``cur`` in place (raw copies kept); called by the project."""
        self._check()
        if self.prewhiten == 'cfsc' and getattr(getattr(prj, 'aligner', None), 'cc_type', None) == 'cfsc':
            _warnings.warn("prewhiten='cfsc' with aligner.cc_type='cfsc' whitens the reference twice",
                           stacklevel=2)
        refs = _ssa_data.Reference(cur.reference)
        self.last_summary = None
        try:
            # the raw copies first, so prepare() and every reference read the same raw data
            for i in range(refs.n_refs):
                for f in (refs.ref[i], refs.h1[i], refs.h2[i]):
                    v, apix = _mrc_read(f)
                    _mrc_write(v, raw_name(f), apix)
            self.prepare(prj, cur, prv)
            for i in range(refs.n_refs):
                self._denoise_reference(refs, i, prj, cur, prv)
        finally:
            self.release()

    def _denoise_reference(self, refs, i, prj, cur, prv):
        f_map, f_h1, f_h2 = refs.ref[i], refs.h1[i], refs.h2[i]
        vol, apix = _mrc_read(raw_name(f_map))
        h1, _ = _mrc_read(raw_name(f_h1))
        h2, _ = _mrc_read(raw_name(f_h2))
        msk = None
        if refs.msk[i] and _file_exists(refs.msk[i]):
            msk, _ = _mrc_read(refs.msk[i])
        fsc = _ssa_utils.fsc_get(h1, h2, msk)
        d = h1 - h2
        sd = float(d[msk > 0].std()) if msk is not None and _np.any(msk > 0) else float(d.std())
        base = dict(fsc=fsc, pix_size=float(_np.ravel(apix)[0]), ref_index=i, n_refs=refs.n_refs,
                    mask=msk, prj=prj, cur=cur, prv=prv)
        ctx = lambda half, raw: MapContext(half=half, raw=raw, noise_std=sd / (2.0 if half == 0 else _np.sqrt(2.0)),
                                           **base)
        tag = '    - Reference %2d' % (i + 1)
        if self.mode == 'halves':
            o1 = self.process(h1, ctx(1, h1))
            o2 = self.process(h2, ctx(2, h2))
            _mrc_write(o1, f_h1, apix)
            _mrc_write(o2, f_h2, apix)
            _mrc_write(((o1 + o2) / 2.0).astype(_np.float32), f_map, apix)
            self._log(tag, 'halves, map = (h1 + h2) / 2')
            return
        if self.mode == 'map_halves':
            _mrc_write(self.process(h1, ctx(1, h1)), f_h1, apix)
            _mrc_write(self.process(h2, ctx(2, h2)), f_h2, apix)
        if self.rho < 1.0:
            f_res = f_map[:-4] + '.residual.mrc'
            prv_res = (prv.ite_dir + _basename(f_res)) if prv is not None and prv.ite_dir else ''
            U = _mrc_read(prv_res)[0] if prv_res and _file_exists(prv_res) else _np.zeros_like(vol)
            prior = self.process(vol + U, ctx(0, vol))
            cons = (self.rho * vol + (1.0 - self.rho) * prior).astype(_np.float32)
            _mrc_write((U + vol - cons).astype(_np.float32), f_res, apix)
            _mrc_write(cons, f_map, apix)
            self._log(tag, 'map, MACE rho %g' % self.rho)
        else:
            _mrc_write(self.process(vol, ctx(0, vol)), f_map, apix)
            self._log(tag, self.mode)

    def _log(self, tag, what):
        if self.verbose:
            print('%s: %s (%s).' % (tag, type(self).__name__, what))


def _basename(f):
    return f.replace('\\', '/').rsplit('/', 1)[-1]


class Spectral(MapDenoiser):
    """FOM weighting from the FSC of the raw half maps (replaces ``map_filter_fsc = apply_FOM``).

    Parameters
    ----------
    weight : str
        ``'fom'`` (default): matched to the volume, ``sqrt(f)`` on a half and ``sqrt(2 f / (1 + f))`` on
        the full map; ``'sqrt_fsc'``: ``sqrt(f)`` on every volume (as :func:`~susan.utils.apply_FOM`);
        ``f = clip(FSC, 0, 1)``.  Needs the full box (``crop_pad = None``).
    """

    def __init__(self, weight: str = 'fom'):
        super().__init__()
        if weight not in FOM_WEIGHTS:
            raise ValueError('weight must be one of %s (got %r)' % (FOM_WEIGHTS, weight))
        self.weight = weight

    def apply(self, vol, ctx):
        if vol.shape[0] // 2 + 1 != len(ctx.fsc):
            raise ValueError('Spectral needs the full box (crop_pad = None)')
        return _apply_fourier_rad_wgt(vol, fom_weight(ctx.fsc, ctx.half, self.weight))


class Function(MapDenoiser):
    """Any function as a denoiser: ``f(vol)`` or ``f(vol, ctx)`` returning an array of the same shape.

    A plain callable assigned to ``mngr.map_denoiser`` is wrapped in this class.
    """

    def __init__(self, f):
        super().__init__()
        if not callable(f):
            raise TypeError('Function needs a callable')
        self.f = f
        try:
            n = len([p for p in _inspect.signature(f).parameters.values()
                     if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty])
        except (TypeError, ValueError):
            n = 1
        self._with_ctx = n >= 2

    def apply(self, vol, ctx):
        return self.f(vol, ctx) if self._with_ctx else self.f(vol)
