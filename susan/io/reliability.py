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

"""Reliability of every particle and projection: the ``<output stem>.reliability.npz`` written by
:meth:`susan.solvers.SolverHighRes.components` (through :class:`susan.project.SubtomoAvg`), before any selection.

Keys, with n the particles and K the projections of the particles file:

``ptcl_id``, ``tomo_id`` (n,)
    Rows, matched to particles by ``ptcl_id``.
``scale`` (n, K), float32
    Multiplier of the input ``prj_w`` (the normalized per-tilt signal scale; 0 where the 2D solver did not solve).
``b_shift``, ``b_ang`` (n, K), float32
    Angstroms^2: 8 pi^2 sigma^2 of the shift, and of the displacement at the particle radius from the angular
    uncertainty.
``b_tilt`` (n, K), float32
    Angstroms^2: the amplitude B-factor of the projection relative to the median of its tomogram and half-set; NaN
    where not estimated.
``source`` (2,)
    The iterations of the 2D and CTF statistics (``use_2d_stats``, ``use_ctf_stats``); ``[0, 0]`` for reliability
    inherited from another project (``initial_reliability``).
``weights``, ``b_shift_src``, ``used``
    The sources of ``scale`` and ``b_shift`` (``'2d'``, ``'ctf'`` or ``''``) and the components present (a subset
    of ``scale, b_shift, b_ang, b_tilt``).

A missing component is absent from the file."""

__all__ = ['path', 'read', 'write', 'match', 'COMPONENTS']

import os as _os
import warnings as _warnings

import numpy as _np

COMPONENTS = ('scale', 'b_shift', 'b_ang', 'b_tilt')
_NEUTRAL = dict(scale=1.0, b_shift=0.0, b_ang=0.0, b_tilt=_np.nan)


def path(ptcls_out):
    """Reliability file of a particles file: the ``.ptclsraw`` extension replaced by ``.reliability.npz``."""
    base = ptcls_out[:-len('.ptclsraw')] if ptcls_out.endswith('.ptclsraw') else ptcls_out
    return base + '.reliability.npz'


def write(filename, R):
    """Save R (the dict of :meth:`SolverHighRes.components`, with ``source``) atomically."""
    out = {k: R[k] for k in ('ptcl_id', 'tomo_id')}
    for k in COMPONENTS:
        if R.get(k) is not None:
            out[k] = _np.asarray(R[k], dtype=_np.float32)
    out['source'] = _np.asarray(R.get('source', (0, 0)), dtype=_np.int64)
    out['weights'] = _np.asarray(R.get('weights') or '')
    out['b_shift_src'] = _np.asarray(R.get('b_shift_src') or '')
    out['used'] = _np.asarray(','.join(k for k in COMPONENTS if k in out))
    tmp = filename + '.tmp.npz'
    _np.savez(tmp, **out)
    _os.replace(tmp, filename)


def read(filename):
    """Load a ``.reliability.npz`` (or the one of a ``.ptclsraw``) into a dict; absent components are None."""
    if filename.endswith('.ptclsraw'):
        filename = path(filename)
    with _np.load(filename) as f:
        R = {k: f[k] for k in f.files}
    for k in COMPONENTS:
        R.setdefault(k, None)
    R['source'] = tuple(int(v) for v in R['source'])
    R['weights'] = str(R['weights']) or None
    R['b_shift_src'] = str(R['b_shift_src']) or None
    R.pop('used', None)
    return R


def match(R, ptcls):
    """R with its rows in the order of the particles (:class:`susan.data.Particles`), by ptcl_id.  Particles without
    a row get neutral values (scale 1, B 0, b_tilt NaN), with a warning.  A different number of projections, or a
    ptcl_id in another tomogram, is an error."""
    pid = ptcls.ptcl_id.flatten().astype(_np.int64)
    tid = ptcls.tomo_id.flatten().astype(_np.int64)
    n, K = ptcls.prj_w.shape
    k_r = next((R[k].shape[1] for k in COMPONENTS if R.get(k) is not None), K)
    if k_r != K:
        raise ValueError('The reliability has %d projections per particle, the particles %d.' % (k_r, K))
    rid = _np.asarray(R['ptcl_id']).astype(_np.int64)
    order = _np.argsort(rid, kind='stable')
    pos = _np.searchsorted(rid[order], pid)
    pos[pos >= len(rid)] = 0
    row = order[pos] if len(rid) else _np.zeros(n, dtype=_np.int64)
    found = (rid[row] == pid) if len(rid) else _np.zeros(n, dtype=bool)
    if (_np.asarray(R['tomo_id']).astype(_np.int64)[row[found]] != tid[found]).any():
        raise ValueError('The reliability puts particles in other tomograms (ptcl_id does not match).')
    if not found.all():
        _warnings.warn('%d of %d particles have no reliability: neutral values.' % ((~found).sum(), n),
                       RuntimeWarning, stacklevel=2)
    out = {k: v for k, v in R.items() if k not in COMPONENTS}
    out['ptcl_id'], out['tomo_id'] = pid.astype(_np.uint32), tid.astype(_np.uint32)
    for k in COMPONENTS:
        if R.get(k) is None:
            out[k] = None
            continue
        a = _np.full((n, K), _NEUTRAL[k], dtype=_np.float32)
        a[found] = R[k][row[found]]
        out[k] = a
    return out
