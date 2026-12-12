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

from __future__ import annotations

import numpy as _np
import warnings as _warnings

from scipy.spatial      import KDTree as _KDTree

import susan.data    as _ssa_data
import susan.io      as _ssa_io
import susan.utils   as _ssa_utils
import susan.modules as _ssa_modules
import susan.solvers as _ssa_solvers
import susan.denoise as _ssa_denoise

from susan.io.mrc import read     as _mrc_read
from susan.io.mrc import write    as _mrc_write
from susan.io.mrc import get_info as _mrc_get_info

import susan.utils.datatypes  as _dt
import susan.utils.txt_parser as _prsr

import json   as _json
import re     as _re
import shutil as _shutil
import os.path as _os_path

from os      import remove   as _rm
from os      import mkdir    as _mkdir
from os      import makedirs as _makedirs
from os      import listdir  as _listdir
from os      import replace  as _replace
from os.path import exists   as _file_exists
from os.path import isdir    as _isdir

_PROJECT_FILE = 'project.json'
_LEGACY_FILE  = 'info.prjtxt'
_FSC_FILE     = 'fsc.npz'
_SLOTS        = ('slot_a', 'slot_b')
_STATS_DIR    = 'stats'
_CKPT_PREFIX  = 'ckpt_'
_ITE_DIR      = 'ite_%04d'
_ANCHOR_FILE  = 'anchor.ptclsraw'
_TYPE_NAMES   = {3: '3D', 2: '2D', 'ctf': 'CTF'}


###########################################################################
# Internal helpers
###########################################################################

def _ml_class_weights(cc, beta, floor=1e-3):
    """Soft ML classification weights from per-class CC (``n_refs x n_ptcl``).

    Responsibilities are a softmax at inverse-temperature *beta*; each particle
    is then scaled by a smooth evidence gate (a logistic on its log-sum-exp
    over classes) so low-signal particles fade toward *floor* rather than being
    cut.  Returns the reweighted CC, same shape as *cc*.
    """
    if beta <= 0:
        raise ValueError('reweight_classification (beta) must be > 0')
    a     = beta * cc
    m     = a.max(axis=0)
    e     = _np.exp(a - m)
    Z     = e.sum(axis=0)
    gamma = e / Z
    q     = (m + _np.log(Z)) / beta               # per-particle evidence
    scale = _np.median(_np.abs(q - _np.median(q)))
    if scale > 0:
        x = _np.clip((q - _np.quantile(q, 0.15)) / scale, -30.0, 30.0)
        s = floor + (1.0 - floor) / (1.0 + _np.exp(-x))
    else:
        s = _np.ones_like(q)
    return gamma * s[_np.newaxis, :]


def _swap_dir(path, old, new):
    """path with its folder named old replaced by new (the rest as written, relative or absolute)."""
    head, tail = _os_path.split(path)
    if _os_path.basename(head) != old:
        return path
    return _os_path.join(_os_path.dirname(head), new, tail)


class _IterationFiles:
    """File-path bundle for a single iteration."""

    def __init__(self):
        self.ptcl_rslt = ''
        self.ptcl_rec  = ''
        self.reference = ''
        self.ite_dir   = ''
        self.ite       = 0

    def check(self):
        if not _file_exists(self.ptcl_rslt):
            raise NameError('File ' + self.ptcl_rslt + ' does not exist')
        if not _file_exists(self.reference):
            raise NameError('File ' + self.reference + ' does not exist')


###########################################################################
# SubtomoAvgBase — project infrastructure and query interface
###########################################################################

class SubtomoAvgBase:
    """Project infrastructure: the project state (``project.json``), the iteration resolver, file paths and read-only
    query methods.

    Parameters
    ----------
    prj_name : str
        Project directory (relative or absolute, kept as given).
    box_size : int, optional
        Omitted: open the existing project.  Given: create the project; an existing project with the same box size
        is opened, with a different one it is an error unless ``overwrite``.
    overwrite : bool, optional
        Reset an existing project (with a warning; its iteration folders stay on disk).  Default ``False``.

    Notes
    -----
    Iterations are given as a number, ``'current'``, ``'previous'`` or a checkpoint name.  ``project.json`` holds the
    setup, the current and previous iterations, the running one, the history (number, type, parent, label, duration,
    solver summaries) and the checkpoints; ``fsc.npz`` the FSC of every iteration, (iteration, class, shell).  A
    project with ``info.prjtxt`` only is migrated when opened.
    """

    _ROLLING = False                     # storage of the class; None: inferred from the slot folders (the Monitor)

    def __init__(self, prj_name, box_size=None, overwrite=False):
        self.prj_name = prj_name.rstrip('/') or prj_name
        self._pix = (None, None)
        exists = _file_exists(self._file(_PROJECT_FILE)) or _file_exists(self._file(_LEGACY_FILE))
        if box_size is None:
            if not exists:
                raise FileNotFoundError('No project in %s: give box_size to create one.' % self.prj_name)
            self._open()
        elif exists and not overwrite:
            self._open()
            if int(self._prj['box_size']) != int(box_size):
                raise ValueError('Project %s has box size %d, not %d: open it without box_size, or reset it with '
                                 'overwrite=True.' % (self.prj_name, self._prj['box_size'], box_size))
        else:
            if exists:
                _warnings.warn('Project %s reset (overwrite=True); its iteration folders stay on disk.'
                               % self.prj_name, stacklevel=3)
            self._create(int(box_size))

    # ------------------------------------------------------------------
    # Project state
    # ------------------------------------------------------------------

    def _file(self, name):
        return self.prj_name + '/' + name

    @property
    def _rolling(self) -> bool:
        if self._ROLLING is None:
            return any(_isdir(self._file(s)) for s in _SLOTS)
        return self._ROLLING

    def _create(self, box_size):
        if not _file_exists(self.prj_name):
            _makedirs(self.prj_name)
        self._prj = dict(box_size=box_size, tomogram_file='', initial_reference='', initial_particles='',
                         initial_reliability='', use_2d_stats=0, use_ctf_stats=0, current=[0, None], previous=None, running=None,
                         history=[], checkpoints={})
        if self._rolling:
            self._prj['stats'] = {}
            for s in _SLOTS:
                if not _file_exists(self._file(s)):
                    _mkdir(self._file(s))
        if _file_exists(self._file(_FSC_FILE)):
            _rm(self._file(_FSC_FILE))
        self._save()

    def _open(self):
        if _file_exists(self._file(_PROJECT_FILE)):
            with open(self._file(_PROJECT_FILE)) as fp:
                self._prj = _json.load(fp)
        else:
            self._migrate()
        on_disk = any(_isdir(self._file(s)) for s in _SLOTS)
        if self._ROLLING is not None and on_disk != self._ROLLING:
            raise ValueError('%s is a %s project: open it with %s.' % (
                self.prj_name, 'rolling' if on_disk else 'keep-all', 'SubtomoAvgRolling' if on_disk else 'SubtomoAvg'))

    def _migrate(self):
        """project.json (and fsc.npz from the half maps) from info.prjtxt and the ite_NNNN folders; info.prjtxt stays."""
        with open(self._file(_LEGACY_FILE)) as fp:
            args = _prsr.parse_args(fp)
        ites = sorted(int(d[4:]) for d in _listdir(self.prj_name)
                      if _re.fullmatch(r'ite_\d{4}', d) and _isdir(self._file(d)))
        last = ites[-1] if ites else 0
        self._prj = dict(box_size=int(args['box_size']), tomogram_file=args.get('tomogram_file', ''),
                         initial_reference=args.get('initial_reference', ''),
                         initial_particles=args.get('initial_particles', ''),
                         initial_reliability=args.get('initial_reliability', ''),
                         use_2d_stats=int(args.get('use_2d_stats', 0)), use_ctf_stats=int(args.get('use_ctf_stats', 0)),
                         current=[last, _ITE_DIR % last if last else None],
                         previous=[last - 1, _ITE_DIR % (last - 1) if last > 1 else None] if last else None,
                         running=None, history=[dict(ite=n, parent=n - 1) for n in ites], checkpoints={})
        for n in ites:
            f = self._file(_ITE_DIR % n + '/reference.refstxt')
            if not _file_exists(f):
                continue
            refs = _ssa_data.Reference(f)
            rows = [_ssa_utils.fsc_get(refs.h1[i], refs.h2[i], refs.msk[i] or None)
                    if _file_exists(refs.h1[i]) and _file_exists(refs.h2[i]) else _np.full(1, _np.nan)
                    for i in range(refs.n_refs)]
            self._write_fsc_row(n, rows)
        self._write_state()
        print('Project %s: migrated from info.prjtxt to project.json (%d iterations).' % (self.prj_name, len(ites)))

    def _state(self) -> dict:
        return self._prj

    def _write_state(self):
        """project.json, atomic; one line per history entry."""
        items = list(self._prj.items())
        out = ['{']
        for i, (k, v) in enumerate(items):
            if k == 'history' and v:
                body = '[\n' + ',\n'.join('  ' + _json.dumps(e) for e in v) + '\n ]'
            else:
                body = _json.dumps(v)
            out.append(' %s: %s%s' % (_json.dumps(k), body, ',' if i < len(items) - 1 else ''))
        out.append('}')
        tmp = self._file(_PROJECT_FILE + '.tmp')
        with open(tmp, 'w') as fp:
            fp.write('\n'.join(out) + '\n')
        _replace(tmp, self._file(_PROJECT_FILE))

    def _save(self):
        self._write_state()

    def _set(self, key, value):
        self._prj[key] = value
        self._save()

    # ------------------------------------------------------------------
    # Setup fields
    # ------------------------------------------------------------------

    @property
    def box_size(self) -> int:
        return int(self._state()['box_size'])

    @property
    def tomogram_file(self) -> str:
        return self._state()['tomogram_file']

    @tomogram_file.setter
    def tomogram_file(self, value):
        self._set('tomogram_file', value)

    @property
    def initial_reference(self) -> str:
        return self._state()['initial_reference']

    @initial_reference.setter
    def initial_reference(self, value):
        self._set('initial_reference', value)

    @property
    def initial_particles(self) -> str:
        return self._state()['initial_particles']

    @initial_particles.setter
    def initial_particles(self, value):
        self._set('initial_particles', value)

    @property
    def initial_reliability(self) -> str:
        return self._state().get('initial_reliability', '')

    @initial_reliability.setter
    def initial_reliability(self, value):
        self._set('initial_reliability', value)

    @property
    def use_2d_stats(self) -> int:
        return int(self._state()['use_2d_stats'])

    @use_2d_stats.setter
    def use_2d_stats(self, value):
        self._set('use_2d_stats', int(value))

    @property
    def use_ctf_stats(self) -> int:
        return int(self._state()['use_ctf_stats'])

    @use_ctf_stats.setter
    def use_ctf_stats(self, value):
        self._set('use_ctf_stats', int(value))

    @property
    def pix_size(self):
        """Pixel size of :attr:`tomogram_file` (None without one)."""
        f = self.tomogram_file
        if not f:
            return None
        if self._pix[0] != f:
            self._pix = (f, float(_ssa_data.Tomograms(f).pix_size[0]))
        return self._pix[1]

    # ------------------------------------------------------------------
    # Iterations
    # ------------------------------------------------------------------

    @property
    def current(self) -> int:
        """The current iteration (0: the seed, the initial files)."""
        return int(self._state()['current'][0])

    @property
    def previous(self):
        """The parent of :attr:`current` when kept, else None."""
        p = self._state()['previous']
        return None if p is None else int(p[0])

    def _ckpt_dir(self, name, n):
        return _CKPT_PREFIX + name if self._rolling else _ITE_DIR % n

    def _kept_message(self, head):
        st = self._state()
        kept = []
        for key in ('current', 'previous'):
            e = st[key]
            if e is not None:
                kept.append('%s %d (%s)' % (key, e[0], e[1] or 'seed'))
        if st['checkpoints']:
            kept.append('checkpoints ' + ', '.join('%s (%d)' % (k, c['ite']) for k, c in st['checkpoints'].items()))
        return '%s; kept: %s.' % (head, ', '.join(kept) or 'nothing')

    def _locate(self, ite) -> tuple:
        """(iteration number, folder relative to the project or None for the seed)."""
        st = self._state()
        if isinstance(ite, str):
            if ite in ('current', 'previous'):
                e = st[ite]
                if e is None:
                    raise ValueError(self._kept_message('Project %s has no previous iteration' % self.prj_name))
                return int(e[0]), e[1]
            c = st['checkpoints'].get(ite)
            if c is None:
                raise ValueError(self._kept_message('No iteration or checkpoint %r' % ite))
            return int(c['ite']), self._ckpt_dir(ite, c['ite'])
        n = int(ite)
        if n < 1:
            return 0, None
        if not self._rolling:
            return n, _ITE_DIR % n
        for key in ('running', 'current', 'previous'):
            e = st.get(key)
            if e is not None and int(e[0]) == n:
                return n, e[1]
        names = [k for k, c in st['checkpoints'].items() if c['ite'] == n]
        if names:
            return n, _CKPT_PREFIX + names[-1]
        raise ValueError(self._kept_message('Iteration %d is not kept' % n))

    def _number(self, ite) -> int:
        return int(ite) if not isinstance(ite, str) else self._locate(ite)[0]

    def _entry(self, n):
        """The history entry of iteration n (not replaced), or None."""
        for e in reversed(self._state()['history']):
            if e['ite'] == n and not e.get('replaced'):
                return e
        return None

    def _parent(self, n) -> int:
        e = self._entry(n)
        return int(e['parent']) if e is not None else n - 1

    def _lineage(self) -> list:
        """Iterations from the current one back to the seed, following the parents."""
        out, n = [], self.current
        while n >= 1 and n not in out:
            out.append(n)
            n = self._parent(n)
        return out + [0]

    def history(self) -> list:
        """Every iteration run, in order: ``ite``, ``type``, ``parent``, ``label``, ``dur`` (s), ``sum`` (solver
        summaries), ``replaced`` (rerun under the same number), plus ``abandoned`` (off the current lineage) and
        ``res_A`` (per class, from fsc.npz at :attr:`fsc_threshold`, 0.143 without it)."""
        lin = set(self._lineage())
        F = self._fsc_table()
        thr = getattr(self, 'fsc_threshold', 0.143)
        out = []
        for e in self._state()['history']:
            d = dict(e)
            if not e.get('replaced'):
                d['abandoned'] = e['ite'] not in lin
                if F is not None and e['ite'] < F.shape[0] and self.pix_size:
                    d['res_A'] = [float(_ssa_utils.fsc_analyse(f[_np.isfinite(f)], self.pix_size, thr).res)
                                  for f in F[e['ite']] if _np.isfinite(f).any()]
            out.append(d)
        return out

    def checkpoints(self) -> dict:
        """Checkpoints, {name: {``ite``, ``why`` (manual / every / type), ``on_lineage``}}."""
        lin = set(self._lineage())
        return {k: dict(c, on_lineage=c['ite'] in lin) for k, c in self._state()['checkpoints'].items()}

    # ------------------------------------------------------------------
    # FSC table
    # ------------------------------------------------------------------

    def _fsc_table(self):
        f = self._file(_FSC_FILE)
        if not _file_exists(f):
            return None
        with _np.load(f) as z:
            return z['fsc']

    def _write_fsc_row(self, n, rows):
        """Set row n of fsc.npz (grown with NaN as needed), atomic."""
        F = self._fsc_table()
        L = max(len(r) for r in rows)
        shape = (n + 1, len(rows), L) if F is None else tuple(max(a, b) for a, b in zip(F.shape, (n + 1, len(rows), L)))
        G = _np.full(shape, _np.nan, dtype=_np.float32)
        if F is not None:
            G[:F.shape[0], :F.shape[1], :F.shape[2]] = F
        G[n] = _np.nan
        for i, r in enumerate(rows):
            G[n, i, :len(r)] = r
        tmp = self._file('fsc.tmp.npz')
        _np.savez(tmp, fsc=G)
        _replace(tmp, self._file(_FSC_FILE))

    # ------------------------------------------------------------------
    # Resolution conversions
    # ------------------------------------------------------------------

    def A2fpix(self, angstroms) -> float:
        """Convert a resolution in angstroms to Fourier pixels.

        Uses :attr:`box_size` and :attr:`pix_size`.  A Fourier pixel *k*
        corresponds to a resolution of ``box_size * pix_size / k`` angstroms,
        so ``fpix = box_size * pix_size / angstroms``.

        Parameters
        ----------
        angstroms : float
            Resolution in angstroms.

        Returns
        -------
        float
            The corresponding radius in Fourier pixels.
        """
        return self.box_size * self.pix_size / angstroms

    def fpix2A(self, fpix) -> float:
        """Convert a radius in Fourier pixels to a resolution in angstroms.

        Uses :attr:`box_size` and :attr:`pix_size`.  Inverse of
        :meth:`A2fpix`: ``angstroms = box_size * pix_size / fpix``.

        Parameters
        ----------
        fpix : float
            Radius in Fourier pixels.

        Returns
        -------
        float
            The corresponding resolution in angstroms.
        """
        return self.box_size * self.pix_size / fpix

    # ------------------------------------------------------------------
    # Path helpers (ite: a number, 'current', 'previous' or a checkpoint name)
    # ------------------------------------------------------------------

    def iteration_dir(self, ite) -> str:
        """Folder of iteration *ite* (``<prj_name>/ite_NNNN/``; a slot or checkpoint folder in a rolling project,
        where a slot is overwritten two iterations later)."""
        n, d = self._locate(ite)
        if d is None:
            raise ValueError('Iteration 0 is the seed (the initial files): it has no folder.')
        return self.prj_name + '/' + d + '/'

    def iteration_files(self, ite) -> _IterationFiles:
        """Return the standard file-path bundle for iteration *ite* (``0``: the initial files).

        Returns
        -------
        _IterationFiles
        """
        n, d = self._locate(ite)
        rslt = _IterationFiles()
        if d is None:
            rslt.ptcl_rslt = self.initial_particles
            rslt.reference = self.initial_reference
        else:
            base = self.prj_name + '/' + d + '/'
            rslt.ptcl_rslt = base + 'particles.ptclsraw'
            rslt.ptcl_rec  = base + 'particles_rec.ptclsraw'
            rslt.reference = base + 'reference.refstxt'
            rslt.ite_dir   = base
            rslt.ite       = n
        return rslt

    def path_map(self, ite, ref=1) -> str:
        """Path to the full reference map for iteration *ite*.

        Parameters
        ----------
        ite : int or str
        ref : int, optional
            1-based class index (default 1).

        Returns
        -------
        str
        """
        if self._locate(ite)[1] is None:
            return _ssa_data.Reference(self.initial_reference).ref[ref - 1]
        return self.iteration_dir(ite) + 'map_class%03d.mrc' % ref

    def path_halfmap(self, ite, ref=1) -> tuple[str, str]:
        """Paths to the two half-maps for iteration *ite*.

        Returns
        -------
        tuple of str
            ``(half1_path, half2_path)``
        """
        if self._locate(ite)[1] is None:
            info = _ssa_data.Reference(self.initial_reference)
            return (info.h1[ref - 1], info.h2[ref - 1])
        d = self.iteration_dir(ite)
        return (d + 'map_class%03d_half1.mrc' % ref,
                d + 'map_class%03d_half2.mrc' % ref)

    def path_mask(self, ite, ref=1) -> str:
        """Path to the soft mask for iteration *ite*.

        Returns
        -------
        str
        """
        return _ssa_data.Reference(self.iteration_files(ite).reference).msk[ref - 1]

    def path_refstxt(self, ite) -> str:
        """Path to the ``.refstxt`` file for iteration *ite*.

        Returns
        -------
        str
        """
        return self.iteration_files(ite).reference

    def path_ptcls(self, ite) -> str:
        """Path to the ``.ptclsraw`` file for iteration *ite*.

        Returns
        -------
        str
        """
        return self.iteration_files(ite).ptcl_rslt

    def path_map_rec(self, ite) -> str:
        """Base path prefix used by the averager when reconstructing iteration *ite*.

        The averager appends ``_classNNN.mrc``, ``_classNNN_half1.mrc``, etc.
        to this prefix.

        Returns
        -------
        str
            ``<iteration folder>/map``
        """
        return self.iteration_dir(ite) + 'map'

    # ------------------------------------------------------------------
    # Convenience loaders
    # ------------------------------------------------------------------

    def get_map(self, ite, ref=1) -> _np.ndarray:
        """Load and return the reference map for iteration *ite*.

        Returns
        -------
        numpy.ndarray
        """
        v, _ = _mrc_read(self.path_map(ite, ref))
        return v

    def get_mask(self, ite, ref=1) -> _np.ndarray:
        """Load and return the soft mask for iteration *ite*.

        Returns
        -------
        numpy.ndarray
        """
        v, _ = _mrc_read(self.path_mask(ite, ref))
        return v

    def get_ptcls(self, ite) -> _ssa_data.Particles:
        """Load and return the particles for iteration *ite*.

        Returns
        -------
        :class:`~susan.data.Particles`
        """
        return _ssa_data.Particles(self.path_ptcls(ite))

    def get_cc(self, ite, ref=1) -> _np.ndarray:
        """Per-particle CC scores for iteration *ite*, reference *ref*.

        Returns
        -------
        numpy.ndarray, shape (N,)
        """
        return self.get_ptcls(ite).ali_cc[ref - 1]

    def get_fsc(self, ite, ref=1) -> _np.ndarray:
        """FSC curve of iteration *ite*, reference *ref*, from ``fsc.npz`` (any iteration run, abandoned ones
        included).

        Returns
        -------
        numpy.ndarray
        """
        n = self._number(ite)
        F = self._fsc_table()
        if F is None or n >= F.shape[0] or ref > F.shape[1] or not _np.isfinite(F[n, ref - 1]).any():
            raise ValueError('No FSC of iteration %d, class %d in %s.' % (n, ref, self._file(_FSC_FILE)))
        f = F[n, ref - 1]
        return f[_np.isfinite(f)].copy()

    def map_change(self, ite, ref=1) -> float:
        """L2 norm of the voxel-wise difference between iteration *ite* and its parent.

        Useful as a convergence monitor: a decreasing value indicates the
        reference is stabilising.  Both iterations must be kept.

        Parameters
        ----------
        ite : int or str
        ref : int, optional
            1-based reference index.  Default: ``1``.

        Returns
        -------
        float
        """
        n = self._number(ite)
        return float(_np.linalg.norm(self.get_map(n, ref) - self.get_map(self._parent(n), ref)))


###########################################################################
# SubtomoAvgMonitor — query-only view of an existing project
###########################################################################

class SubtomoAvgMonitor(SubtomoAvgBase):
    """Read-only monitor for an existing subtomogram averaging project (keep-all or rolling, from the slot folders).

    Inherits all path helpers and query methods from
    :class:`SubtomoAvgBase` but has no processing modules and cannot run
    iterations.  ``project.json`` is reread at every call, so it follows a
    project running in another process.

    Parameters
    ----------
    prj_name : str
        Path to an existing project directory.
    """

    _ROLLING = None

    def __init__(self, prj_name):
        super().__init__(prj_name)

    def _state(self) -> dict:
        with open(self._file(_PROJECT_FILE)) as fp:
            return _json.load(fp)

    def _save(self):
        raise RuntimeError('SubtomoAvgMonitor is read-only.')

###########################################################################
# SubtomoAvgCore — overridable pipeline on top of the infrastructure
###########################################################################

class SubtomoAvgCore(SubtomoAvgBase):
    """Pipeline layer: overridable steps between project setup and output.

    Concrete subclasses implement :meth:`run_estimation`,
    :meth:`select_particles`, :meth:`run_reconstruction`, and
    :meth:`run_postprocessing`.  :meth:`run_iteration` orchestrates the
    full sequence and can also be overridden.

    Users who want to customise just one step should subclass
    :class:`SubtomoAvg` and override the relevant method rather than this
    class.
    """

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup_iteration(self, ite, parent=None) -> tuple[_IterationFiles, _IterationFiles]:
        """Create the iteration directory and validate the parent's outputs.

        Parameters
        ----------
        ite : int
            Iteration number (≥ 1).
        parent : int or str, optional
            The iteration it starts from (default ``ite - 1``).

        Returns
        -------
        tuple
            ``(cur, prv)`` — :class:`_IterationFiles` for this iteration and
            its parent.

        Raises
        ------
        NameError
            If the parent's files are missing.
        """
        base = self.iteration_dir(ite)
        if not _file_exists(base):
            _mkdir(base)
        if _file_exists(base + '/' + _ANCHOR_FILE):
            _rm(base + '/' + _ANCHOR_FILE)
        cur = self.iteration_files(ite)
        prv = self.iteration_files(ite - 1 if parent is None else parent)
        prv.check()
        return cur, prv

    # ------------------------------------------------------------------
    # Pipeline steps (override in subclasses)
    # ------------------------------------------------------------------

    def run_estimation(self, cur, prv):
        """Run alignment or CTF refinement.

        Parameters
        ----------
        cur, prv : _IterationFiles
        """
        raise NotImplementedError

    def select_particles(self, cur, prv):
        """Select particles and write ``cur.ptcl_rec``.

        Parameters
        ----------
        cur, prv : _IterationFiles
        """
        raise NotImplementedError

    def run_reconstruction(self, cur, prv):
        """Reconstruct maps and update ``cur.reference``.

        Parameters
        ----------
        cur, prv : _IterationFiles
        """
        raise NotImplementedError

    def run_postprocessing(self, cur, prv) -> float | _np.ndarray:
        """Compute resolution estimates and apply post-reconstruction filtering.

        Parameters
        ----------
        cur, prv : _IterationFiles

        Returns
        -------
        float or numpy.ndarray
            Estimated resolution in Fourier pixels.
        """
        raise NotImplementedError

    def run_iteration(self, ite) -> float | _np.ndarray:
        """Run a complete STA iteration.

        Parameters
        ----------
        ite : int
            Iteration number (≥ 1).

        Returns
        -------
        float or numpy.ndarray
            Estimated resolution in Fourier pixels.
        """
        start_time = _ssa_utils.time_now()
        print('============================')
        print('Project: %s (Iteration %d)' % (self.prj_name, ite))
        cur, prv = self.setup_iteration(ite)
        self.run_estimation(cur, prv)
        self.select_particles(cur, prv)
        self.run_reconstruction(cur, prv)
        rslt = self.run_postprocessing(cur, prv)
        elapsed = _ssa_utils.time_now() - start_time
        print('Iteration %d Finished [Elapsed time: %.1f seconds (%s)]'
              % (ite, elapsed.total_seconds(), str(elapsed)))
        return rslt


###########################################################################
# SubtomoAvg — concrete user-facing implementation
###########################################################################

class SubtomoAvg(SubtomoAvgCore):
    """Subtomogram averaging project manager.

    Manages an STA project stored on disk, keeping every iteration
    (``ite_NNNN/``).  ``SubtomoAvg(name)`` opens a project;
    ``SubtomoAvg(name, box_size)`` creates one (an existing project with the
    same box size is opened, a different one is an error unless
    ``overwrite=True``, which resets it with a warning).  The state is in
    ``project.json`` and the FSC of every iteration in ``fsc.npz``; a project
    with ``info.prjtxt`` only is migrated when opened.

    The main entry points are :meth:`run` (the next iteration, from
    :attr:`current`) and :meth:`run_iteration` (an explicit number, from the
    one before).  Iterations are given to the getters and paths as a number,
    ``'current'``, ``'previous'`` or a checkpoint name;
    :meth:`save_checkpoint` names an iteration and :meth:`restore` makes it
    current again (the next iteration starts from it; the number it gets
    depends on the project type, see :meth:`restore`).
    Individual pipeline steps (:meth:`run_estimation`,
    :meth:`select_particles`, :meth:`run_reconstruction`,
    :meth:`run_postprocessing`) can also be called directly.

    .. rubric:: Project files

    .. attribute:: prj_name
       :type: str

    .. attribute:: box_size
       :type: int

    .. attribute:: tomogram_file
       :type: str

    .. attribute:: initial_reference
       :type: str

    .. attribute:: initial_particles
       :type: str

    .. attribute:: initial_reliability
       :type: str

       A ``.reliability.npz`` from another project with the same particles and
       tilts (e.g. the bin2 project for a bin1 one), used as the reliability of
       iteration 0 while this project has no statistics of its own
       (:attr:`use_2d_stats` and :attr:`use_ctf_stats` 0): the 3-D alignment
       and the reconstruction use it, and every iteration passes it on.  Its
       components are in physical units (Angstroms^2) and conservative at a
       finer binning (bin2 shift and angle uncertainties are larger).  Rows are
       matched by (``tomo_id``, ``ptcl_id``); a different number of tilts is
       an error.
       Default: ``''`` (none).

    .. rubric:: GPU & processing

    .. attribute:: list_gpus_ids
       :type: list of int

       Default: ``[0]``.

    .. rubric:: Iteration control

    .. attribute:: iteration_type
       :type: int or str

       ==================  ===========================
       Value               Step
       ==================  ===========================
       ``3`` / ``'3D'``    3-D angular + offset search
       ``2`` / ``'2D'``    2-D in-plane alignment
       ``'ctf'``           CTF refinement
       ==================  ===========================

       Default: ``3``.  What runs after the alignment or refinement follows the
       output type of the module, which is never changed internally: the
       ``set_iteration_*`` presets set the type with the matching output
       type and the settings it needs.

       ==========================================  ========================================================
       Preset                                      Mode
       ==========================================  ========================================================
       :meth:`set_iteration_3D`                    3-D alignment
       :meth:`set_iteration_2D`                    2-D, free per particle (``'alignment'``)
       :meth:`set_iteration_2D_regularized`        2-D with priors, uncertainty (``'alignment_covar'``)
       :meth:`set_iteration_2D_pooled`             2-D statistics + :attr:`solver_2d` (``'alignment_stats'``)
       :meth:`set_iteration_CTF`                   CTF, free per particle (optional smoothing)
       :meth:`set_iteration_CTF_regularized`       CTF with priors, uncertainty (``'refinement_covar'``)
       :meth:`set_iteration_CTF_pooled`            CTF statistics + :attr:`solver_ctf` (``'refinement_stats'``)
       ==========================================  ========================================================

    .. attribute:: cc_threshold
       :type: float

       Fraction of top-scoring particles kept per half-set.  Default: ``0.8``.

    .. attribute:: fsc_threshold
       :type: float

       FSC threshold for resolution reporting.  Default: ``0.143``.

    .. rubric:: Modules

    .. attribute:: aligner
       :type: :class:`~susan.modules.Aligner`

    .. attribute:: averager
       :type: :class:`~susan.modules.Averager`

    .. attribute:: ctf_refiner
       :type: :class:`~susan.modules.CtfRefiner`

    .. rubric:: Advanced

    .. attribute:: mpi
       :type: :class:`~susan.utils.datatypes.mpi_params`

    .. attribute:: verbosity
       :type: int

       Default: ``1``.

    .. attribute:: solver_2d
       :type: :class:`~susan.solvers.Solver2D` or None

       Used by the 2-D iterations whose aligner writes
       ``output_type='alignment_stats'`` (:meth:`set_iteration_2D_pooled`;
       recommended: offset step 0.5 px; the orientation correction comes from
       the positions; with :attr:`aligner` ``halfsets_independ`` the
       statistics are per half-set): :meth:`~susan.solvers.Solver2D.solve`
       gives the particles of the next iteration, and the statistics carry the
       uncertainty of what it applied (:attr:`solver_highres`).
       Default: ``Solver2D()``.

    .. attribute:: solver_ctf
       :type: :class:`~susan.solvers.SolverCTF` or None

       Used by the CTF iterations whose :attr:`ctf_refiner` writes
       ``output_type='refinement_stats'`` (:meth:`set_iteration_CTF_pooled`; no
       per-particle search; its :attr:`~susan.modules.CtfRefiner.defocus_angstroms`
       span is the range of the per-particle depth curves; with :attr:`ctf_refiner`
       ``halfsets_independ`` the statistics are per half-set), then
       :meth:`~susan.solvers.SolverCTF.solve` gives the particles of the next
       iteration: per-tilt offset (shrunk along the acquisition order) and
       per-particle depth error.  Astigmatism and phase shift are kept.
       Default: ``None`` (the preset creates one).

    .. attribute:: solver_highres
       :type: :class:`~susan.solvers.SolverHighRes` or None

       Particles of the reconstruction, in every iteration type, from the
       latest statistics (written to ``ite_xxxx/particles_rec.ptclsraw``,
       which never feeds the alignment): per-tilt weights, ``def_Bfct`` from
       the shift uncertainty (plus the per-tilt B-factor of the CTF
       statistics with ``SolverHighRes.b_tilt``), ``def_mres`` from the
       angular uncertainty (with the particle radius
       from the reference mask), and the :attr:`cc_threshold` selection.  The
       null of :meth:`update_null` is the baseline of the 2-D weights when
       there is one, otherwise the second CC peak.  ``None``: the
       :attr:`cc_threshold` selection only.  Default: ``SolverHighRes()``.

       The reliability it computes (per-tilt scale, B_shift, B_ang, B_tilt;
       :meth:`SolverHighRes.components`) is kept in
       ``particles.reliability.npz``.  The next iteration reuses its parent's
       file while :attr:`use_2d_stats` and :attr:`use_ctf_stats` are unchanged
       (the statistics are not read again), and a 3-D alignment uses it: the
       aligner input gets ``prj_w`` = ``sqrt(prj_w * scale)`` and ``def_ExFl``
       += B_tilt (relative to the best tilt of the tomogram and half-set) +
       B_shift + B_ang, a matched-filter weighting of the correlation; the
       aligned particles get the input ``prj_w``, ``def_mres``, ``def_Bfct``
       and ``def_ExFl`` back.

    .. attribute:: use_2d_stats
       :type: int

       Iteration whose 2-D statistics (``particles.stats.npz``) feed
       :attr:`solver_highres`, ``0`` none.  Set to the iteration by every 2-D
       iteration with ``'alignment_stats'`` or ``'alignment_covar'`` (before
       :attr:`solver_highres`, so it uses its own); kept in ``project.json``.
       :meth:`set_iteration_2D` sets it to ``0`` (its alignment re-fits every
       projection); 3-D iterations keep it.  A missing file or a different number of particles skips that
       part with a warning.  A later ``'refinement_covar'`` CTF iteration
       (:attr:`use_ctf_stats`) replaces its shift posterior.

    .. attribute:: use_ctf_stats
       :type: int

       Same for the CTF statistics, set by every CTF iteration with
       ``'refinement_stats'`` (``particles.ctfstats.npz``: tilt amplitudes)
       or ``'refinement_covar'`` (``particles.stats.npz``: the shift
       posterior and the CC at the refined CTF; when later than
       :attr:`use_2d_stats` its shift posterior gives B_shift).
       :meth:`set_iteration_2D` sets it to ``0`` when it points to
       ``'refinement_covar'`` evidence; 3-D iterations keep it.

    .. attribute:: max_tilt_reconstruction
       :type: None, float, or array-like of length 2

       * ``None`` or negative scalar — disabled (default: ``-1``).
       * Scalar — ``tilt_deg_max`` passed to ``enable_by_tilt``.
       * Two-element sequence ``[min, max]`` — passed to
         ``enable_by_tilt_range``.

    .. attribute:: use_nominal
       :type: bool

       If ``True``, the tilt comparison in :attr:`max_tilt_reconstruction`
       uses ``Tomograms.nominal_tilt_angles`` instead of deriving the tilt
       from ``proj_eZYZ``.  Default: ``False``.

    .. attribute:: discard_oversampled_views
       :type: None, int, or dict

       Flatten preferential orientation before reconstruction by keeping only
       the best particles per equal-area view bin (via
       :meth:`Particles.Geom.discard_oversampled_views`).

       * ``None`` or non-positive scalar — disabled (default: ``None``).
       * Positive integer — used as ``k_per_bin`` with default
         ``bin_size_deg=5.0``.
       * Dict — passed verbatim as keyword arguments (e.g.
         ``{'bin_size_deg': 4.0, 'k_per_bin': 2}``).

    .. attribute:: smooth_ctf
       :type: bool

       .. warning:: **Experimental.**

       Enable spatial smoothing of per-particle CTF defocus deltas (the
       change versus the previous iteration), per tilt.  The smoother is
       selected by :attr:`type_ctf_smoothing`.  Default: ``False``.

    .. attribute:: type_ctf_smoothing
       :type: str

       .. warning:: **Experimental.**

       Smoother used when :attr:`smooth_ctf` is enabled: ``'gaussian'``
       (local kNN average) or ``'tps'`` (regularised thin-plate spline warp).
       Default: ``'gaussian'``.

    .. attribute:: ctf_tps_lambda
       :type: float

       .. warning:: **Experimental.**

       Stiffness of the ``'tps'`` defocus warp (dimensionless; coordinates are
       normalised per tomogram).  ``0`` interpolates every delta, large values
       converge to the affine fit.
       Default: ``1.0``.

    .. attribute:: reweight_classification
       :type: bool or float

       .. warning:: **Experimental.**

       Multi-reference CC reweighting.  ``False`` keeps the raw CC; ``True``
       normalises each particle's per-class CC to sum to one; a positive number
       is an inverse-temperature ``beta`` selecting soft ML weights (softmax
       responsibilities scaled by a per-particle evidence gate, so noise fades
       toward a small floor).  Pairs with ``aligner.ignore_classes = True``,
       ``averager.ignore_classes = True`` and ``averager.weighting_type =
       '3DCC'``.  Default: ``False``.

    .. attribute:: cross_halfmaps
       :type: bool

       If ``True``, the half-map paths in the reference are swapped when
       writing ``cur.reference`` after each reconstruction: half1 particles
       will be aligned against the half2 map and vice versa in the next
       iteration.  Requires :attr:`aligner.halfsets_independ` to be
       ``True`` to take effect.  Default: ``False``.

    .. attribute:: map_denoiser
       :type: :class:`~susan.denoise.MapDenoiser` or None

       Denoiser applied to the maps after the FSC of each iteration (see
       :mod:`susan.denoise`; :class:`susan.ml.N2N` for Noise2Noise).  It keeps
       raw copies (``map_classNNN.raw.mrc``, halves too); the FSC and the
       returned resolution always come from the raw maps.  A plain callable
       ``f(vol)`` or ``f(vol, ctx)`` is wrapped in
       :class:`~susan.denoise.Function`.  Replaces ``map_filter``,
       ``map_filter_fsc``, ``rho_v`` and ``save_raw_map`` (FOM:
       ``susan.denoise.Spectral('sqrt_fsc')``; MACE: ``rho``).
       Default: ``None``.

    .. attribute:: halfsets_independ
       :type: bool

       Half-set independence of the current :attr:`iteration_type`: the
       getter reads :attr:`ctf_refiner` for CTF iterations and
       :attr:`aligner` otherwise; the setter writes both.
    """

    def __init__(self, prj_name, box_size=None, overwrite=False):
        super().__init__(prj_name, box_size, overwrite)

        self.list_gpus_ids   = [0]
        self.iteration_type  = 3

        self.cc_threshold  = 0.8
        self.fsc_threshold = 0.143

        self.max_tilt_reconstruction   = -1
        self.use_nominal               = False
        self.discard_oversampled_views = None
        self.solver_2d                 = _ssa_solvers.Solver2D()
        self.solver_ctf                = None
        self.solver_highres            = _ssa_solvers.SolverHighRes()
        self.smooth_ctf                = False
        self.type_ctf_smoothing        = 'gaussian'
        self.ctf_tps_lambda            = 1.0
        self.reweight_classification   = False

        self.cross_halfmaps  = False
        self._map_denoiser   = None

        self.mpi       = _dt.mpi_params('srun -n %d ', 1)
        self.verbosity = 1

        self.aligner     = _ssa_modules.Aligner()
        self.averager    = _ssa_modules.Averager()
        self.ctf_refiner = _ssa_modules.CtfRefiner()

        self.aligner.ctf_correction    = 'on_reference'
        self.aligner.cc_type           = 'cfsc'
        self.aligner.halfsets_independ = False

        self.averager.ctf_correction    = 'wiener'
        self.averager.rec_halfsets      = True
        self.averager.normalize_type    = 'zero_mean'
        self.averager.bandpass.highpass = 0
        self.averager.bandpass.lowpass  = -1

    @property
    def map_denoiser(self):
        return self._map_denoiser

    @map_denoiser.setter
    def map_denoiser(self, value):
        if value is None or isinstance(value, _ssa_denoise.MapDenoiser):
            self._map_denoiser = value
        elif callable(value):
            self._map_denoiser = _ssa_denoise.Function(value)
        else:
            raise TypeError('map_denoiser must be None, a susan.denoise.MapDenoiser or a callable')

    @property
    def halfsets_independ(self):
        if self._validate_iteration_type() == 'ctf':
            return bool(self.ctf_refiner.halfsets_independ)
        return bool(self.aligner.halfsets_independ)

    @halfsets_independ.setter
    def halfsets_independ(self, value):
        self.aligner.halfsets_independ     = bool(value)
        self.ctf_refiner.halfsets_independ = bool(value)

    def _removed(name):
        def _fail(self, value=None):
            raise AttributeError("SubtomoAvg.%s was removed: use map_denoiser (susan.denoise)" % name)
        return property(_fail, _fail)

    map_filter     = _removed('map_filter')
    map_filter_fsc = _removed('map_filter_fsc')
    rho_v          = _removed('rho_v')
    save_raw_map   = _removed('save_raw_map')
    del _removed

    # ------------------------------------------------------------------
    # Iteration presets
    # ------------------------------------------------------------------

    def _apply_preset(self, name, changes):
        """changes: (object, attribute, value, label); sets them and prints the ones that changed."""
        log = []
        for obj, attr, val, label in changes:
            old = getattr(obj, attr)
            if not (old is val or (type(old) == type(val) and _np.all(old == val))):
                setattr(obj, attr, val)
                log.append('%s %r -> %r' % (label, old, val))
        print('  [Preset %s] %s' % (name, '; '.join(log) if log else 'no change'))

    def _drop_ctf_covar(self):
        """Preset change: :attr:`use_ctf_stats` = 0 when it points to 'refinement_covar' evidence (shifts that an
        alignment moves)."""
        p = self._stats_ptcl(self.use_ctf_stats, 'ctf') if self.use_ctf_stats > 0 else None
        f = self._ctf_stats_path(p) if p else ''
        return [(self, 'use_ctf_stats', 0, 'use_ctf_stats')] if f.endswith('.stats.npz') and _file_exists(f) else []

    @staticmethod
    def _ctf_stats_path(ptcl_rslt):
        """Statistics of a CTF iteration: the pooled ``.ctfstats.npz`` when it exists, else the ``'refinement_covar'``
        ``.stats.npz``."""
        f = _ssa_io.ctf_stats.path(ptcl_rslt)
        return f if _file_exists(f) else _ssa_io.ali_stats.path(ptcl_rslt)

    def set_iteration_3D(self):
        """3-D alignment (``'alignment'``).  :attr:`use_2d_stats` and :attr:`use_ctf_stats` are kept: the alignment
        and the reconstruction use the reliability of the latest statistics (:attr:`solver_highres`); set them to 0
        after the preset for a plain 3-D iteration."""
        self._apply_preset('3D', [(self, 'iteration_type', 3, 'iteration_type'),
                                  (self.aligner, 'output_type', 'alignment', 'aligner.output_type')])

    def set_iteration_2D(self):
        """2-D alignment, free per particle and projection (``'alignment'``, no priors); :attr:`use_2d_stats` = 0 (and
        :attr:`use_ctf_stats` as in :meth:`set_iteration_3D`): the reconstruction gets the :attr:`cc_threshold`
        selection only."""
        self._apply_preset('2D', [(self, 'iteration_type', 2, 'iteration_type'),
                                  (self.aligner, 'output_type', 'alignment', 'aligner.output_type'),
                                  (self.aligner, 'offset_sigma', 0.0, 'aligner.offset_sigma'),
                                  (self.aligner, 'angle_sigma', 0.0, 'aligner.angle_sigma'),
                                  (self, 'use_2d_stats', 0, 'use_2d_stats')] + self._drop_ctf_covar())

    def set_iteration_2D_regularized(self, offset_sigma, angle_sigma):
        """2-D alignment with priors (``'alignment_covar'``): the full search (angular search and refine levels
        allowed) with the offset (pixels) and angle (degrees) priors, plus the evidence at the solution; its posterior
        covariance feeds :attr:`solver_highres` (weights, ``def_Bfct``, ``def_mres``).  The priors are centred on an
        anchor, the poses (``prj_eu``, ``prj_t``) of the input of the first regularized iteration of a run of them:
        every iteration of the run searches from the anchor, so repeated iterations converge instead of drifting.  Any
        other iteration ends the run (the next regularized one takes a new anchor)."""
        if offset_sigma < 0 or angle_sigma < 0:
            raise ValueError('offset_sigma and angle_sigma must be >= 0 (0: no prior).')
        self._apply_preset('2D_regularized', [(self, 'iteration_type', 2, 'iteration_type'),
                                              (self.aligner, 'output_type', 'alignment_covar', 'aligner.output_type'),
                                              (self.aligner, 'offset_sigma', float(offset_sigma), 'aligner.offset_sigma'),
                                              (self.aligner, 'angle_sigma', float(angle_sigma), 'aligner.angle_sigma')])

    def set_iteration_2D_pooled(self):
        """2-D statistics and :attr:`solver_2d` (``'alignment_stats'``): the evidence of every particle over the
        offsets, pooled per tomogram by the solver.  Sets what the statistics need: no angular search, refine levels
        0, no priors, pseudo-symmetry c1 (an offset step above 0.5 px is reported)."""
        if self.solver_2d is None:
            self.solver_2d = _ssa_solvers.Solver2D()
            print('  [Preset 2D_pooled] solver_2d = Solver2D()')
        a = self.aligner
        self._apply_preset('2D_pooled', [(self, 'iteration_type', 2, 'iteration_type'),
                                         (a, 'output_type', 'alignment_stats', 'aligner.output_type'),
                                         (a, 'offset_sigma', 0.0, 'aligner.offset_sigma'),
                                         (a, 'angle_sigma', 0.0, 'aligner.angle_sigma'),
                                         (a, 'pseudo_symmetry', 'c1', 'aligner.pseudo_symmetry'),
                                         (a.refine, 'levels', 0, 'aligner.refine.levels'),
                                         (a, 'cone', type(a.cone)(0, 1), 'aligner.cone'),
                                         (a, 'inplane', type(a.inplane)(0, 1), 'aligner.inplane')])
        if a.offset.step > 0.5:
            print('  [Preset 2D_pooled] offset step %.2f px: 0.5 px or less is recommended.' % a.offset.step)

    def set_iteration_CTF(self, smooth=None):
        """CTF refinement, free per particle (``'refinement'``, no priors); ``smooth``: None, ``'gaussian'`` or
        ``'tps'`` smoothing of the defocus changes (:attr:`smooth_ctf`)."""
        if smooth not in (None, 'gaussian', 'tps'):
            raise ValueError("smooth must be None, 'gaussian' or 'tps'.")
        c = self.ctf_refiner
        ch = [(self, 'iteration_type', 'ctf', 'iteration_type'),
              (c, 'output_type', 'refinement', 'ctf_refiner.output_type'),
              (c, 'offset_sigma', 0.0, 'ctf_refiner.offset_sigma'),
              (c, 'defocus_sigma', 0.0, 'ctf_refiner.defocus_sigma'),
              (c, 'phase_sigma_deg', 0.0, 'ctf_refiner.phase_sigma_deg'),
              (self, 'smooth_ctf', smooth is not None, 'smooth_ctf')]
        if smooth is not None:
            ch.append((self, 'type_ctf_smoothing', smooth, 'type_ctf_smoothing'))
        self._apply_preset('CTF', ch)

    def set_iteration_CTF_regularized(self, offset_sigma, defocus_sigma, phase_sigma_deg=0.0):
        """CTF refinement with priors (``'refinement_covar'``): offset (pixels), defocus (Angstroms) and phase shift
        (degrees), no smoothing, plus the evidence at the refined CTF: its posterior (shift, defocus, astigmatism,
        phase shift) is added to ``particles.stats.npz`` and the shift part feeds :attr:`solver_highres`."""
        if offset_sigma < 0 or defocus_sigma < 0 or phase_sigma_deg < 0:
            raise ValueError('The sigmas must be >= 0 (0: no prior).')
        c = self.ctf_refiner
        self._apply_preset('CTF_regularized', [(self, 'iteration_type', 'ctf', 'iteration_type'),
                                               (c, 'output_type', 'refinement_covar', 'ctf_refiner.output_type'),
                                               (c, 'offset_sigma', float(offset_sigma), 'ctf_refiner.offset_sigma'),
                                               (c, 'defocus_sigma', float(defocus_sigma), 'ctf_refiner.defocus_sigma'),
                                               (c, 'phase_sigma_deg', float(phase_sigma_deg), 'ctf_refiner.phase_sigma_deg'),
                                               (self, 'smooth_ctf', False, 'smooth_ctf')])

    def set_iteration_CTF_pooled(self):
        """CTF statistics and :attr:`solver_ctf` (``'refinement_stats'``): per-particle depth curves over the
        :attr:`ctf_refiner` ``defocus_angstroms`` span, pooled per tomogram by the solver; no priors, no smoothing."""
        if self.solver_ctf is None:
            self.solver_ctf = _ssa_solvers.SolverCTF()
            print('  [Preset CTF_pooled] solver_ctf = SolverCTF()')
        c = self.ctf_refiner
        self._apply_preset('CTF_pooled', [(self, 'iteration_type', 'ctf', 'iteration_type'),
                                          (c, 'output_type', 'refinement_stats', 'ctf_refiner.output_type'),
                                          (c, 'offset_sigma', 0.0, 'ctf_refiner.offset_sigma'),
                                          (c, 'defocus_sigma', 0.0, 'ctf_refiner.defocus_sigma'),
                                          (c, 'phase_sigma_deg', 0.0, 'ctf_refiner.phase_sigma_deg'),
                                          (self, 'smooth_ctf', False, 'smooth_ctf')])
        if not c.defocus_angstroms.span > 0:
            print('  [Preset CTF_pooled] ctf_refiner.defocus_angstroms span is 0: set it (the range of the depth curves).')

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_iteration_type(self):
        v = self.iteration_type
        if v in (3, '3', '3D', '3d'):
            return 3
        elif v in (2, '2', '2D', '2d'):
            return 2
        elif v in ('ctf', 'CTF', 'Ctf'):
            return 'ctf'
        else:
            raise ValueError('Invalid iteration_type (accepted: 3, 2, "ctf")')

    def _run_alignment(self, cur, prv, ite_type):
        self.aligner.list_gpus_ids   = self.list_gpus_ids
        self.aligner.dimensionality  = ite_type
        self.aligner.verbosity       = self.verbosity
        out = self.aligner.output_type
        if ite_type == 3 and out in ('alignment_stats', 'alignment_covar'):
            raise ValueError('aligner.output_type "%s" is 2-D only (set_iteration_3D sets "alignment").' % out)
        if out == 'alignment_stats' and self.solver_2d is None:
            raise ValueError('aligner.output_type "alignment_stats" needs solver_2d (set_iteration_2D_pooled).')

        print('  [%dD Alignment] Start:' % ite_type)
        t0 = _ssa_utils.time_now()
        ptcls_in = prv.ptcl_rslt
        R = self._reliability(cur, prv, prv.ptcl_rslt) if ite_type == 3 else None
        if R is not None:
            ptcls_in = self._aligner_input(prv, cur, R)
        elif out == 'alignment_covar':
            ptcls_in = self._anchored_input(prv, cur)
        if self.mpi.arg > 1:
            self.aligner.mpi.cmd = self.mpi.cmd
            self.aligner.mpi.arg = self.mpi.arg
            self.aligner.align_mpi(cur.ptcl_rslt, prv.reference,
                                   self.tomogram_file, ptcls_in, self.box_size)
        else:
            self.aligner.align(cur.ptcl_rslt, prv.reference,
                               self.tomogram_file, ptcls_in, self.box_size)
        if R is not None:
            self._restore_fields(prv.ptcl_rslt, cur.ptcl_rslt)
        if ptcls_in != prv.ptcl_rslt:
            _rm(ptcls_in)
        elapsed = _ssa_utils.time_now() - t0
        print('  [%dD Alignment] Finished. Elapsed time: %.1f seconds (%s).'
              % (ite_type, elapsed.total_seconds(), str(elapsed)))

    def _run_ctf_refinement(self, cur, prv):
        self.ctf_refiner.list_gpus_ids   = self.list_gpus_ids
        self.ctf_refiner.verbosity       = self.verbosity
        if self.ctf_refiner.output_type == 'refinement_stats' and self.solver_ctf is None:
            raise ValueError('ctf_refiner.output_type "refinement_stats" needs solver_ctf (set_iteration_CTF_pooled).')

        print('  [CTF Refinement] Start:')
        t0 = _ssa_utils.time_now()
        if self.mpi.arg > 1:
            self.ctf_refiner.mpi.cmd = self.mpi.cmd
            self.ctf_refiner.mpi.arg = self.mpi.arg
            self.ctf_refiner.refine_mpi(cur.ptcl_rslt, prv.reference,
                                        self.tomogram_file, prv.ptcl_rslt, self.box_size)
        else:
            self.ctf_refiner.refine(cur.ptcl_rslt, prv.reference,
                                    self.tomogram_file, prv.ptcl_rslt, self.box_size)
        elapsed = _ssa_utils.time_now() - t0
        print('  [CTF Refinement] Finished. Elapsed time: %.1f seconds (%s).'
              % (elapsed.total_seconds(), str(elapsed)))

    def _smooth_ctf_parameters(self, ptcls_in, cur, prv):
        """Smooth the per-particle CTF defocus deltas in place (:attr:`smooth_ctf`); saves ``cur.ptcl_rslt``."""

        def _smooth_deltas(points, deltas, sigma, k):
            tree = _KDTree(points)
            out = _np.zeros_like(deltas)
            for i, pt in enumerate(points):
                dists, idx = tree.query(pt, k=k)
                w = _np.exp(-dists ** 2 / (2 * sigma ** 2))
                w /= w.sum()
                out[i] = (deltas[idx] * w[:, _np.newaxis]).sum(axis=0)
            return out

        def _tps_fit(pt0, deltas, lam):
            # Regularised thin-plate spline warp of a 2-D shift field.
            # lam is a dimensionless stiffness: 0 -> exact interpolation,
            # large -> pure affine.  Coordinates are centred and scaled by
            # their median radius so lam is comparable across tomograms.
            m = pt0.shape[0]
            c = pt0 - pt0.mean(0)
            L = _np.median(_np.linalg.norm(c, axis=1))
            if L <= 0:
                return deltas
            c  = (c / L).astype(_np.float64)
            r2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
            K  = _np.where(r2 > 0, 0.5 * r2 * _np.log(_np.maximum(r2, 1e-12)), 0.0)
            P  = _np.hstack([_np.ones((m, 1)), c])
            A  = _np.zeros((m + 3, m + 3), dtype=_np.float64)
            A[:m, :m] = K + lam * _np.eye(m)
            A[:m, m:] = P
            A[m:, :m] = P.T
            rhs = _np.zeros((m + 3, 2), dtype=_np.float64)
            rhs[:m] = deltas
            sol = _np.linalg.lstsq(A, rhs, rcond=None)[0]
            return (K @ sol[:m] + P @ sol[m:]).astype(deltas.dtype)

        method = self.type_ctf_smoothing.lower()
        print('    Smoothing CTF defocus deltas (%s).' % method)
        ptcls_old = _ssa_data.Particles(prv.ptcl_rslt)
        delta_U   = ptcls_in.def_U - ptcls_old.def_U
        delta_V   = ptcls_in.def_V - ptcls_old.def_V
        pt    = ptcls_in.pos()
        tomos = _ssa_data.Tomograms(self.tomogram_file)
        min_n = 4 if method == 'tps' else 2
        for tcix in range(tomos.n_tomos):
            idx = ptcls_in.tomo_id == tomos.tomo_id[tcix]
            n_t = idx.sum()
            if n_t < min_n:
                continue
            k_eff = min(7, n_t)
            for i in range(tomos.num_proj[tcix]):
                pt0 = (tomos.project(tcix, pt[idx], i, shift=False))[:, :2]
                d   = _np.stack([delta_U[idx, i], delta_V[idx, i]], axis=1)
                if method == 'tps':
                    s = _tps_fit(pt0, d, self.ctf_tps_lambda)
                else:
                    sigma = _np.median(_np.linalg.norm(pt0, axis=1)) * 0.25
                    s = _smooth_deltas(pt0, d, sigma=sigma, k=k_eff)
                ptcls_in.def_U[idx, i] = ptcls_old.def_U[idx, i] + s[:, 0]
                ptcls_in.def_V[idx, i] = ptcls_old.def_V[idx, i] + s[:, 1]

        ptcls_in.save(cur.ptcl_rslt)

    def _solve_2d(self, ptcls_aligned, cur, prv):
        """2-D solution of the aligned particles from the statistics (:attr:`solver_2d`); saves ``cur.ptcl_rslt``."""
        P = self.solver_2d.solve(prv.ptcl_rslt, _ssa_io.ali_stats.path(cur.ptcl_rslt), self.tomogram_file,
                                 aligner=self.aligner)
        P.ali_cc[:] = ptcls_aligned.ali_cc
        P.prj_cc[:] = ptcls_aligned.prj_cc
        P.save(cur.ptcl_rslt)
        self.use_2d_stats = cur.ite
        return P

    def _covar_2d(self, cur):
        """Posterior covariance of an 'alignment_covar' iteration, added to its statistics (:attr:`solver_highres`)."""
        f = _ssa_io.ali_stats.path(cur.ptcl_rslt)
        S = _ssa_io.ali_stats.read(f)
        cov, var = _ssa_io.ali_stats.posterior(S, self.aligner.offset_sigma, self.aligner.angle_sigma)
        _ssa_io.ali_stats.append(f, S, **{'projections/post_cov': cov, 'projections/ang_var': var})
        self.use_2d_stats = cur.ite
        ok = _np.isfinite(cov[..., 0])
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore', RuntimeWarning)
            sd_t = _np.sqrt(0.5 * (cov[..., 0] + cov[..., 2]))[ok]
            sd_a = _np.sqrt(_np.nanmedian(var.reshape(-1, 3), 0))
        print('    Alignment uncertainty: %.0f%% of the projections; shift sd median %.2f px; angle sd median %s deg.' % (
            100.0 * ok.mean() if ok.size else 0.0, _np.median(sd_t) if sd_t.size else _np.nan,
            _np.array2string(sd_a, precision=3)))

    def _covar_ctf(self, cur):
        """Posterior covariance of a 'refinement_covar' CTF iteration, added to its statistics (:attr:`solver_highres`)."""
        c = self.ctf_refiner
        f = _ssa_io.ali_stats.path(cur.ptcl_rslt)
        S = _ssa_io.ali_stats.read(f)
        cov, var = _ssa_io.ali_stats.ctf_posterior(S, c.offset_sigma, c.defocus_sigma, c.phase_sigma_deg)
        _ssa_io.ali_stats.append(f, S, **{'projections/post_cov': cov, 'projections/ctf_var': var})
        self.use_ctf_stats = cur.ite
        ok = _np.isfinite(cov[..., 0])
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore', RuntimeWarning)
            sd_t = _np.sqrt(0.5 * (cov[..., 0] + cov[..., 2]))[ok]
            sd_c = _np.sqrt(_np.nanmedian(var.reshape(-1, 4), 0))
        print('    CTF uncertainty: %.0f%% of the projections; shift sd median %.2f px; sd median: defocus %.0f A, '
              'astigmatism %.0f A, angle %.2f deg, phase %.2f deg (nan: not searched).' % (
                  100.0 * ok.mean() if ok.size else 0.0, _np.median(sd_t) if sd_t.size else _np.nan, *sd_c))

    def _solve_ctf(self, cur, prv):
        """Defocus correction of the input particles from the statistics (:attr:`solver_ctf`); saves ``cur.ptcl_rslt``."""
        P = self.solver_ctf.solve(prv.ptcl_rslt, _ssa_io.ctf_stats.path(cur.ptcl_rslt), self.tomogram_file)
        P.save(cur.ptcl_rslt)
        self.use_ctf_stats = cur.ite
        return P

    def _stats_file(self, ite, path, name):
        """File of the statistics of iteration ite, None when disabled (0) or missing (a warning)."""
        if ite < 1:
            return None
        p = self._stats_ptcl(ite, name.lower())
        if p is None:
            raise ValueError(self._kept_message('The %s statistics of iteration %d are not kept' % (name, ite)))
        f = path(p)
        if not _file_exists(f):
            _warnings.warn('The %s statistics of iteration %d (%s) do not exist: not used.' % (name, ite, f),
                           RuntimeWarning, stacklevel=3)
            return None
        return f

    def _mask_radius(self, prv):
        """Particle radius (Angstroms) from the reference mask: 90th percentile of the distance from the box centre
        of the voxels above 0.5; None without a mask."""
        refs = _ssa_data.Reference(prv.reference)
        r = 0.0
        for msk in refs.msk:
            if not msk or not _file_exists(msk):
                continue
            vol, apix = _mrc_read(msk)
            c = _np.argwhere(vol > 0.5) - _np.array(vol.shape) // 2
            if len(c):
                r = max(r, float(_np.percentile(_np.linalg.norm(c, axis=1), 90)) * float(apix[0]))
        return r if r > 0 else None

    def _solve_highres(self, ptcls, cur, prv):
        """Particles of the reconstruction from the reliability (:meth:`_reliability`), which is saved with the
        particles of the iteration."""
        R = self._reliability(cur, prv, ptcls)
        self._rel_cache = None
        if R is not None:
            R = _ssa_io.reliability.match(R, ptcls)
        P = self.solver_highres.apply(ptcls, R, cc_threshold=self.cc_threshold)
        if R is not None:
            _ssa_io.reliability.write(_ssa_io.reliability.path(cur.ptcl_rslt), R)
        return P

    def _reliability(self, cur, prv, ptcls):
        """Reliability of the iteration (:mod:`susan.io.reliability`), None without :attr:`solver_highres` or anything
        to give it.  The parent's file when it was made from the statistics in use (:attr:`initial_reliability` for
        iteration 0, while there are none), else :meth:`SolverHighRes.components` of the statistics of
        :attr:`use_2d_stats` and :attr:`use_ctf_stats`.  ptcls: Particles or a path, read only when needed."""
        if self.solver_highres is None:
            return None
        key = (self.use_2d_stats, self.use_ctf_stats)
        tag = (cur.ite_dir, prv.ptcl_rslt, key)
        c = getattr(self, '_rel_cache', None)
        if c is not None and c[0] == tag:
            return c[1]
        load = lambda: _ssa_data.Particles(ptcls) if isinstance(ptcls, str) else ptcls
        R, how = None, None
        f = self.initial_reliability if prv.ite == 0 else _ssa_io.reliability.path(prv.ptcl_rslt)
        if f and _file_exists(f):
            Rp = _ssa_io.reliability.read(f)
            src = (0, 0) if prv.ite == 0 else Rp['source']
            if src == key and (prv.ite == 0 or Rp['weights'] in (None, self.solver_highres.weights)):
                R = _ssa_io.reliability.match(Rp, load())
                how = 'initial_reliability' if prv.ite == 0 else ('iteration %d' % prv.ite)
        elif prv.ite == 0 and f:
            raise ValueError('initial_reliability %s does not exist.' % f)
        if R is None and key != (0, 0):
            P = load()
            f2d = self._stats_file(self.use_2d_stats, _ssa_io.ali_stats.path, '2D')
            fct = self._stats_file(self.use_ctf_stats, self._ctf_stats_path, 'CTF')
            null = self._null_baseline(P) if f2d is not None else None
            R = self.solver_highres.components(P, f2d, fct, self.tomogram_file, null_baseline=null,
                                               radius=self._mask_radius(prv),
                                               latest='ctf' if self.use_ctf_stats > self.use_2d_stats else '2d')
            how = 'statistics: 2D %s, CTF %s' % (
                ('iteration %d (%s baseline)' % (key[0], 'null' if null is not None else 'second peak')) if f2d else 'none',
                ('iteration %d' % key[1]) if fct else 'none')
            if all(R[k] is None for k in _ssa_io.reliability.COMPONENTS):
                R = None
        if R is not None:
            R['source'] = key
            print('    Reliability from %s: %s.' % (how, ', '.join(
                k for k in _ssa_io.reliability.COMPONENTS if R[k] is not None)))
        self._rel_cache = (tag, R)
        return R

    def _anchored_input(self, prv, cur):
        """2-D regularized aligner input: the particles of prv with the poses (prj_eu, prj_t) of the anchor, so that
        the priors are centred on it.  The anchor is the input of the first regularized iteration of the chain; each
        regularized iteration keeps it in ``anchor.ptclsraw`` for the next one.  Returns its path."""
        f = prv.ite_dir + _ANCHOR_FILE if prv.ite_dir else ''
        if not (f and _file_exists(f)):
            _shutil.copyfile(prv.ptcl_rslt, cur.ite_dir + _ANCHOR_FILE)
            print('    Anchor: the input poses (first regularized iteration).')
            return prv.ptcl_rslt
        Q = _ssa_data.Particles(prv.ptcl_rslt)
        A = _ssa_data.Particles(f)
        if not (_np.array_equal(Q.ptcl_id, A.ptcl_id) and _np.array_equal(Q.tomo_id, A.tomo_id)
                and Q.prj_eu.shape == A.prj_eu.shape):
            raise RuntimeError('The anchor %s does not match the particles %s.' % (f, prv.ptcl_rslt))
        Q.prj_eu[:] = A.prj_eu
        Q.prj_t[:] = A.prj_t
        _shutil.copyfile(f, cur.ite_dir + _ANCHOR_FILE)
        out = cur.ite_dir + 'aligner_input.ptclsraw'
        Q.save(out)
        print('    Anchor: the poses of the regularized chain (from %s).' % f)
        return out

    def _aligner_input(self, prv, cur, R):
        """3-D aligner input: the particles of prv with prj_w = sqrt(prj_w scale) and def_ExFl += B_tilt (relative to
        the best tilt of each tomogram and half-set) + B_shift + B_ang; returns its path."""
        Q = _ssa_data.Particles(prv.ptcl_rslt)
        R = _ssa_io.reliability.match(R, Q)
        n, K = Q.prj_w.shape
        on = Q.prj_w > 0
        w = Q.prj_w.astype(_np.float64)
        if R['scale'] is not None:
            w = w * R['scale']
        Q.prj_w[:] = _np.sqrt(_np.maximum(w, 0)) * on
        E = _np.zeros((n, K))
        for k in ('b_shift', 'b_ang'):
            if R[k] is not None:
                E += R[k]
        if R['b_tilt'] is not None:
            tid, hid = Q.tomo_id.flatten(), Q.half_id.flatten()
            B = _np.asarray(R['b_tilt'], dtype=_np.float64)
            for t, h in set(zip(tid, hid)):
                m = (tid == t) & (hid == h)
                if _np.isfinite(B[m]).any():
                    E[m] += _np.nan_to_num(B[m] - _np.nanmin(B[m]))
        Q.def_ExFl[:, :K] = Q.def_ExFl[:, :K] + E
        print('    Aligner input from the reliability: prj_w = sqrt(prj_w scale) median %.3f, def_ExFl += median %.1f A^2 '
              '(p99 %.1f).' % (_np.median(Q.prj_w[on]) if on.any() else 0, _np.median(E[on]) if on.any() else 0,
                               _np.percentile(E[on], 99) if on.any() else 0))
        out = cur.ite_dir + 'aligner_input.ptclsraw'
        Q.save(out)
        return out

    @staticmethod
    def _restore_fields(ptcls_in, ptcls_out):
        """The reliability fields of the input (prj_w, def_mres, def_Bfct, def_ExFl) back in the aligned particles."""
        P, O = _ssa_data.Particles(ptcls_in), _ssa_data.Particles(ptcls_out)
        if not (_np.array_equal(P.ptcl_id, O.ptcl_id) and _np.array_equal(P.tomo_id, O.tomo_id)):
            raise RuntimeError('The aligned particles are not the input particles: %s' % ptcls_out)
        for f in ('prj_w', 'def_mres', 'def_Bfct', 'def_ExFl'):
            getattr(O, f)[:] = getattr(P, f)
        O.save(ptcls_out)

    # ------------------------------------------------------------------
    # Null of the 2-D statistics
    # ------------------------------------------------------------------

    def _null_dir(self):
        return self.prj_name + '/null/'

    def _null_setup(self):
        """The settings a null depends on (written to and compared with ``null/null.json``)."""
        a = self.aligner
        return dict(box_size=int(self.box_size), tomogram_file=str(self.tomogram_file),
                    highpass=float(a.bandpass.highpass), lowpass=float(a.bandpass.lowpass), rolloff=float(a.bandpass.rolloff),
                    cc_type=str(a.cc_type), ctf_correction=str(a.ctf_correction), extra_padding=int(a.extra_padding),
                    offset_span=[float(v) for v in a.offset.span], offset_step=float(a.offset.step),
                    offset_type=str(a.offset.kind), halfsets_independ=bool(a.halfsets_independ))

    def update_null(self, iter_base, kind='rot90'):
        """Null of the 2-D statistics, kept in ``{project}/null/`` and used by the 2-D iterations until updated.

        Null references are made from the maps of iteration ``iter_base`` (:func:`susan.utils.null_map`), following
        the half-map policy of :attr:`aligner` (with ``halfsets_independ`` each half map gives its half's null), and
        the particles of ``iter_base`` are aligned to them in 2-D with the current :attr:`aligner` settings. The CC
        baseline (median null peak per tomogram, half-set and tilt) and a descriptor of the setup
        (``null.json``) are kept; the alignment outputs are removed. Before use the descriptor is compared with the
        setup of the iteration (a warning when they differ). Without a null the weights use the second CC peak,
        which matches it on EMPIAR-10064 (same reconstruction).

        Parameters
        ----------
        iter_base : int or str
            Iteration whose maps and particles are used (a number, ``'current'``, ``'previous'`` or a checkpoint).
        kind : str
            ``'rot90'`` (the map rotated 90 degrees about y; default) or ``'phase_random'``.
        """
        base = self.iteration_files(iter_base)
        d = self._null_dir()
        if not _file_exists(d):
            _mkdir(d)
        refs = _ssa_data.Reference(base.reference)
        halves = bool(self.aligner.halfsets_independ)
        for i in range(refs.n_refs):
            msk, _ = _mrc_read(refs.msk[i])
            srcs = (('h1', refs.h1), ('h2', refs.h2)) if halves else (('ref', refs.ref),)
            for name, lst in srcs:
                vol, apix = _mrc_read(lst[i])
                out = d + 'null_class%03d_%s.mrc' % (i + 1, name)
                _mrc_write(_ssa_utils.null_map(vol, msk, kind, seed=i).astype(_np.float32), out, apix)
                lst[i] = out
        refs.save(d + 'null.refstxt')
        a = self.aligner
        prev = (a.output_type, a.dimensionality, a.cone, a.inplane)
        a.output_type, a.dimensionality = 'alignment_stats', 2
        a.cone, a.inplane = type(a.cone)(0, 1), type(a.inplane)(0, 1)
        a.list_gpus_ids, a.verbosity = self.list_gpus_ids, self.verbosity
        out = d + 'null_ali.ptclsraw'
        print('  [Null] Aligning the particles of iteration %d to the %s null:' % (base.ite, kind))
        try:
            if self.mpi.arg > 1:
                a.mpi.cmd, a.mpi.arg = self.mpi.cmd, self.mpi.arg
                a.align_mpi(out, d + 'null.refstxt', self.tomogram_file, base.ptcl_rslt, self.box_size)
            else:
                a.align(out, d + 'null.refstxt', self.tomogram_file, base.ptcl_rslt, self.box_size)
        finally:
            a.output_type, a.dimensionality, a.cone, a.inplane = prev
        S = _ssa_io.ali_stats.read(out)
        P = _ssa_data.Particles(base.ptcl_rslt)
        cc = S['projections/stats'][..., _ssa_io.ali_stats.FIELDS.index('cc')]
        tid, hid = P.tomo_id.flatten().astype(int), P.half_id.flatten().astype(int)
        tids = _np.unique(tid)
        K = cc.shape[1]
        b = _np.full((len(tids), 3, K), _np.nan)
        for it, t in enumerate(tids):
            for h in (0, 1, 2):
                r = (tid == t) & (hid == h)
                for k in range(K):
                    v = cc[r, k]
                    v = v[_np.isfinite(v) & (v > 0)]
                    if len(v) >= 10:
                        b[it, h, k] = _np.median(v)
        _np.savez(d + 'null_baseline.npz', tomo_id=tids, baseline=b)
        with open(d + 'null.json', 'w') as fp:
            _json.dump(dict(iter_base=int(base.ite), kind=kind, setup=self._null_setup()), fp, indent=1)
        for f in (out, _ssa_io.ali_stats.path(out)):
            if _file_exists(f):
                _rm(f)
        print('  [Null] Baseline kept in %s (median %.4g).' % (d, _np.nanmedian(b)))

    def absorb_geometry(self, ite, tomos_out) -> _ssa_data.TomogramGeometryUpdater:
        """Move the per-projection geometry of iteration ``ite`` into a new tomostxt and use it from now on.

        Fits :class:`~susan.data.TomogramGeometryUpdater` on the iteration's particles and the current
        :attr:`tomogram_file`, writes ``tomos_out``, converts ``particles.ptclsraw`` and ``particles_rec.ptclsraw``
        of the iteration (crop positions and orientations unchanged; the originals are kept as
        ``*.pre_absorb.ptclsraw``) and sets :attr:`tomogram_file` to ``tomos_out``. Other binnings of the same
        tomograms: call ``to_tomograms`` of the returned updater on them.

        Parameters
        ----------
        ite : int or str
            Iteration (>= 1, ``'current'``, ``'previous'`` or a checkpoint), usually after a 2D iteration.
        tomos_out : str
            The new ``.tomostxt``.

        Returns
        -------
        TomogramGeometryUpdater
        """
        ite = self._number(ite)
        if ite < 1:
            raise ValueError('ite must be >= 1.')
        cur = self.iteration_files(ite)
        files = [f for f in (cur.ptcl_rslt, cur.ptcl_rec) if _file_exists(f)]
        bak = [f[:-len('.ptclsraw')] + '.pre_absorb.ptclsraw' for f in files]
        for b in bak:
            if _file_exists(b):
                raise RuntimeError('The geometry of iteration %d was already absorbed (%s exists).' % (ite, b))
        upd = _ssa_data.TomogramGeometryUpdater(self.tomogram_file, cur.ptcl_rslt)
        upd.to_tomograms(self.tomogram_file, tomos_out)
        for f, b in zip(files, bak):
            _shutil.copyfile(f, b)
            upd.to_particles(f, f)
        print('  [Geometry] Iteration %d -> %s:' % (ite, tomos_out))
        print('    ' + upd.summary().replace('\n', '\n    '))
        self.tomogram_file = tomos_out
        return upd

    def _null_baseline(self, ptcls):
        """(n_ptcl, K) null baseline of the particles from ``null/``, None when there is no null."""
        import json as _json
        d = self._null_dir()
        if not (_file_exists(d + 'null.json') and _file_exists(d + 'null_baseline.npz')):
            return None
        with open(d + 'null.json') as fp:
            desc = _json.load(fp)
        cur = self._null_setup()
        diff = []
        for k, v in desc['setup'].items():
            c = cur.get(k)
            if isinstance(v, float) and isinstance(c, float):
                if abs(v - c) > 0.05 * max(abs(v), abs(c), 1e-12):
                    diff.append('%s %g -> %g' % (k, v, c))
            elif v != c:
                diff.append('%s %s -> %s' % (k, v, c))
        if diff:
            _warnings.warn('The null of iteration %d was made with another setup (%s): its baseline may not apply; '
                           'call update_null.' % (desc['iter_base'], '; '.join(diff)), RuntimeWarning, stacklevel=3)
        z = _np.load(d + 'null_baseline.npz')
        tids, b = list(z['tomo_id']), z['baseline']
        n, K = ptcls.prj_w.shape
        out = _np.full((n, K), _np.nan)
        tid, hid = ptcls.tomo_id.flatten().astype(int), ptcls.half_id.flatten().astype(int)
        for i in range(n):
            if tid[i] in tids:
                kk = min(K, b.shape[2])
                out[i, :kk] = b[tids.index(tid[i]), min(max(hid[i], 0), 2), :kk]
        return out

    def _apply_cc_threshold(self, ptcls_in):
        """Zero the half-set label of low-CC particles; return selected subset."""
        for i in range(ptcls_in.n_refs):
            idx = (ptcls_in.ref_cix == i).flatten()
            if _np.any(idx):
                hid = ptcls_in.half_id[idx].flatten()
                ccc = ptcls_in.ali_cc[i, idx].flatten()

                n_h1 = (hid == 1).sum()
                n_h2 = (hid == 2).sum()

                if n_h1 > 0:
                    th1 = _np.quantile(ccc[hid == 1], 1 - self.cc_threshold)
                    hid[(hid == 1) & (ccc < th1)] = 0
                if n_h2 > 0:
                    th2 = _np.quantile(ccc[hid == 2], 1 - self.cc_threshold)
                    hid[(hid == 2) & (ccc < th2)] = 0

                ptcls_in.half_id[idx] = hid

        return ptcls_in[(ptcls_in.half_id > 0).flatten()]

    @staticmethod
    def _report_classes(ptcls_in, ptcls_out):
        """One line per class: particles, used in the reconstruction, half-set ratio of the used."""
        cin, cout = ptcls_in.ref_cix.flatten(), ptcls_out.ref_cix.flatten()
        hid = ptcls_out.half_id.flatten()
        for i in range(ptcls_in.n_refs):
            n_h1, n_h2 = ((cout == i) & (hid == 1)).sum(), ((cout == i) & (hid == 2)).sum()
            print('    Class %2d: %7d particles [%7d used] H1/H2 ratio: %s.' % (
                i + 1, (cin == i).sum(), n_h1 + n_h2, ('%.2f' % (n_h1 / n_h2)) if n_h2 > 0 else '-'))

    def _apply_tilt_limit(self, ptcls_out):
        """Zero projections outside the allowed tilt range."""
        tomos = _ssa_data.Tomograms(filename=self.tomogram_file)
        prj_w = _np.copy(ptcls_out.prj_w)
        v = self.max_tilt_reconstruction
        src = 'nominal tilt' if self.use_nominal else 'proj_eZYZ'
        if isinstance(v, (list, tuple, _np.ndarray)):
            v = _np.asarray(v, dtype=_np.float32)
            print('    Restricting reconstruction to tilt range [%.2f, %.2f] degrees (%s).'
                  % (v.min(), v.max(), src))
            _ssa_data.Particles.Geom.enable_by_tilt_range(
                ptcls_out, tomos, tilt_deg_min=v.min(), tilt_deg_max=v.max(),
                use_nominal=self.use_nominal)
        else:
            print('    Restricting reconstruction to %.2f maximum tilt (%s).' % (v, src))
            _ssa_data.Particles.Geom.enable_by_tilt(
                ptcls_out, tomos, tilt_deg_max=v, use_nominal=self.use_nominal)
        ptcls_out.prj_w = ptcls_out.prj_w * prj_w

    def _apply_discard_oversampled_views(self, ptcls_out):
        """Subsample particles to flatten preferential orientation."""
        v = self.discard_oversampled_views
        if isinstance(v, dict):
            kwargs = dict(v)
        else:
            kwargs = {'k_per_bin': int(v)}
        kwargs.setdefault('bin_size_deg', 5.0)
        kwargs.setdefault('k_per_bin', 1)
        n_before = ptcls_out.n_ptcl
        ptcls_out = _ssa_data.Particles.Geom.discard_oversampled_views(
            ptcls_out, **kwargs)
        print('    Flattening orientation: kept %d / %d particles '
              '(bin_size_deg=%.2f, k_per_bin=%d).' % (
                  ptcls_out.n_ptcl, n_before,
                  kwargs['bin_size_deg'], kwargs['k_per_bin']))
        return ptcls_out

    # ------------------------------------------------------------------
    # Iteration orchestration
    # ------------------------------------------------------------------

    def run_iteration(self, ite, label=None) -> float | _np.ndarray:
        """Run iteration *ite* from iteration ``ite - 1``, or skip the seed iteration.

        For ``ite >= 1`` the iteration runs and is recorded (history, fsc.npz,
        current / previous); an existing number is overwritten and its old
        history entry marked replaced.  Iteration ``0`` is the project
        seed and cannot be processed: a warning is issued, the iteration is
        skipped, and the configured starting lowpass is returned instead —
        the lowpass of :attr:`aligner` for a 3-D/2-D iteration or
        :attr:`ctf_refiner` for a CTF iteration.  For a multi-reference
        project (initial reference holding more than one map) a
        :class:`numpy.ndarray` of length ``n_refs`` filled with that value is
        returned, matching the per-reference shape of a real iteration's
        result; otherwise a scalar ``float``.

        Parameters
        ----------
        ite : int
        label : str, optional
            Kept in the history.

        Returns
        -------
        float or numpy.ndarray
        """
        if ite < 1:
            _warnings.warn(
                'run_iteration(%d): iteration 0 is the project seed and cannot '
                'be run; returning the configured starting lowpass instead.'
                % ite, stacklevel=2)
            print('============================')
            print('Project: %s (Iteration %d) Skipped.' % (self.prj_name, ite))
            if self._validate_iteration_type() == 'ctf':
                lowpass = self.ctf_refiner.bandpass.lowpass
            else:
                lowpass = self.aligner.bandpass.lowpass
            n_refs = _ssa_data.Reference(self.path_refstxt(0)).n_refs
            if n_refs > 1:
                return _np.full(n_refs, lowpass, dtype=_np.float32)
            return lowpass

        return self._run(int(ite), int(ite) - 1, label)

    def run(self, label=None) -> float | _np.ndarray:
        """Run the next iteration from :attr:`current`.

        The number is the highest one run so far plus one, so an iteration run
        after :meth:`restore` never reuses a number.  (:class:`SubtomoAvgRolling`
        uses :attr:`current` plus one instead and replaces the old one.)

        Parameters
        ----------
        label : str, optional
            Kept in the history.

        Returns
        -------
        float or numpy.ndarray
            Estimated resolution in Fourier pixels.
        """
        return self._run(self._next_number(), self.current, label)

    def _next_number(self) -> int:
        st = self._state()
        return max([e['ite'] for e in st['history']] + [int(st['current'][0])]) + 1

    def _target_dir(self, n) -> str:
        return _ITE_DIR % n

    def _before_run(self, n, type_name):
        pass

    def _after_run(self, n, cur):
        pass

    def _run(self, n, parent, label):
        """Run iteration n from parent and record it."""
        st = self._prj
        type_name = _TYPE_NAMES[self._validate_iteration_type()]
        self._before_run(n, type_name)
        pn, pd = self._locate(parent)
        target = self._target_dir(n)
        st['running'] = [n, target]
        self._save()
        solvers = (('2d', self.solver_2d), ('ctf', self.solver_ctf), ('highres', self.solver_highres))
        for _, sv in solvers:
            if sv is not None:
                sv.last_summary = None
        if self.map_denoiser is not None:
            self.map_denoiser.last_summary = None
        self._fsc_last = None

        start_time = _ssa_utils.time_now()
        print('============================')
        print('Project: %s (Iteration %d)' % (self.prj_name, n))
        cur, prv = self.setup_iteration(n, parent)
        self.run_estimation(cur, prv)
        self.select_particles(cur, prv)
        self.run_reconstruction(cur, prv)
        rslt = self.run_postprocessing(cur, prv)
        elapsed = _ssa_utils.time_now() - start_time

        rows = self._fsc_last
        if rows is None:
            refs = _ssa_data.Reference(cur.reference)
            rows = [_ssa_utils.fsc_get(refs.h1[i], refs.h2[i], refs.msk[i] or None) for i in range(refs.n_refs)]
        self._write_fsc_row(n, rows)
        entry = dict(ite=n, type=type_name, parent=pn)
        if label:
            entry['label'] = str(label)
        entry['dur'] = round(elapsed.total_seconds(), 1)
        sums = {k: sv.last_summary for k, sv in solvers if sv is not None and sv.last_summary is not None}
        if self.map_denoiser is not None and self.map_denoiser.last_summary is not None:
            sums['denoiser'] = self.map_denoiser.last_summary
        if sums:
            entry['sum'] = sums
        for e in st['history']:
            if e['ite'] == n and not e.get('replaced'):
                e['replaced'] = True
        st['history'].append(entry)
        st['previous'] = [pn, pd]
        st['current'] = [n, target]
        st['running'] = None
        self._after_run(n, cur)
        self._save()
        print('Iteration %d Finished [Elapsed time: %.1f seconds (%s)]'
              % (n, elapsed.total_seconds(), str(elapsed)))
        return rslt

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save_checkpoint(self, name=None):
        """Name the current iteration so that :meth:`restore` can return to it (in a rolling project, a copy).

        Parameters
        ----------
        name : str, optional
            Default ``ite_NNNN`` (the current iteration).  An existing name is an error.
        """
        self._checkpoint(name, 'manual')

    def _checkpoint(self, name, why):
        st = self._prj
        n, d = self._locate('current')
        if n < 1:
            raise ValueError('Nothing to checkpoint: project %s is at the seed.' % self.prj_name)
        name = name or _ITE_DIR % n
        if name in st['checkpoints']:
            raise ValueError('Checkpoint %r exists (iteration %d).' % (name, st['checkpoints'][name]['ite']))
        c = dict(ite=n, why=why)
        if self.use_2d_stats or self.use_ctf_stats:
            c['use'] = [self.use_2d_stats, self.use_ctf_stats]
        c.update(self._copy_checkpoint(name, d))
        st['checkpoints'][name] = c
        self._save()
        print('  [Checkpoint] %s: iteration %d (%s).' % (name, n, why))

    def _copy_checkpoint(self, name, src) -> dict:
        return {}

    def restore(self, name=None):
        """Make a checkpoint the current iteration; the next one starts from it.

        The number of that next iteration depends on the project type.
        :class:`SubtomoAvg` keeps every iteration folder, so it gets a new
        number (the highest run so far plus one).  :class:`SubtomoAvgRolling`
        keeps no folders for the old branch, so it reruns ``current + 1`` and
        replaces it: its history entry is marked ``replaced``, the later
        iterations of the old branch show as ``abandoned`` in :meth:`history`,
        and the checkpoint of any iteration number that is rerun is deleted.
        The project settings (aligner, averager, iteration type, ...) are not
        restored; set them again before the next iteration.

        Parameters
        ----------
        name : str, optional
            Default: the latest checkpoint on the current lineage.
        """
        st = self._prj
        if name is None:
            lin = set(self._lineage())
            cands = [k for k, c in st['checkpoints'].items() if c['ite'] in lin]
            if not cands:
                raise ValueError(self._kept_message('No checkpoint on the current lineage of %s' % self.prj_name))
            name = max(cands, key=lambda k: st['checkpoints'][k]['ite'])
        if name not in st['checkpoints']:
            raise ValueError(self._kept_message('No checkpoint %r' % name))
        c = st['checkpoints'][name]
        self._restore_to(name, c)
        st['use_2d_stats'], st['use_ctf_stats'] = c.get('use', [0, 0])
        self._save()
        print('  [Restore] %s: iteration %d is current.' % (name, c['ite']))

    def _restore_to(self, name, c):
        st = self._prj
        n = int(c['ite'])
        st['current'] = [n, _ITE_DIR % n]
        p = self._parent(n)
        st['previous'] = [p, _ITE_DIR % p if p >= 1 else None]

    def _stats_ptcl(self, ite, kind):
        """Particles file next to the statistics of iteration ite (kind '2d' or 'ctf'), None when not kept."""
        return self.iteration_files(ite).ptcl_rslt

    def execute_iteration(self, ite) -> float | _np.ndarray:
        """Alias of :meth:`run_iteration`, for backward compatibility with
        :class:`~susan.project.STA.STA`."""
        return self.run_iteration(ite)

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def run_estimation(self, cur, prv):
        """Run alignment or CTF refinement (dispatches on :attr:`iteration_type`).

        Parameters
        ----------
        cur, prv : _IterationFiles
        """
        ite_type = self._validate_iteration_type()
        if ite_type == 'ctf':
            self._run_ctf_refinement(cur, prv)
        else:
            self._run_alignment(cur, prv, ite_type)

    def select_particles(self, cur, prv):
        """Classify, regularise, threshold, and write ``cur.ptcl_rec``.

        Parameters
        ----------
        cur, prv : _IterationFiles
        """
        print('  [Aligned particles] Processing:')
        f_rel = _ssa_io.reliability.path(cur.ptcl_rslt)
        if _file_exists(f_rel):
            _rm(f_rel)
        ptcls_in = _ssa_data.Particles(cur.ptcl_rslt)
        ite_type = self._validate_iteration_type()
        ali_out = self.aligner.output_type if ite_type == 2 else None

        if ali_out == 'alignment_stats':
            ptcls_in = self._solve_2d(ptcls_in, cur, prv)
        if ali_out == 'alignment_covar':
            self._covar_2d(cur)
        if ite_type == 'ctf' and self.ctf_refiner.output_type == 'refinement_stats':
            ptcls_in = self._solve_ctf(cur, prv)
        if ite_type == 'ctf' and self.ctf_refiner.output_type == 'refinement_covar':
            self._covar_ctf(cur)
        if ite_type == 'ctf' and self.smooth_ctf:
            self._smooth_ctf_parameters(ptcls_in, cur, prv)

        if ptcls_in.n_refs > 1:
            ptcls_in.ref_cix = _np.argmax(ptcls_in.ali_cc, axis=0).astype(_np.uint32)
            if type(self.reweight_classification) is bool:
                if self.reweight_classification:
                    total = ptcls_in.ali_cc.sum(axis=0)
                    total[total == 0] = 1
                    ptcls_in.ali_cc = ptcls_in.ali_cc / total
            elif isinstance(self.reweight_classification, (int, float)):
                ptcls_in.ali_cc = _ml_class_weights(
                    ptcls_in.ali_cc.astype(_np.float64),
                    float(self.reweight_classification)).astype(ptcls_in.ali_cc.dtype)
            ptcls_in.save(cur.ptcl_rslt)

        if self.solver_highres is not None:
            ptcls_out = self._solve_highres(ptcls_in, cur, prv)
        else:
            ptcls_out = self._apply_cc_threshold(ptcls_in)

        v = self.discard_oversampled_views
        flatten_active = (v is not None) and (
            isinstance(v, dict) or v >= 1)
        if flatten_active:
            ptcls_out = self._apply_discard_oversampled_views(ptcls_out)

        v = self.max_tilt_reconstruction
        tilt_active = (v is not None) and (
            isinstance(v, (list, tuple, _np.ndarray)) or v >= 0)
        if tilt_active:
            self._apply_tilt_limit(ptcls_out)

        self._report_classes(ptcls_in, ptcls_out)
        ptcls_out.save(cur.ptcl_rec)
        print('  [Aligned particles] Done.')

    def run_reconstruction(self, cur, prv):
        """Reconstruct reference maps and update ``cur.reference``.

        Parameters
        ----------
        cur, prv : _IterationFiles
        """
        self.averager.list_gpus_ids   = self.list_gpus_ids
        self.averager.verbosity       = self.verbosity

        print('  [Reconstruct Maps] Start:')
        t0 = _ssa_utils.time_now()
        if self.mpi.arg > 1:
            self.averager.mpi.cmd = self.mpi.cmd
            self.averager.mpi.arg = self.mpi.arg
            self.averager.reconstruct_mpi(
                cur.ite_dir + 'map', self.tomogram_file, cur.ptcl_rec, self.box_size)
        else:
            self.averager.reconstruct(
                cur.ite_dir + 'map', self.tomogram_file, cur.ptcl_rec, self.box_size)
        elapsed = _ssa_utils.time_now() - t0
        print('  [Reconstruct Maps] Finished. Elapsed time: %.1f seconds (%s).'
              % (elapsed.total_seconds(), str(elapsed)))

        refs = _ssa_data.Reference(prv.reference)
        for i in range(refs.n_refs):
            refs.ref[i] = cur.ite_dir + 'map_class%03d.mrc'       % (i + 1)
            h1 = cur.ite_dir + 'map_class%03d_half1.mrc' % (i + 1)
            h2 = cur.ite_dir + 'map_class%03d_half2.mrc' % (i + 1)
            refs.h1[i]  = h2 if self.cross_halfmaps else h1
            refs.h2[i]  = h1 if self.cross_halfmaps else h2
        refs.save(cur.reference)

    def run_postprocessing(self, cur, prv) -> float | _np.ndarray:
        """Compute FSC-based resolution estimates and run :attr:`map_denoiser`.

        Parameters
        ----------
        cur, prv : _IterationFiles

        Returns
        -------
        float or numpy.ndarray
            Estimated resolution in Fourier pixels (from the raw half maps).
        """
        refs = _ssa_data.Reference(cur.reference)
        if refs.n_refs == 1:
            print('  [FSC Calculation] Start (1 reference):')
        else:
            print('  [FSC Calculation] Start (%d references):' % refs.n_refs)

        rslt = _np.zeros(refs.n_refs)
        self._fsc_last = []
        for i in range(refs.n_refs):
            fsc = _ssa_utils.fsc_get(refs.h1[i], refs.h2[i], refs.msk[i])
            self._fsc_last.append(fsc)
            _, pix_size, _ = _mrc_get_info(refs.ref[i])
            fsc_rslt = _ssa_utils.fsc_analyse(fsc, pix_size, self.fsc_threshold)
            print('    - Reference %2d: %7.3f angstroms [%d fourier pixels]'
                  % (i + 1, fsc_rslt.res, fsc_rslt.fpix))
            rslt[i] = fsc_rslt.fpix

        if self.map_denoiser is not None:
            print('  [Map denoiser] Start:')
            self.map_denoiser(self, cur, prv)
            print('  [Map denoiser] Done.')

        return rslt[0] if refs.n_refs == 1 else rslt


###########################################################################
# SubtomoAvgRolling — two slots and checkpoints instead of every iteration
###########################################################################

class SubtomoAvgRolling(SubtomoAvg):
    """Subtomogram averaging project that keeps only the current iteration, its parent and checkpoints.

    Same interface as :class:`SubtomoAvg`; the storage differs: iterations alternate between ``slot_a/`` and
    ``slot_b/`` (an iteration reads its parent and writes the slot that does not hold :attr:`current`, so a slot,
    and any ``path_*`` into it, is overwritten two iterations later), the latest 2-D and CTF statistics are kept in
    ``stats/``, and checkpoints are full copies in ``ckpt_<name>/`` (with the statistics in use, and
    ``reference.refstxt`` pointing to the copy, relative or absolute as written).  ``project.json`` and ``fsc.npz``
    keep the record and the FSC of every iteration.  One project per box size and tomogram file.

    Iterations run with :meth:`run` (or :meth:`run_iteration` with the next number), which is always
    :attr:`current` plus one.  Checkpoints: manual (:meth:`save_checkpoint`), before an iteration of another type
    (the last of a type is kept; see :attr:`checkpoint_type_change`) and every :attr:`checkpoint_every` iterations.
    :meth:`restore` makes a checkpoint current without copying: the next iteration reads it, and there is no
    previous iteration until then.  That iteration reruns the number that follows the checkpoint and replaces it
    (see :meth:`restore`); a checkpoint of a rerun number is deleted, as it holds the replaced iteration.

    Attributes
    ----------
    checkpoint_every : int
        Automatic checkpoint every N iterations (by number), ``0`` off.  Default ``0``.
    checkpoint_type_change : bool
        Automatic checkpoint of the current iteration just before an iteration of another type (3D, 2D or CTF)
        runs, unless that iteration already has a checkpoint.  Default ``True``.
    """

    _ROLLING = True

    def __init__(self, prj_name, box_size=None, overwrite=False):
        super().__init__(prj_name, box_size, overwrite)
        self.checkpoint_every = 0
        self.checkpoint_type_change = True

    def run_iteration(self, ite, label=None) -> float | _np.ndarray:
        """Run iteration *ite*, which must be the next one (as :meth:`run`): :attr:`current` plus one."""
        if int(ite) != self._next_number():
            raise ValueError('Project %s is rolling: the next iteration is %d, not %d (use run()).'
                             % (self.prj_name, self._next_number(), ite))
        return self._run(int(ite), self.current, label)

    def _next_number(self) -> int:
        """:attr:`current` plus one.  After :meth:`restore` this reruns the number that follows the checkpoint: the
        old entry of that number is marked ``replaced`` and later iterations of the old branch stay in the history
        as abandoned (a rolling project keeps no folders for them anyway)."""
        return int(self._state()['current'][0]) + 1

    def _target_dir(self, n) -> str:
        return _SLOTS[1] if self._prj['current'][1] == _SLOTS[0] else _SLOTS[0]

    def _before_run(self, n, type_name):
        if not self.checkpoint_type_change:
            return
        st = self._prj
        c, d = st['current']
        e = self._entry(c)
        if c >= 1 and d in _SLOTS and e is not None and e.get('type', type_name) != type_name \
                and not any(k['ite'] == c for k in st['checkpoints'].values()):
            self._checkpoint(None, 'type')

    def _drop_replaced_checkpoints(self, n):
        """Delete the checkpoints of iteration n: n was just rerun, so they hold the replaced one."""
        st = self._prj
        for k in [k for k, c in st['checkpoints'].items() if int(c['ite']) == n]:
            dst = self._file(_CKPT_PREFIX + k)
            if _file_exists(dst):
                _shutil.rmtree(dst)
            del st['checkpoints'][k]
            _warnings.warn('Checkpoint %r held the replaced iteration %d: deleted.' % (k, n), stacklevel=3)

    def _after_run(self, n, cur):
        st = self._prj
        self._drop_replaced_checkpoints(n)
        stats = st.setdefault('stats', {})
        for kind, use, files in (('2d', self.use_2d_stats, (_ssa_io.ali_stats.path(cur.ptcl_rslt),)),
                                 ('ctf', self.use_ctf_stats, (_ssa_io.ctf_stats.path(cur.ptcl_rslt),
                                                              _ssa_io.ali_stats.path(cur.ptcl_rslt)))):
            if use != n:
                continue
            dst = self._file(_STATS_DIR + '/' + kind)
            if _file_exists(dst):
                _shutil.rmtree(dst)
            _makedirs(dst)
            for f in files:
                if _file_exists(f):
                    _shutil.copy2(f, dst)
            stats[kind] = [n, _STATS_DIR + '/' + kind]
        if self.checkpoint_every > 0 and n % self.checkpoint_every == 0 \
                and (_ITE_DIR % n) not in st['checkpoints']:
            self._checkpoint(None, 'every')

    def _stats_ptcl(self, ite, kind):
        st = self._prj
        r = st.get('running')
        if r is not None and int(r[0]) == ite:
            return self.iteration_files(ite).ptcl_rslt
        rec = st.get('stats', {}).get(kind)
        if rec is not None and int(rec[0]) == ite:
            return self._file(rec[1] + '/particles.ptclsraw')
        return None

    def _copy_checkpoint(self, name, src) -> dict:
        """Copy the folder src and the kept statistics to ckpt_<name>; its reference.refstxt points to the copy."""
        dname = _CKPT_PREFIX + name
        dst = self._file(dname)
        if _file_exists(dst):
            _warnings.warn('%s exists without a checkpoint record: replaced.' % dst, stacklevel=3)
            _shutil.rmtree(dst)
        _shutil.copytree(self._file(src), dst)
        kept = {}
        for kind, rec in self._prj.get('stats', {}).items():
            _shutil.copytree(self._file(rec[1]), dst + '/' + _STATS_DIR + '/' + kind)
            kept[kind] = int(rec[0])
        f = dst + '/reference.refstxt'
        if _file_exists(f):
            refs = _ssa_data.Reference(f)
            for lst in (refs.ref, refs.h1, refs.h2):
                for i in range(refs.n_refs):
                    lst[i] = _swap_dir(lst[i], src, dname)
            refs.save(f)
        return dict(stats=kept) if kept else {}

    def _restore_to(self, name, c):
        st = self._prj
        dname = _CKPT_PREFIX + name
        st['current'] = [int(c['ite']), dname]
        st['previous'] = None
        st['stats'] = {k: [n, dname + '/' + _STATS_DIR + '/' + k] for k, n in c.get('stats', {}).items()}

