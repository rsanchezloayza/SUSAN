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

import warnings as _warnings
from os.path import exists as _file_exists

import numpy as _np
import torch as _torch

import susan.data as _ssa_data
from susan.io.mrc import read as _mrc_read
from susan.denoise import MapDenoiser as _MapDenoiser, MapContext as _MapContext

from ._noise2noise   import Noise2Noise, Noise2NoiseTrainer, _canonical_state
from ._volume_pairs  import VolumePairs

MODEL_FILE   = 'n2n.pth'
TMP_NAME     = 'n2n_tmp'
FILE_VERSION = 1


class _Source:
    """Particles, tomograms, averager, box and masks for building pairs."""

    def __init__(self, ptcls, tomos, avgr, box, masks):
        self.ptcls, self.tomos, self.avgr, self.box, self.masks = ptcls, tomos, avgr, box, masks


class N2N(_MapDenoiser):
    """Noise2Noise map denoiser: network, training pairs and training in one object.

    .. warning:: **Experimental.**

    Pairs are reconstructions of two disjoint random particle subsets (unequal with :attr:`ratios`); the
    network (bias-free, so ``f(a y) = a f(y)``) learns to predict one from the other.  As
    ``mngr.map_denoiser`` it calls :meth:`fine_tune` every iteration from the particles that made the maps,
    warm-started from the previous iteration's ``n2n.pth`` (or the network in memory), and saves
    ``n2n.pth`` in the iteration folder.  One network is shared by all classes; ``mode = 'halves'`` keeps
    one network per half set, each trained on its half only.

    Parameters
    ----------
    arch : str
        ``'convnet'`` or ``'unet'``.  Default: ``'convnet'``.
    depth : int
        Blocks (convnet) or levels (unet).  Default: ``3``.
    n_feat : int
        Feature channels.  Default: ``32``.
    gpus : list of int
        CUDA devices.  Default: ``[0]``.

    Attributes
    ----------
    averager : :class:`~susan.modules.Averager` or None
        Averager for the pairs when no project is given (a project's averager is used otherwise).
    mask : str, numpy.ndarray or None
        Mask for the crop (bounding box + :attr:`crop_pad`) and the solvent fill, in training and, inside a
        project, in the denoising of every reference.  ``None``: the project's masks (their union for
        training, each reference's own mask for its maps).  Needed without a project.
    n_pairs : int
        Reconstruction passes per call (each gives one pair per class).  Default: ``8``.
    ratios : float or sequence
        Fraction of the particles in the smaller subset of a pair, in ``(0, 0.5]``.  Default: ``(1/2,)``.
    held_out : float
        Fraction of particles left out of training (same particles every call); one validation pair per
        class from them.  ``0`` (default): no validation.
    min_particles : int
        A class is left out of a pass when the smaller subset has fewer particles.  Default: ``20``.
    sigma_ang_3D, sigma_ang_2D, sigma_def : float or (float, float)
        Perturbations of the smaller subset (see :meth:`VolumePairs.populate`); training is then
        directional.  Default: ``0``.
    tmp_base : str or None
        Prefix of the temporary reconstructions (``None``: ``n2n_tmp`` in the iteration folder, or the
        working folder without a project).  Deleted after use.
    loss : str
        ``'l1'`` (default) or ``'l2'``.
    lr, n_epochs, batch_size : float, int, int
        Default: ``1e-4``, ``20``, ``1``.
    patience : int or None
        Early stop on the validation loss (needs :attr:`held_out` > 0); the best weights are kept.
    print_every : int
        Print the loss every N epochs (``0``: silent).  Default: ``10``.
    invert, crop_pad : bool, int
        As in :class:`~susan.denoise.MapDenoiser`; defaults ``True`` and ``8``.
    train_losses, val_losses, best_epoch
        Results of the last training (per network: lists in ``'halves'`` mode).
    """

    def __init__(self, arch: str = 'convnet', depth: int = 3, n_feat: int = 32, gpus: list = [0]):
        super().__init__()
        self.invert   = True
        self.crop_pad = 8
        self.averager = None
        self.mask     = None
        self.n_pairs  = 8
        self.ratios   = (0.5,)
        self.held_out = 0.0
        self.min_particles = 20
        self.sigma_ang_3D = 0.0
        self.sigma_ang_2D = 0.0
        self.sigma_def    = 0.0
        self.tmp_base   = None
        self.loss       = 'l1'
        self.lr         = 1e-4
        self.n_epochs   = 20
        self.batch_size = 1
        self.patience   = None
        self.print_every = 10
        self.train_losses = []
        self.val_losses   = []
        self.best_epoch   = None
        self._gpus  = list(gpus)
        self._arch  = dict(arch=arch, depth=int(depth), n_feat=int(n_feat))
        self._nets  = [self._new_net()]
        self._pairs = None
        self._tmp   = None
        self._map_mask = None

    # ------------------------------------------------------------------ networks

    def _new_net(self):
        m = Noise2Noise(gpus=self._gpus, bias_free=True, **self._arch)
        return Noise2NoiseTrainer(m, loss=self.loss)

    def _n_nets(self):
        return 2 if self.mode == 'halves' else 1

    def _match_mode(self, warn=True):
        n = self._n_nets()
        if len(self._nets) == n:
            return
        if n == 2 and len(self._nets) == 1:
            if warn:
                    _warnings.warn("mode 'halves' with one network: both halves start from a copy of it", stacklevel=3)
            t = self._new_net()
            t.model.load_state_dict(self._nets[0].model.state_dict())
            self._nets.append(t)
        else:
            raise ValueError("Two networks (pretrained with mode 'halves') but mode is %r" % self.mode)

    def _net(self, half):
        self._match_mode()
        if len(self._nets) == 2:
            if half not in (1, 2):
                raise ValueError("mode 'halves' needs half = 1 or 2")
            return self._nets[half - 1]
        return self._nets[0]

    @property
    def architecture(self):
        return dict(self._arch)

    # ------------------------------------------------------------------ persistence

    def save(self, path: str):
        """Save the network(s) (weights, optimizer state), the architecture and the loss."""
        _torch.save({
            'version': FILE_VERSION,
            'arch': self._arch,
            'bias_free': True,
            'loss': self.loss,
            'nets': [{'model_state': _canonical_state(t.model.state_dict()),
                      'optimizer': t._optimizer.state_dict() if t._optimizer is not None else None}
                     for t in self._nets],
        }, path)

    @classmethod
    def load(cls, path: str, gpus: list = [0]) -> 'N2N':
        """Build an N2N from a file of :meth:`save` (also a ``Noise2Noise.save`` or ``Noise2NoiseTrainer.save``
        file, one network); two networks set ``mode = 'halves'``."""
        ck = _torch.load(path, map_location='cpu', weights_only=True)
        arch, nets, loss, bias_free = cls._parse(ck)
        if not bias_free:
            raise ValueError('%s holds a network with biases; N2N needs a bias-free one' % path)
        obj = cls(gpus=gpus, **arch)
        obj.loss = loss or obj.loss
        obj._set_nets(nets)
        if len(nets) == 2:
            obj.mode = 'halves'
        return obj

    @staticmethod
    def _parse(ck):
        if 'nets' in ck:
            return dict(ck['arch']), ck['nets'], ck.get('loss'), bool(ck.get('bias_free', True))
        if 'state_dict' in ck:
            arch = dict(arch=str(ck['arch']), depth=int(ck['depth']), n_feat=int(ck['n_feat']))
            return arch, [{'model_state': ck['state_dict'], 'optimizer': None}], None, bool(ck.get('bias_free', False))
        arch = dict(arch=str(ck['model_arch']), depth=int(ck['model_depth']), n_feat=int(ck['model_feat']))
        return arch, [{'model_state': ck['model_state'], 'optimizer': ck.get('optimizer')}], ck.get('loss'), \
            bool(ck.get('bias_free', False))

    def _set_nets(self, nets):
        self._nets = []
        for d in nets:
            t = self._new_net()
            t.model.load_state_dict(t.model._split_state(_canonical_state(d['model_state'])))
            if d.get('optimizer') is not None:
                t._get_optimizer(self.lr, reset=True).load_state_dict(d['optimizer'])
            self._nets.append(t)

    def load_state(self, path: str):
        """Load the weights and optimizer state of a file of :meth:`save` into this object (same architecture)."""
        ck = _torch.load(path, map_location='cpu', weights_only=True)
        arch, nets, _, _ = self._parse(ck)
        if arch != self._arch:
            raise ValueError('%s has architecture %s, this N2N %s' % (path, arch, self._arch))
        self._set_nets(nets)

    # ------------------------------------------------------------------ data

    def _read_mask(self):
        if self.mask is None:
            return None
        return _mrc_read(self.mask)[0] if isinstance(self.mask, str) else _np.asarray(self.mask)

    def _source(self, src, tomos=None, ite='current'):
        from susan.project.SubtomoAvg import SubtomoAvgBase as _Prj
        if isinstance(src, _Prj):
            f = src.iteration_files(ite)
            return self._source_files(src, f.ptcl_rec, f.reference)
        if isinstance(src, tuple) and len(src) == 3 and isinstance(src[0], _Prj):
            return self._source_files(*src)
        if tomos is None:
            raise ValueError('Give a project, or particles and a tomograms file')
        if self.averager is None:
            raise ValueError('N2N.averager is needed without a project')
        msk = self._read_mask()
        if msk is None:
            raise ValueError('N2N.mask is needed without a project')
        ptcls = _ssa_data.Particles(src) if isinstance(src, str) else src
        return _Source(ptcls, tomos, self.averager, msk.shape[0], [msk])

    def _source_files(self, prj, ptcl_file, refstxt):
        avgr = self.averager if self.averager is not None else prj.averager
        if self.averager is None:
            avgr.list_gpus_ids = prj.list_gpus_ids
        msk = self._read_mask()
        if msk is None:
            refs = _ssa_data.Reference(refstxt)
            masks = [_mrc_read(m)[0] for m in refs.msk if m and _file_exists(m)]
            if not masks:
                raise ValueError('No masks in %s: set N2N.mask' % refstxt)
        else:
            masks = [msk]
        return _Source(_ssa_data.Particles(ptcl_file), prj.tomogram_file, avgr, prj.box_size, masks)

    def _buffer(self, source, n_pairs):
        n_refs = int(source.ptcls.ali_eu.shape[0])
        union = _np.zeros(source.masks[0].shape, dtype=_np.float32)
        for m in source.masks:
            union = _np.maximum(union, (m > 0).astype(_np.float32))
        size = n_pairs * n_refs
        vp = self._pairs
        box = self.crop_box(union, int(self.crop_pad or 0))
        same = (vp is not None and vp.max_vol == size and vp.box_size == source.box and
                (vp.pz0, vp.pz1, vp.py0, vp.py1, vp.px0, vp.px1) ==
                (box[0].start, box[0].stop, box[1].start, box[1].stop, box[2].start, box[2].stop))
        if not same:
            vp = VolumePairs()
            vp.set_size_mask(source.box, size, union, extra_pad=int(self.crop_pad or 0))
            self._pairs = vp
        vp.reset()
        vp.val_pairs = []
        vp.tmp_base = self.tmp_base or self._tmp or TMP_NAME
        return vp

    # ------------------------------------------------------------------ public training API

    def populate(self, src, tomos=None, ite='current', n_pairs=None, half=None, ratios=None):
        """Fill the pair buffer (cleared first) from a project iteration or from (particles, tomograms).

        Parameters
        ----------
        src : SubtomoAvg, Particles or str
            A project (any backend; with *ite*) or particles (object or ``.ptclsraw``).
        tomos : str, optional
            Tomograms file (without a project).
        ite : int or str
            Iteration of the project (``'current'``, ``'previous'``, a number or a checkpoint).
        n_pairs, ratios : optional
            Override :attr:`n_pairs` / :attr:`ratios`.
        half : int, optional
            ``1`` or ``2``: particles of that half set only.
        """
        s = self._source(src, tomos, ite)
        return self._populate(s, n_pairs, half, ratios)

    def _populate(self, s, n_pairs, half, ratios):
        n = int(self.n_pairs if n_pairs is None else n_pairs)
        vp = self._buffer(s, n)
        vp.populate(s.avgr, s.ptcls, s.tomos, num_entries=n,
                    sigma_ang_3D=self.sigma_ang_3D, sigma_ang_2D=self.sigma_ang_2D, sigma_def=self.sigma_def,
                    ratios=self.ratios if ratios is None else ratios, held_out=self.held_out, half=half,
                    min_particles=int(self.min_particles), invert=self.invert)
        if len(vp) == 0:
            raise RuntimeError('No training pairs: too few particles for min_particles = %d' % self.min_particles)
        return vp

    def _directional(self):
        return any(_np.any(_np.asarray(x, dtype=float) > 0) for x in (self.sigma_ang_3D, self.sigma_ang_2D,
                                                                       self.sigma_def))

    def train(self, n_epochs=None, lr=None, half=None, reset_optimizer=False):
        """Train the network (of *half* in ``'halves'`` mode) on the current buffer.

        ``reset_optimizer``: ``True`` starts a new Adam state (the weights are kept); ``False`` continues it
        with the new learning rate.
        """
        if self._pairs is None or len(self._pairs) == 0:
            raise RuntimeError('Empty pair buffer: call populate first')
        t = self._net(half)
        t.loss = self.loss
        val = list(self._pairs.val_pairs)
        patience = self.patience
        if patience is not None and not val:
            _warnings.warn('patience without validation pairs (held_out = 0 or too few particles): ignored',
                           stacklevel=2)
            patience = None
        t.train(self._pairs, n_epochs=int(self.n_epochs if n_epochs is None else n_epochs),
                lr=float(self.lr if lr is None else lr), batch_size=int(self.batch_size),
                print_every=int(self.print_every), directional=self._directional(),
                val_pair=val or None, patience=patience, reset_optimizer=reset_optimizer)
        return t

    def _fit(self, s, fresh, n_pairs, n_epochs, lr, ratios, reset_optimizer):
        self._match_mode(warn=not fresh)
        if fresh:
            for t in self._nets:
                t.model.reset_weights()
        halves = (1, 2) if len(self._nets) == 2 else (None,)
        res = []
        for h in halves:
            self._populate(s, n_pairs, h, ratios)
            t = self.train(n_epochs, lr, h, reset_optimizer=fresh or reset_optimizer)
            res.append((list(t.train_losses), list(t.val_losses), t.best_epoch, len(self._pairs)))
        if len(res) == 1:
            self.train_losses, self.val_losses, self.best_epoch = res[0][:3]
        else:
            self.train_losses, self.val_losses, self.best_epoch = [list(x) for x in zip(*res)][:3]
        self.last_summary = {
            'pairs': [r[3] for r in res],
            'epochs': [len(r[0]) for r in res],
            'loss': [round(r[0][-1], 6) for r in res],
            'val': [round(min(r[1]), 6) if r[1] else None for r in res],
            'best_epoch': [r[2] for r in res],
        }
        return self

    def pretrain(self, src, tomos=None, ite='current', n_pairs=None, n_epochs=None, lr=None, ratios=None):
        """Train from new weights (and a new optimizer); in ``'halves'`` mode one network per half."""
        return self._fit(self._source(src, tomos, ite), True, n_pairs, n_epochs, lr, ratios, True)

    def fine_tune(self, src, tomos=None, ite='current', n_pairs=None, n_epochs=None, lr=None, ratios=None,
                  reset_optimizer=False):
        """Continue training from the current weights and Adam state with a new buffer."""
        return self._fit(self._source(src, tomos, ite), False, n_pairs, n_epochs, lr, ratios, reset_optimizer)

    # ------------------------------------------------------------------ inference

    def apply(self, vol, ctx):
        t = self._net(ctx.half if self.mode == 'halves' else None)
        m = float(vol.mean())
        return t.predict(_np.ascontiguousarray(vol - m, dtype=_np.float32)) + m

    def denoise(self, v, half=None, mask=None):
        """Denoise one full-box volume with :attr:`invert` and the crop of *mask* (or :attr:`mask`)."""
        msk = mask if mask is not None else self._read_mask()
        if isinstance(msk, str):
            msk = _mrc_read(msk)[0]
        ctx = _MapContext(half=0 if half is None else half, mask=msk, raw=v)
        crop, w = self.crop_pad, self.prewhiten
        try:
            if msk is None:
                self.crop_pad = None
            self.prewhiten = None
            return self.process(_np.asarray(v, dtype=_np.float32), ctx)
        finally:
            self.crop_pad, self.prewhiten = crop, w

    # ------------------------------------------------------------------ the hook

    def prepare(self, prj, cur, prv):
        self._map_mask = self._read_mask()
        if self._map_mask is not None and self._map_mask.shape != (prj.box_size,) * 3:
            raise ValueError('N2N.mask has shape %s, the project box is %d' % (self._map_mask.shape, prj.box_size))
        f = prv.ite_dir + MODEL_FILE if prv is not None and prv.ite_dir else ''
        if f and _file_exists(f):
            self.load_state(f)
            print('    N2N: warm start from %s' % f)
        self._tmp = cur.ite_dir + TMP_NAME
        try:
            self._fit(self._source((prj, cur.ptcl_rec, cur.reference)), False, None, None, None, None, False)
        finally:
            self._tmp = None
        self.save(cur.ite_dir + MODEL_FILE)
        print('    N2N: %s' % self.last_summary)

    def process(self, vol, ctx):
        if self._map_mask is not None:
            ctx.mask = self._map_mask
        return super().process(vol, ctx)

    def release(self):
        self._map_mask = None
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
