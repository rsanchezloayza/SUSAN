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

import os as _os
import math as _math
import shutil as _shutil
import tempfile as _tempfile

import numpy as _np

import susan.modules as _ssa_modules
import susan.data as _ssa_data
import susan.io.mrc as _mrc
import susan.utils as _ssa_utils

__all__ = ['TomoReconstructor']

_CHUNK_BYTES = 256*2**20               # memory per z-chunk of the assembly


class TomoReconstructor:
    """Tomogram reconstruction by blocks, each CTF-corrected at its own position (3D-CTF correction).

    The tomogram is tiled by a grid of blocks that stays inside it: along each
    axis the outer patches touch the tomogram faces and the centres in between
    are evenly spaced, at most :attr:`block_size` apart (a dimension smaller
    than the patch gets one centred block).  Every block is reconstructed by :attr:`subtomorec` as a particle at the block
    centre (its per-projection defocus from its depth, see
    :meth:`susan.data.Particles.update_defocus`) in a patch of
    ``block_size + 2*overlap`` pixels (the box of :attr:`subtomorec`, whose
    ``halo`` and ``extra_padding`` set the crop and the Fourier padding).
    Each patch is weighted by a raised cosine over its outer ``2*overlap``
    pixels (none on the sides facing the tomogram faces) and the patches are
    blended with the weights normalized by their sum, so a spacing below
    :attr:`block_size` only widens the overlap; ``overlap = 0`` gives flat
    weights.  With the real-space back-projection
    (``rec_mode='wbp'``) a voxel does not depend on its block except for the
    block's defocus, so the overlap only smooths the defocus steps.

    A block whose centre falls outside the stack (or on its fill) at every
    projection has no data and is left out of the blend: its voxels take the
    neighbouring blocks where they overlap, 0 elsewhere.

    The blocks are reconstructed one Z layer at a time into a temporary
    folder next to the output (printed; removed at the end), and the output
    sections are written as soon as no later layer reaches them, so the disk
    holds at most two layers of blocks and the memory one chunk of sections.

    Lengths are in pixels of the tomogram (the stack pixel size).

    Attributes
    ----------
    tomograms : str
        ``.tomostxt`` file.  ``tomo_size`` must be set.
    block_size : int
        Largest spacing of the blocks (even).  Default ``128``.
    overlap : int
        Overlap on each side of a block, at most ``block_size/2``.
        Default ``16``.
    thickness : str
        ``'tomogram'``: the whole tomogram; ``'slab'``: only the blocks whose
        patch reaches the slab (``slab_plane`` +- ``slab_thickness``/2 of the
        tomogram); the rest stays 0.  Default ``'tomogram'``.
    subtomorec : :class:`susan.modules.SubtomoRec`
        The block reconstruction (CTF correction, GPUs, bandpass in Fourier
        pixels of the patch).  Preset: ``verbosity=0``, ``rec_mode='wbp'``,
        ``radial_wgt='sirt:5'``, ``halo='auto'``, ``extra_padding=32``,
        ``ctf_correction='phase_flip'``, ``padding_type='zero'``,
        ``normalize_type='none'``, ``normalize_output=False``,
        ``use_align=False`` (per-block normalizations would change the scale
        and the low frequencies between blocks).  ``'sirt:5'`` gives a less grainy
        tomogram for viewing and picking; ``'crowther'`` keeps the
        high-frequency amplitudes.
    verbosity : int
        ``0`` silent, ``1`` progress per layer.  Default ``1``.
    """

    def __init__(self):
        self.tomogram_file = None
        self.block_size    = 128
        self.overlap       = 16
        self.thickness     = 'tomogram'
        self.verbosity     = 1
        self.subtomorec    = _ssa_modules.SubtomoRec()
        self.subtomorec.verbosity        = 0
        self.subtomorec.rec_mode         = 'wbp'
        self.subtomorec.radial_wgt       = 'sirt:5'
        self.subtomorec.halo             = 'auto'
        self.subtomorec.extra_padding    = 32
        self.subtomorec.ctf_correction   = 'phase_flip'
        self.subtomorec.padding_type     = 'zero'
        self.subtomorec.normalize_type   = 'none'
        self.subtomorec.normalize_output = False
        self.subtomorec.use_align        = False

    @property
    def tomograms(self):
        return self.tomogram_file

    @tomograms.setter
    def tomograms(self, filename):
        self._tomos        = _ssa_data.Tomograms(filename)
        self.tomogram_file = filename

    @property
    def patch_size(self):
        """Side of the reconstructed patch, ``block_size + 2*overlap``."""
        return int(self.block_size) + 2*int(self.overlap)

    def _check(self):
        if self.tomogram_file is None:
            raise ValueError('Set tomograms first.')
        B, H = int(self.block_size), int(self.overlap)
        if B <= 0 or B % 2:
            raise ValueError('block_size must be even and positive (%d).' % B)
        if H < 0 or 2*H > B:
            raise ValueError('overlap must be in [0, block_size/2] (%d).' % H)
        if self.thickness not in ('tomogram', 'slab'):
            raise ValueError("thickness must be 'tomogram' or 'slab'.")

    @staticmethod
    def _centres(L, P, B):
        """Block centres (voxels from the tomogram corner) for patches P inside [0, L), spacing at most B."""
        if L <= P:
            return _np.array([L//2])
        n = int(_math.ceil((L - P)/float(B))) + 1
        return _np.round(P//2 + (L - P)*_np.arange(n)/float(max(n - 1, 1))).astype(int)

    def _weight(self, u, first, last):
        """1D blend weight at offsets u from the block centre; flat towards the tomogram face of an outer block."""
        h, H = self.patch_size/2.0, int(self.overlap)
        u = _np.asarray(u, _np.float64)
        a = _np.abs(u)
        if H == 0:
            w = (a < h).astype(_np.float64) + 0.5*(a == h)
        else:
            w = 0.5*(1.0 + _np.cos(_np.pi*_np.clip((a - (h - 2*H))/(2.0*H), 0.0, 1.0)))
        if first:
            w[u < 0] = 1.0
        if last:
            w[u > 0] = 1.0
        return w

    def _layer_blocks(self, cix, cz, cy, cx, size, apix):
        """(x, y) centres of the blocks of the layer at depth cz that are reconstructed."""
        X, Y = _np.meshgrid(cx, cy, indexing='xy')
        X, Y = X.ravel(), Y.ravel()
        if self.thickness == 'tomogram':
            return X, Y
        T = self._tomos
        t = float(T.slab_thickness[cix])
        if t <= 0:
            raise ValueError("thickness='slab' needs slab_thickness > 0 in the tomograms.")
        a, b, c0 = (float(v) for v in T.slab_plane[cix])
        h = self.patch_size/2.0
        zs = []
        for sx in (-h, h):
            for sy in (-h, h):
                xa, ya = (X + sx - size[0]/2.0)*apix, (Y + sy - size[1]/2.0)*apix
                zs.append((a*xa + b*ya + c0)/apix + size[2]/2.0)
        zs = _np.stack(zs)
        lo, hi = zs.min(0) - 0.5*t/apix, zs.max(0) + 0.5*t/apix
        keep = (cz + h >= lo) & (cz - h <= hi)
        return X[keep], Y[keep]

    def _reconstruct_layer(self, folder, tid, cix, cz, X, Y, first_id):
        """Reconstruct the blocks of one layer; returns their (centre xyz, file) list."""
        if len(X) == 0:
            return []
        T = self._tomos
        pos = _np.column_stack((X, Y, _np.full(len(X), cz))).astype(_np.float32)
        ids = first_id + _np.arange(len(X), dtype=_np.uint32)
        P = _ssa_data.Particles.import_data(T, pos, _np.full(len(X), tid, dtype=_np.uint32), ptcls_id=ids)
        P.position[:] += T.tomo_position[cix]
        P.update_defocus(T)
        ptcls_file = _os.path.join(folder, 'layer_%05d.ptclsraw' % first_id)
        out_dir    = _os.path.join(folder, 'layer_%05d' % first_id)
        P.save(ptcls_file)
        self.subtomorec.reconstruct(out_dir, self.tomogram_file, ptcls_file, self.patch_size)
        _os.remove(ptcls_file)
        cen = {int(i): p for i, p in zip(ids, pos)}
        blocks = [(cen[int(i)].astype(int), _os.path.join(out_dir, 'particle_%06d.mrc' % int(i))) for i in P.ptcl_id]
        return [b for b in blocks if _os.path.isfile(b[1])]

    def _write(self, output, blocks, z0, z1, size, rs):
        """Blend the blocks over the output sections z0 .. z1-1 and write them, in chunks."""
        nx, ny = int(size[0]), int(size[1])
        h = self.patch_size//2
        step = max(1, _CHUNK_BYTES//(8*nx*ny))
        for a in range(z0, z1, step):
            e = min(a + step, z1)
            acc = _np.zeros((e - a, ny, nx), _np.float32)
            wgt = _np.zeros((e - a, ny, nx), _np.float32)
            for c, fn in blocks:
                lo = c - h
                za, ze = max(a, lo[2]), min(e, lo[2] + 2*h)
                if ze <= za:
                    continue
                ya, ye = max(0, lo[1]), min(ny, lo[1] + 2*h)
                xa, xe = max(0, lo[0]), min(nx, lo[0] + 2*h)
                if ye <= ya or xe <= xa:
                    continue
                v = _mrc.read_slices(fn, za - lo[2], ze - lo[2])[0][:, ya - lo[1]:ye - lo[1], xa - lo[0]:xe - lo[0]]
                wz, wy, wx = (self._weight(_np.arange(p, q) - c[ax], c[ax] == g[0], c[ax] == g[-1])
                              for ax, (p, q), g in zip((2, 1, 0), ((za, ze), (ya, ye), (xa, xe)), self._grid[::-1]))
                w = (wz[:, None, None]*wy[None, :, None]*wx[None, None, :]).astype(_np.float32)
                acc[za - a:ze - a, ya:ye, xa:xe] += w*v
                wgt[za - a:ze - a, ya:ye, xa:xe] += w
            ok = wgt > 0
            acc[ok] /= wgt[ok]
            _mrc.write_slices(output, acc, a)
            rs.add(acc)

    def run(self, output, tomo_id):
        """Reconstruct one tomogram into ``output`` (MRC, float32, origin ``tomo_position``).

        Parameters
        ----------
        output : str
            Output MRC file.
        tomo_id : int
            Tomogram to reconstruct (loop over the ids for several).
        """
        self._check()
        T = self._tomos
        cix = T.get_cix(tomo_id)
        size = T.tomo_size[cix].astype(int)
        if _np.any(size <= 0):
            raise ValueError('tomo_id %d has no tomo_size.' % tomo_id)
        apix = float(T.pix_size[cix])
        B, h = int(self.block_size), self.patch_size//2
        cx, cy, cz = (self._centres(int(size[i]), self.patch_size, B) for i in range(3))
        self._grid = (cx, cy, cz)
        out_dir = _os.path.dirname(_os.path.abspath(output))
        folder = _tempfile.mkdtemp(prefix=_os.path.splitext(_os.path.basename(output))[0] + '_blocks_', dir=out_dir)
        print('TomoReconstructor: temporary blocks in %s' % folder, flush=True)
        _mrc.create(output, (size[2], size[1], size[0]), _np.float32, apix=apix, origin=T.tomo_position[cix])
        rs = _ssa_utils.RunningStats()
        layers, written, first_id = {}, 0, 0
        try:
            for i, z in enumerate(cz):
                X, Y = self._layer_blocks(cix, z, cy, cx, size, apix)
                layers[i] = (z, self._reconstruct_layer(folder, tomo_id, cix, z, X, Y, first_id))
                first_id += len(X)
                n_empty = len(X) - len(layers[i][1])
                end = size[2] if i == len(cz) - 1 else min(size[2], int(cz[i + 1]) - h)
                if end > written:
                    self._write(output, [b for _, blk in layers.values() for b in blk], written, end, size, rs)
                    written = end
                for j in [j for j, (zj, _) in layers.items() if zj + h <= written]:
                    for _, fn in layers[j][1]:
                        _os.remove(fn)
                    del layers[j]
                if self.verbosity > 0:
                    print('  layer %d/%d (z %d): %d blocks%s; sections written: %d/%d'
                          % (i + 1, len(cz), z, len(X), ' (%d outside the stack)' % n_empty if n_empty else '', written, size[2]), flush=True)
        finally:
            _shutil.rmtree(folder, ignore_errors=True)
        _mrc.set_statistics(output, stats=rs.stats())
