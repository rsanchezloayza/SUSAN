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
import susan.utils.datatypes as _dt

def _warn_multiclass(refs_file, what):
    import warnings
    from susan.data.Reference import Reference
    if not _os.path.isfile(refs_file):
        return
    n = Reference(refs_file).n_refs
    if n > 1:
        warnings.warn('%s with %d references is experimental (not validated on data).' % (what,n),stacklevel=3)

_WBP_HALO_MARGIN = 4   # pixels added to the projected box extent: KB support (2 per side)


def _valid_radial_wgt(value):
    """none, ramp, crowther[:Y] or exact[:Y] (Y > 0), optionally followed by ,sirt:N (N > 0); or sirt:N."""
    parts = str(value).split(',')
    if len(parts) > 2:
        return False
    if parts[-1].startswith('sirt:'):
        n = parts.pop()[5:]
        if not (n.isdigit() and int(n) > 0):
            return False
        if not parts:
            return True
    elif len(parts) > 1:
        return False
    name, sep, y = parts[0].partition(':')
    if name in ('none', 'ramp'):
        return not sep and len(str(value).split(',')) == 1
    if name not in ('crowther', 'exact'):
        return False
    if not sep:
        return True
    try:
        return float(y) > 0
    except ValueError:
        return False

def _get_gpu_str(list_gpus_ids):
    gpu_str = ','.join( str(num) for num in  list_gpus_ids )
    return gpu_str

_NORM_TYPES = ('none', 'zero_mean', 'zero_mean_one_std', 'zero_mean_unit_var', 'poisson_raw', 'poisson_normal', 'local')

def _check_norm_type(norm_type, ratio_ok):
    name, _, ratio = str(norm_type).partition(':')
    if name not in _NORM_TYPES or (ratio and name != 'local'):
        raise ValueError('Invalid normalization type %s. Valid: %s%s' % (
            norm_type, ', '.join(_NORM_TYPES), ' or local:<ratio>' if ratio_ok else ''))
    if ratio:
        if not ratio_ok:
            raise ValueError("'local:<ratio>' needs a reference radius (Aligner, CtfRefiner); use 'local' here")
        try:
            r = float(ratio)
        except ValueError:
            r = 0
        if not r > 0:
            raise ValueError("'local:<ratio>': the ratio must be a positive number, got %s" % ratio)

def _get_n_threads(list_gpus_ids, workers_per_gpu):
    if int(workers_per_gpu) != workers_per_gpu or workers_per_gpu < 1:
        raise ValueError('workers_per_gpu: an integer >= 1')
    return int(workers_per_gpu)*len(list_gpus_ids)

###############################################################################

class _BandpassFpix:
    """``bandpass`` is an alias of ``bandpass_fpix`` (the bandpass in Fourier pixels)."""

    @property
    def bandpass(self):
        return self.bandpass_fpix

    @bandpass.setter
    def bandpass(self, value):
        self.bandpass_fpix = value


class Aligner(_BandpassFpix):
    """Particle alignment engine for 3-D and 2-D subtomogram averaging.

    Wraps the ``susan_aligner`` binary.  Configure the attributes, then call
    :meth:`align` (single-node) or :meth:`align_mpi` (multi-node MPI).

    .. rubric:: Attributes

    Attributes
    ----------
    list_gpus_ids : list of int
        GPU device IDs to use.  Default: ``[0]``.
    workers_per_gpu : int
        Workers per GPU.  Each worker is a CPU thread that crops the particles
        and a GPU thread that processes them, so more workers help when the
        cropping is the bottleneck, at the cost of GPU memory per worker.
        Default: ``1``.
    bandpass_fpix : :class:`~susan.utils.datatypes.bandpass`
        Bandpass in Fourier pixels of the box, applied to both particle and reference.  See
        :class:`~susan.utils.datatypes.bandpass` for the exact shape.  A
        lowpass <= 0 means the full range.  ``bandpass`` is an alias.
        Default: ``bandpass(0, -1, 2)``.
    dimensionality : int
        Alignment search space: ``3`` for full 3-D, ``2`` for in-plane only.
        Default: ``3``.
    extra_padding : int
        Extra zero-padding (pixels) added on each side before FFT.
        Default: ``0``.
    allow_drift : bool
        If ``True``, 2-D shifts accumulate across iterations (drift mode).
        Default: ``True``.
    halfsets_independ : bool
        Process the two half-sets with independent references.
        Default: ``False``.
    ignore_classes : bool
        3D: if True, align each particle only against its own class
        (``ref_cix``); if False, against every reference (multi-reference
        alignment).  2D alignment always uses the particle's own class (one
        set of per-projection corrections per particle).  Default: ``False``.
    cone : :class:`~susan.utils.datatypes.search_params`
        Out-of-plane (cone) angular search range and step in degrees.
        Default: ``search_params(0, 1)`` (no search).  The range is honoured
        exactly and the step is rounded to the nearest value that divides it,
        so the requested aperture is always reached.
    inplane : :class:`~susan.utils.datatypes.search_params`
        In-plane angular search range and step in degrees.
        Default: ``search_params(0, 1)`` (no search).  The step is adjusted to
        divide the range, as for :attr:`cone`.
    refine : :class:`~susan.utils.datatypes.refine_params`
        Multi-level angular refinement policy.
        Default: ``refine_params(0, 2)`` (no refinement).  When levels are
        enabled, keep ``factor`` at 2 or more: the worst-case gap of the
        level-0 cone grid is about 0.7 times the cone step, so ``factor=1``
        leaves roughly 20% of directions outside the reach of the next level.
    angle_sigma : float
        Standard deviation (degrees) of a Gaussian prior on the candidate
        orientation's deviation from the previous pose, cone (out-of-plane)
        and in-plane, each with this width.  ``0`` (default) disables it.
        Set it to the expected deviation of the true pose from the current
        one.  The score is a log posterior in CC units,
        ``CC − λ·(θ_cone² + θ_inplane²) / (2·angle_sigma²)`` (plus the
        offset term), where ``λ = sd_CC² / A`` converts the CC to a
        log-likelihood: ``sd_CC`` is the CC noise (robust sd on a ring of
        offsets outside the peak) and ``A`` the peak height above its
        median, measured per projection in 2-D and per particle in 3-D at
        the input pose.  So the prior's effect follows the data: strong
        projections move freely, weak ones stay near the previous pose.
        Raw CC values are kept in the outputs.  Set to ``0`` for coarse /
        template-matching searches.
    offset_sigma : float
        Standard deviation (pixels in 2-D, voxels in 3-D, as :attr:`offset`)
        of a Gaussian prior on the candidate translation, the term
        ``λ·|t|² / (2·offset_sigma²)`` of the same score (see
        :attr:`angle_sigma`).  ``0`` (default) disables it.  Set it to the
        expected deviation of the true shift from the current one; useful
        in late refinement and in 2-D, where a single projection's evidence
        is weak.  The noise ring needs room in the box beyond the offset
        search (about three peak widths, ``box / lowpass`` px each); without
        it the priors are disabled with a warning.
    offset : :class:`~susan.utils.datatypes.offset_params`
        Translational search range, step, and shape.
        Default: ``offset_params([4, 4, 4], 1, 'ellipsoid')``.
    offset_space : str
        Coordinate frame for the offset search: ``'reference'`` or
        ``'tomogram'``.  Default: ``'reference'``.
    padding_type : str
        Fill of the padded region and of the box pixels outside the stack
        frame or on its alignment fill: ``'noise'`` (gaussian with the mean
        and std of the projection's valid pixels) or ``'zero'`` (their mean,
        0 once the mean is removed).  Default: ``'noise'``.
    normalize_type : str
        Per-substack normalisation applied before correlation.  One of
        ``'none'``, ``'zero_mean'``, ``'zero_mean_one_std'``,
        ``'zero_mean_unit_var'``, ``'poisson_raw'``,
        ``'poisson_normal'``.  Default: ``'zero_mean_one_std'``.
        ``'poisson_raw'`` (Anscombe transform) and ``'poisson_normal'``
        (generalized Anscombe transform with the camera gain and offset
        estimated per projection) are experimental: only for stacks of
        detector counts or a linear scaling of them, not for dose-weighted,
        binned by averaging or interpolated stacks.
        ``'local'``: per-pixel zero mean / unit variance over a square window
        of half-side 1.2 x the reference radius; ``'local:<ratio>'`` sets the
        multiple (e.g. ``'local:0.75'``).  Half the box without a reference.
    ctf_correction : str
        CTF correction strategy.  One of ``'none'``, ``'phase_flip'``,
        ``'on_reference'``, ``'on_substack'``, ``'wiener_ssnr'``.
        ``'cfsc'`` is a deprecated alias for ``'wiener_ssnr'``.
        Default: ``'on_reference'``.
    cc_type : str
        Cross-correlation variant used for scoring: ``'basic'``, ``'cfsc'``
        or ``'cfsc_substack'``.  ``'cfsc'`` whitens both the substack and the
        3D reference map; ``'cfsc_substack'`` whitens only the substack and
        leaves the reference untouched.  Default: ``'basic'``.
    cc_stats_type : str
        Post-CC statistics normalisation: ``'none'`` or ``'sigma'``.  Default: ``'none'``.

        The pose is always the one with the maximum CC.  ``'sigma'`` reports
        the z-score of that CC against the per-orientation maximum CCs of the
        first refinement level (negative values are set to 0).
    pseudo_symmetry : str
        Symmetry group applied to the angular search grid.  Default:
        ``'c1'``.

        .. list-table::
           :header-rows: 1
           :widths: 30 70

           * - Value
             - Description
           * - ``'c1'`` / ``'none'``
             - No symmetry (identity).
           * - ``'cN'`` / ``'CN'``
             - Cyclic *N*-fold (e.g. ``'c4'``).
           * - ``'dN'`` / ``'DN'``
             - Dihedral *N*-fold (e.g. ``'d2'``).
           * - ``'cbo'`` / ``'CBO'``
             - Cuboctahedral (order 24).
           * - ``'ico'`` / ``'ICO'`` / ``'i2'`` / ``'I2'``
             - Icosahedral, I2 convention (order 60; RELION default).
           * - ``'i1'`` / ``'I1'``
             - Icosahedral, I1 convention.
           * - ``'i3'`` / ``'I3'``
             - Icosahedral, I3 convention.
           * - ``'i4'`` / ``'I4'``
             - Icosahedral, I4 convention.
           * - ``'cone_flip'`` / ``'y_180'``
             - 180° rotation about the Y axis.
    ssnr : :class:`~susan.utils.datatypes.ssnr`
        Ad-hoc SSNR model used for CTF weighting.
        Default: ``ssnr(0, 0.001)``.
    mpi : :class:`~susan.utils.datatypes.mpi_params`
        MPI launcher configuration used by :meth:`align_mpi`.
        Default: ``mpi_params('srun -n %d ', 1)``.
    verbosity : int
        Verbosity level passed to the binary (0 = silent).  Default: ``0``.
    output_type : str
        ``'alignment'`` (default): the aligned particles are written to the
        output file.  ``'dense'``: no particles are written and no pose is
        updated; with :attr:`dimensionality` 3 every particle is a block, and
        the search writes per block the volumes ``{output}_b{ptcl_id:07d}_cc.mrc``
        (best CC over the orientations), ``_z.mrc`` (its z-score against the
        voxel's own distribution over the orientations) and ``_ang.mrc`` (index
        into the angle table), NaN where not sampled, with the block corner in
        the MRC header; plus ``{output}.json`` with the run parameters, the
        angle table (SUSAN ZYZ, radians) and the blocks.  The pose of a voxel
        is R(ali_eu of its block) R(table[ang]).  Requires one reference,
        :attr:`refine` levels ``= 0`` and :attr:`offset_space` ``'tomogram'``.
        With :attr:`dimensionality` 2, ``'dense'`` writes the legacy CSV
        ``{output}_{host}_{thread}.csv`` (``TID,PartID,RID,ProjID,ProjW,X,Y,CC``:
        per projection, the CC map of the orientation with the highest peak).
        ``'alignment_stats'`` (:attr:`dimensionality` 2 only): as
        ``'alignment'``, plus ``{output stem}.stats.npz`` with statistics of
        the raw CC (no projection weight, no priors) over the offsets: per
        particle and projection at the input orientation (peak, sub-pixel
        peak, z-score, Hessian, second peak), and per tomogram in equal-count
        groups of the particle x, y (:attr:`stats_groups`), the same for the
        mean CC map of each group; with :attr:`halfsets_independ` the groups
        are drawn per half-set (no group mixes the halves).  The angular
        search is sequential, not joint, the same for every particle: the
        :attr:`cone` points at in-plane 0, then the :attr:`inplane` points at
        cone 0; it does not change the particles' angles (only the offsets of
        the input orientation are aligned), the groups up to 2 x 2 keep the
        peak of their mean CC map per angle.  Requires :attr:`refine` levels
        ``= 0``, :attr:`angle_sigma` ``= 0`` and :attr:`pseudo_symmetry`
        ``'c1'``.  Read it with :func:`susan.io.ali_stats.read`.
        ``'alignment_covar'`` (:attr:`dimensionality` 2 only): as
        ``'alignment'`` (the full search, with refine levels and priors),
        plus ``{output stem}.stats.npz`` with the evidence at the solution of
        every particle and projection: the peak statistics of the raw CC
        over the offsets at the best orientation, the CC to log-likelihood
        factor of its noise ring and the angular curvature of the best CC
        about each searched axis (one extra correlation, plus two per
        searched axis); :func:`susan.io.ali_stats.posterior` turns them into
        the posterior covariance of the shift and the angles.
    stats_groups : list of int
        Group sizes gs of ``'alignment_stats'``: gs x gs equal-count bins of
        the particle x, y per tomogram.  Default: ``[1, 2, 3, 4, 5]``.
    dense_reduce : str
        How the offset samples of an output voxel are reduced in ``'dense'``
        3-D output: ``'max'`` (the sample with the highest z) or ``'mean'``
        (cc and z averaged).  Default: ``'max'``.
    dense_bin : int
        Binning of the ``'dense'`` 3-D output: the samples of b x b x b
        voxels are reduced into one output voxel.  Block centres are moved to
        the nearest multiple of ``dense_bin`` (the manifest holds the moved
        centres).  Default: ``1``.
    dilate : float
        Tolerance, in pixels, to residual per-projection misalignment when
        scoring.  Each projection's CC map is replaced by its tapered maximum,
        ``max_d CC(x + d) exp(-|d|^2 / (2 sigma^2))``, ``sigma = dilate/sqrt(2 ln 2)``,
        so a neighbour at ``dilate`` pixels counts with weight 0.5 (at 1.5:
        0.73 / 0.29 / 0.06 at 1 / 2 / 3 pixels).  It makes template matching
        tolerant to tilt-series misalignment.  ``0`` disables it.  Default: ``0``.
    dilate_radius : int
        Half-size, in pixels, of the neighbourhood of :attr:`dilate`.  ``0``
        uses ceil(2 sigma).  Default: ``0``.
    local_cc : float
        Local contrast weight on the CC maps (2D and 3D): each projection's
        CC map is multiplied by s_k / s_loc, with s_loc the std of the
        substack over a square window around each pixel (before any
        normalization) and s_k its median over the projection.  The value is
        the window half-side as a multiple of the reference radius (at least
        4 px); ``0`` disables it.  Recommended: ``0.4``.  Damps the CC on
        contaminants with high contrast in each projection (gold beads) and
        keeps the particles next to them; contaminants that are faint per
        projection are not affected.  z (dense output) barely changes.
        Independent of :attr:`normalize_type` ``'local'`` (both can be used).
        Default: ``0``.
    """

    def __init__(self):
        self.list_gpus_ids     = [0]
        self.workers_per_gpu   = 1
        self.bandpass_fpix     = _dt.bandpass(0,-1,2)
        self.dimensionality    = 3
        self.extra_padding     = 0
        self.allow_drift       = True
        self.halfsets_independ = False
        self.ignore_classes    = False
        self.cone              = _dt.search_params(0,1)
        self.inplane           = _dt.search_params(0,1)
        self.refine            = _dt.refine_params(0,2)
        self.angle_sigma       = 0.0
        self.offset_sigma      = 0.0
        self.offset            = _dt.offset_params([4,4,4],1,'ellipsoid')
        self.offset_space      = 'reference'
        self.padding_type      = 'noise'
        self.normalize_type    = 'zero_mean_one_std'
        self.ctf_correction    = 'on_reference'
        self.cc_type           = 'basic'
        self.cc_stats_type     = 'none'
        self.pseudo_symmetry   = 'c1'
        self.ssnr              = _dt.ssnr(0,0.001)
        self.mpi               = _dt.mpi_params('srun -n %d ',1)
        self.verbosity         = 0
        self.output_type       = 'alignment'
        self.stats_groups      = [1,2,3,4,5]
        self.dense_reduce      = 'max'
        self.dense_bin         = 1
        self.dilate            = 0
        self.dilate_radius     = 0
        self.local_cc          = 0

    def set_angular_search(self, c_r=0, c_s=1, i_r=0, i_s=1):
        """Set the cone and in-plane angular search parameters.

        Convenience wrapper that writes to :attr:`cone` and :attr:`inplane`
        in one call.

        Parameters
        ----------
        c_r : float
            Cone (out-of-plane) search range in degrees.  ``0`` disables
            the cone search.  Default: ``0``.
        c_s : float
            Cone search angular step in degrees.  Default: ``1``.
        i_r : float
            In-plane search range in degrees.  ``0`` disables the in-plane
            search.  Default: ``0``.
        i_s : float
            In-plane search angular step in degrees.  Default: ``1``.
        """
        self.cone.span    = c_r
        self.cone.step    = c_s
        self.inplane.span = i_r
        self.inplane.step = i_s
        
    def set_offset_search(self, off_range, off_step=1, off_type='ellipsoid'):
        """Set the translational offset search parameters.

        Parameters
        ----------
        off_range : float or sequence of float
            Search range in pixels.

            * **scalar** — same range applied to X, Y, and Z.
            * **2-element sequence** — ``[XY, Z]``: same range for X and Y,
              separate range for Z.
            * **3-element sequence** — ``[X, Y, Z]``: independent range per
              axis.
        off_step : float
            Search step size in pixels.  Default: ``1``.
        off_type : str
            Shape of the search volume.  For 3-D alignment: ``'ellipsoid'``
            (default), ``'cylinder'``, or ``'cuboid'``.  For 2-D alignment:
            ``'circle'`` (``'ellipsoid'``) or ``'rectangle'`` (``'cuboid'``).

        Raises
        ------
        ValueError
            If *off_type* is not valid for the current :attr:`dimensionality`,
            or if *off_range* has more than 3 elements.
        """
        if (self.dimensionality == 3) and (not off_type in ['ellipsoid', 'cylinder', 'cuboid']):
            raise ValueError('Invalid offset type. Only "ellipsoid", "cylinder" or "cuboid" are valid for the 3D alignment')
        if (self.dimensionality == 2) and (not off_type in ['ellipsoid', 'cuboid', 'circle', 'rectangle']):
            raise ValueError('Invalid offset type. Only "circle" ("ellipsoid") and "rectangle" ("cuboid") are valid for the 2D alignment')
        
        if isinstance(off_range,int) or isinstance(off_range,float):
            self.offset.span = (off_range,off_range,off_range)
        elif len(off_range) == 3:
            self.offset.span = off_range
        elif len(off_range) == 2:
            self.offset.span = (off_range[0],off_range[0],off_range[1])
        else:
            raise ValueError('Offset range can have up to 3 elements.')
        self.offset.step = off_step
        self.offset.kind = off_type
        
    def _validate(self):
        if not self.dimensionality in [2,3]:
            raise ValueError('Invalid dimensionality type. Only 2 or 3 are valid')
        
        if (self.dimensionality == 3) and (not self.offset.kind in ['ellipsoid', 'cylinder', 'cuboid']):
            raise ValueError('Invalid offset type. Only "ellipsoid", "cylinder" or "cuboid" are valid for the 3D alignment')
        if (self.dimensionality == 2) and (not self.offset.kind in ['ellipsoid', 'cuboid', 'circle', 'rectangle']):
            raise ValueError('Invalid offset type. Only "circle" ("ellipsoid") and "rectangle" ("cuboid") are valid for the 2D alignment')

        if not self.offset_space in ['reference','tomogram']:
            raise ValueError('Invalid offset space. Only "reference" or "tomogram" are valid')

        if not self.padding_type in ['zero','noise']:
            raise ValueError('Invalid padding type. Only "zero" or "noise" are valid')
        
        _check_norm_type(self.normalize_type, True)

        if isinstance(self.local_cc, bool) or not float(self.local_cc) >= 0:
            raise ValueError('local_cc: the window half-side as a multiple of the reference radius (0 disables; recommended 0.4)')
        
        if not self.ctf_correction in ['none','phase_flip','on_reference','on_substack','wiener_ssnr','cfsc']:
            raise ValueError('Invalid ctf correction type. Only "none", "phase_flip", "on_reference", "on_substack", "wiener_ssnr" or "cfsc" are valid')
        
        if not self.cc_type in ['basic','cfsc','cfsc_substack']:
            raise ValueError('Invalid cc type. Only "basic", "cfsc" or "cfsc_substack" are valid')
        
        if not self.cc_stats_type in ['none','sigma']:
            raise ValueError('Invalid cc statistic method. Only "none" or "sigma" are valid')

        if not self.output_type in ['alignment','alignment_stats','alignment_covar','dense']:
            raise ValueError('Invalid output type. Only "alignment", "alignment_stats", "alignment_covar" or "dense" are valid')

        if self.output_type == 'alignment_covar' and self.dimensionality != 2:
            raise ValueError('output_type "alignment_covar" requires dimensionality 2')

        if self.output_type == 'alignment_stats':
            if self.dimensionality != 2:
                raise ValueError('output_type "alignment_stats" requires dimensionality 2')
            if self.refine.levels != 0 or self.angle_sigma > 0 or self.pseudo_symmetry != 'c1':
                raise ValueError('output_type "alignment_stats" (sequential angular search) requires refine levels = 0, '
                                 'angle_sigma = 0 and pseudo_symmetry "c1"')

        if not 1 <= len(self.stats_groups) <= 8 or any(int(g) < 1 for g in self.stats_groups):
            raise ValueError('stats_groups: 1 to 8 group sizes, each at least 1')

        if not self.dense_reduce in ['max','mean']:
            raise ValueError('Invalid dense reduction. Only "max" or "mean" are valid')

        if self.output_type == 'dense' and self.refine.levels != 0:
            raise ValueError('output_type "dense" requires refine levels = 0')

        if self.dilate < 0 or self.dilate_radius < 0 or int(self.dilate_radius) != self.dilate_radius:
            raise ValueError('dilate must be >= 0 and dilate_radius a non-negative integer')
        
        if not self.offset.step > 0 or not self.cone.step > 0 or not self.inplane.step > 0:
            raise ValueError('The steps values must be larger than 0')

        if (self.offset.span[0] > 0 and self.offset.span[0] < self.offset.step) or (self.offset.span[1] > 0 and self.offset.span[1] < self.offset.step) or (self.offset.span[2] > 0 and self.offset.span[2] < self.offset.step):
            raise ValueError('Offset: Step cannot be larger than Range/Span')

        if self.cone.span == 0:
            self.cone.step = 1
        else:
            if self.cone.span < self.cone.step:
                raise ValueError('Cone: Step cannot be larger than Range/Span')

        if self.inplane.span == 0:
            self.inplane.step = 1
        else:
            if self.inplane.span < self.inplane.step:
                raise ValueError('Inplane: Step cannot be larger than Range/Span')

        if self.angle_sigma < 0:
            raise ValueError('angle_sigma must be >= 0 (0 disables the angular prior).')

        if self.offset_sigma < 0:
            raise ValueError('offset_sigma must be >= 0 (0 disables the translational prior).')

    def get_args(self, output, refs_file, tomos_file, ptcls_in, box_size):
        """Build the command-line argument string for ``susan_aligner``.

        Parameters
        ----------
        output : str
            Output ``.ptclsraw`` file (``output_type='alignment'``) or prefix
            of the output files (``'dense'``).
        refs_file : str
            Path to the input ``.refstxt`` references file.
        tomos_file : str
            Path to the input ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Returns
        -------
        str
            Space-separated argument string ready to be appended to the
            ``susan_aligner`` command.
        """
        self._validate()
        if self.dimensionality == 2 and self.output_type != 'dense':
            _warn_multiclass(refs_file,'The 2D alignment')
        if self.bandpass_fpix.lowpass <= 0:
            self.bandpass_fpix.lowpass = (box_size/2) - 1
        n_threads = _get_n_threads(self.list_gpus_ids,self.workers_per_gpu)
        gpu_str   = _get_gpu_str(self.list_gpus_ids)
        args =        ' -tomos_file '      + tomos_file
        args = args + ' -ptcls_in '        + ptcls_in
        args = args + ' -output '          + output
        args = args + ' -output_type '     + self.output_type
        args = args + ' -dense_reduce '    + self.dense_reduce
        args = args + ' -dense_bin %d'     % self.dense_bin
        if self.output_type == 'alignment_stats':
            args = args + ' -stats_groups '    + ','.join('%d' % int(g) for g in self.stats_groups)
        args = args + ' -refs_file '       + refs_file
        args = args + ' -n_threads %d'     % n_threads
        args = args + ' -gpu_list '        + gpu_str
        args = args + ' -box_size %d'      % box_size
        args = args + ' -pad_size %d'      % self.extra_padding
        args = args + ' -pad_type '        + self.padding_type
        args = args + ' -cc_type '         + self.cc_type
        args = args + ' -cc_stats '        + self.cc_stats_type
        args = args + ' -norm_type '       + self.normalize_type
        args = args + ' -ctf_type '        + self.ctf_correction
        args = args + ' -ssnr_param %f,%f' % (self.ssnr.F,self.ssnr.S)
        args = args + ' -bandpass %f,%f'   % (self.bandpass_fpix.highpass,self.bandpass_fpix.lowpass)
        args = args + ' -rolloff_f %f'     % self.bandpass_fpix.rolloff
        args = args + ' -p_symmetry '      + self.pseudo_symmetry
        args = args + ' -ali_halves %d'    % self.halfsets_independ
        args = args + ' -ignore_ref %d'    % self.ignore_classes
        args = args + ' -allow_drift %d'   % self.allow_drift
        args = args + ' -cone %f,%f'       % (self.cone.span,self.cone.step)
        args = args + ' -inplane %f,%f'    % (self.inplane.span,self.inplane.step)
        args = args + ' -angle_sigma %f'   % self.angle_sigma
        args = args + ' -offset_sigma %f'  % self.offset_sigma
        args = args + ' -refine %d,%d'     % (self.refine.factor,self.refine.levels)
        args = args + ' -off_type '        + self.offset.kind
        args = args + ' -off_params %f,%f,%f,%f' % (self.offset.span[0],self.offset.span[1],self.offset.span[2],self.offset.step)
        args = args + ' -off_space '       + self.offset_space
        args = args + ' -type %d'          % self.dimensionality
        args = args + ' -dilate %f'        % self.dilate
        args = args + ' -dilate_radius %d' % self.dilate_radius
        args = args + ' -local_cc %g'      % float(self.local_cc)
        args = args + ' -verbosity %d'     % self.verbosity
        return args
    
    def align(self, output, refs_file, tomos_file, ptcls_in, box_size):
        """Execute the alignment on a single node.

        Parameters
        ----------
        output : str
            Output ``.ptclsraw`` file, or the prefix of the files for
            ``output_type='dense'``.
        refs_file : str
            Path to the ``.refstxt`` references file.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Raises
        ------
        RuntimeError
            If the ``susan_aligner`` binary returns a non-zero exit code.
        """
        cmd = 'susan_aligner ' + self.get_args(output, refs_file, tomos_file, ptcls_in, box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the alignment: ' + cmd)

    def align_mpi(self, output, refs_file, tomos_file, ptcls_in, box_size):
        """Execute the alignment using MPI across multiple nodes.

        The MPI command is taken from :attr:`mpi`.

        Parameters
        ----------
        output : str
            Output ``.ptclsraw`` file, or the prefix of the files for
            ``output_type='dense'``.
        refs_file : str
            Path to the ``.refstxt`` references file.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Raises
        ------
        RuntimeError
            If the MPI binary returns a non-zero exit code.
        """
        cmd = self.mpi.gen_cmd() + ' ' + _os.path.dirname(_os.path.abspath(__file__)) + '/bin/susan_aligner_mpi ' + self.get_args(output, refs_file, tomos_file, ptcls_in, box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the alignment: ' + cmd)

###############################################################################

class Averager(_BandpassFpix):
    """Map reconstruction (averaging) engine for subtomogram averaging.

    Wraps the ``susan_reconstruct`` binary.  Configure the attributes, then
    call :meth:`reconstruct` (single-node) or :meth:`reconstruct_mpi`
    (multi-node MPI).

    .. rubric:: Attributes

    Attributes
    ----------
    list_gpus_ids : list of int
        GPU device IDs to use.  Default: ``[0]``.
    workers_per_gpu : int
        Workers per GPU.  Each worker is a CPU thread that crops the particles
        and a GPU thread that processes them, so more workers help when the
        cropping is the bottleneck, at the cost of GPU memory per worker.
        Default: ``1``.
    bandpass_fpix : :class:`~susan.utils.datatypes.bandpass`
        Bandpass in Fourier pixels of the box, applied during back-projection.  See
        :class:`~susan.utils.datatypes.bandpass` for the exact shape.  A
        lowpass <= 0 means the full range.  ``bandpass`` is an alias.
        Default: ``bandpass(0, -1, 2)``.
    extra_padding : int
        Extra zero-padding (pixels) added on each side before FFT.
        Default: ``0``.
    rec_halfsets : bool
        If ``True``, reconstruct separate half-maps (needed for FSC).
        Default: ``False``.
    padding_type : str
        Fill of the padded region and of the box pixels outside the stack
        frame or on its alignment fill: ``'noise'`` (gaussian with the mean
        and std of the projection's valid pixels) or ``'zero'`` (their mean,
        0 once the mean is removed).  Default: ``'noise'``.
    normalize_type : str
        Per-substack normalisation.  One of ``'none'``, ``'zero_mean'``,
        ``'zero_mean_one_std'``, ``'zero_mean_unit_var'``, ``'poisson_raw'``,
        ``'poisson_normal'``.  Default: ``'zero_mean_one_std'``.
        ``'poisson_raw'`` (Anscombe transform) and ``'poisson_normal'``
        (generalized Anscombe transform with the camera gain and offset
        estimated per projection) are experimental: only for stacks of
        detector counts or a linear scaling of them, not for dose-weighted,
        binned by averaging or interpolated stacks.
        ``'local'``: per-pixel zero mean / unit variance over a square window of half-side half the box.
    weighting_type : str
        Particle weighting scheme.  One of ``'none'``, ``'particle'``,
        ``'projection'``, ``'3DCC'``, ``'2DCC'``.  Default: ``'none'``.
    ctf_correction : str
        CTF correction applied during back-projection.  One of ``'none'``,
        ``'phase_flip'``, ``'wiener'``, ``'wiener_ssnr'``;
        ``'wiener_atan'`` and ``'wiener_lgstc'`` are *experimental*.
        Default: ``'wiener'``.
    gridding_type : str
        Fourier-space gridding method: ``'linear'`` or ``'kb'``
        (Kaiser–Bessel).  Default: ``'kb'``.
    splat_gain : float
        *Experimental.*  Angular-spread splatting.  When greater than 0, the
        bandpass lowpass and the per-projection ``def_mres`` stop acting as a
        cutoff and instead set the width of a tangential gaussian insertion
        kernel, so every frequency up to Nyquist is inserted, progressively
        blurred rather than truncated.  The width is
        ``clamp(splat_gain*0.4*R/R_ref, 0.4, 2.0)`` fourier pixels of the padded
        box (support up to 9x9x9) with ``R_ref = min(lowpass, def_mres)``, so it
        is flat (and equivalent to trilinear) up to ``R_ref/splat_gain`` and then
        grows.  ``1`` is the physically anchored value; larger distrusts the
        stated resolution more and starts blurring earlier.  Overrides
        ``gridding_type`` (insertion, and the linear gridding correction,
        which matches the splat's radial width).  Costs about the same time as KB
        gridding at gains where most pixels reach the cap less below. The half-map
        FSC overstates its gain (each half matches a blurred map better); check 
        the gain against a model.
        Default: ``0`` (disabled, ordinary reconstruction).
    symmetry : str
        Point-group symmetry applied to the reconstructed map.  Default:
        ``'c1'``.

        .. list-table::
           :header-rows: 1
           :widths: 30 70

           * - Value
             - Description
           * - ``'c1'`` / ``'none'``
             - No symmetry (identity).
           * - ``'cN'`` / ``'CN'``
             - Cyclic *N*-fold (e.g. ``'c4'``).
           * - ``'dN'`` / ``'DN'``
             - Dihedral *N*-fold (e.g. ``'d2'``).
           * - ``'cbo'`` / ``'CBO'``
             - Cuboctahedral (order 24).
           * - ``'ico'`` / ``'ICO'`` / ``'i2'`` / ``'I2'``
             - Icosahedral, I2 convention (order 60; RELION default).
           * - ``'i1'`` / ``'I1'``
             - Icosahedral, I1 convention.
           * - ``'i3'`` / ``'I3'``
             - Icosahedral, I3 convention.
           * - ``'i4'`` / ``'I4'``
             - Icosahedral, I4 convention.
           * - ``'cone_flip'`` / ``'y_180'``
             - 180° rotation about the Y axis.
    ssnr : :class:`~susan.utils.datatypes.ssnr`
        Ad-hoc SSNR model for Wiener filter denominator.
        Default: ``ssnr(1, 0.01)``.
    inversion : :class:`~susan.utils.datatypes.inversion_params`
        Parameters for iterative sampling-function inversion.  A ``std`` of
        ``0`` or less selects it from the gridding method.
        Default: ``inversion_params(10, -1)``.
    mpi : :class:`~susan.utils.datatypes.mpi_params`
        MPI launcher configuration used by :meth:`reconstruct_mpi`.
        Default: ``mpi_params('srun -n %d ', 1)``.
    verbosity : int
        Verbosity level passed to the binary.  Default: ``1``.
    normalize_output : bool
        Normalise the output map to unit standard deviation.  Default: ``True``.
    ignore_classes : bool
        Ignore reference-class assignments; reconstruct all particles.
        Default: ``False``.
    boost_lowfreq : :class:`~susan.utils.datatypes.boost_lowfreq_params`
        *Experimental.*  Optional low-frequency boost before reconstruction.
        Default: ``boost_lowfreq_params(0, 0, 0)`` (disabled).
    """

    def __init__(self):
        self.list_gpus_ids     = [0]
        self.workers_per_gpu   = 1
        self.bandpass_fpix     = _dt.bandpass(0,-1,2)
        self.extra_padding     = 0
        self.rec_halfsets      = False
        self.padding_type      = 'noise'
        self.normalize_type    = 'zero_mean_one_std'
        self.weighting_type    = 'none'
        self.ctf_correction    = 'wiener'
        self.gridding_type     = 'kb'
        self.splat_gain        = 0
        self.symmetry          = 'c1'
        self.ssnr              = _dt.ssnr(1,0.01)
        self.inversion         = _dt.inversion_params(10,-1)
        self.mpi               = _dt.mpi_params('srun -n %d ',1)
        self.verbosity         = 1
        self.normalize_output  = True
        self.ignore_classes    = False
        self.boost_lowfreq     = _dt.boost_lowfreq_params(0,0,0)
        
    def _validate(self):
        if not self.padding_type in ['zero','noise']:
            raise ValueError('Invalid padding type. Only "zero" or "noise" are valid')

        if not self.gridding_type in ['linear','kb']:
            raise ValueError('Invalid gridding type. Only "linear" or "kb" are valid')

        if self.splat_gain < 0:
            raise ValueError('Invalid splat gain. Must be 0 (disabled) or positive')

        _check_norm_type(self.normalize_type, False)

        if not self.weighting_type in ['none','particle','projection','3DCC','2DCC']:
            raise ValueError('Invalid weighting type. Only "none", "particle", "projection", "3DCC" or "2DCC" are valid')

        if not self.ctf_correction in ['none','phase_flip','wiener','wiener_ssnr','wiener_atan','wiener_lgstc']:
            raise ValueError('Invalid ctf correction type. Only "none", "phase_flip", "wiener", "wiener_ssnr", "wiener_atan" or "wiener_lgstc" are valid')
            
    def get_args(self, out_pfx, tomos_file, ptcls_in, box_size):
        """Build the command-line argument string for ``susan_reconstruct``.

        Parameters
        ----------
        out_pfx : str
            Output path prefix; maps are written as ``<out_pfx>_class001.mrc``
            etc.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Returns
        -------
        str
            Space-separated argument string ready to be appended to the
            ``susan_reconstruct`` command.
        """
        self._validate()
        if self.bandpass_fpix.lowpass <= 0:
            self.bandpass_fpix.lowpass = (box_size/2) - 1
        n_threads = _get_n_threads(self.list_gpus_ids,self.workers_per_gpu)
        gpu_str   = _get_gpu_str(self.list_gpus_ids)
        args =        ' -tomos_file '      + tomos_file
        args = args + ' -out_prefix '      + out_pfx
        args = args + ' -ptcls_file '      + ptcls_in
        args = args + ' -n_threads %d'     % n_threads
        args = args + ' -gpu_list '        + gpu_str
        args = args + ' -box_size %d'      % box_size
        args = args + ' -pad_size %d'      % self.extra_padding
        args = args + ' -pad_type '        + self.padding_type
        args = args + ' -norm_type '       + self.normalize_type
        args = args + ' -ctf_type '        + self.ctf_correction
        args = args + ' -wgt_type '        + self.weighting_type
        args = args + ' -grid_type '       + self.gridding_type
        args = args + ' -splat_gain %f'    % self.splat_gain
        args = args + ' -ssnr_param %f,%f' % (self.ssnr.F,self.ssnr.S)
        args = args + ' -w_inv_iter %d'    % self.inversion.ite
        args = args + ' -w_inv_gstd %f'    % self.inversion.std
        args = args + ' -bandpass %f,%f'   % (self.bandpass_fpix.highpass,self.bandpass_fpix.lowpass)
        args = args + ' -rolloff_f %f'     % self.bandpass_fpix.rolloff
        args = args + ' -symmetry '        + self.symmetry
        args = args + ' -rec_halves %d'    % self.rec_halfsets
        args = args + ' -ignore_ref %d'    % self.ignore_classes
        args = args + ' -verbosity %d'     % self.verbosity
        args = args + ' -norm_output %d'   % self.normalize_output
        args = args + ' -boost_lowfq %f,%f,%f' % (self.boost_lowfreq.scale,self.boost_lowfreq.value,self.boost_lowfreq.decay)
        return args
    
    def reconstruct(self, out_pfx, tomos_file, ptcls_in, box_size):
        """Execute the reconstruction on a single node.

        Parameters
        ----------
        out_pfx : str
            Output path prefix for the reconstructed maps.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Raises
        ------
        RuntimeError
            If the ``susan_reconstruct`` binary returns a non-zero exit code.
        """
        cmd = 'susan_reconstruct ' + self.get_args(out_pfx,tomos_file,ptcls_in,box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the reconstruction: ' + cmd)

    def reconstruct_mpi(self, out_pfx, tomos_file, ptcls_in, box_size):
        """Execute the reconstruction using MPI across multiple nodes.

        The MPI command is taken from :attr:`mpi`.

        Parameters
        ----------
        out_pfx : str
            Output path prefix for the reconstructed maps.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Raises
        ------
        RuntimeError
            If the MPI binary returns a non-zero exit code.
        """
        cmd = self.mpi.gen_cmd() + ' ' + _os.path.dirname(_os.path.abspath(__file__)) + '/bin/susan_reconstruct_mpi' + self.get_args(out_pfx,tomos_file,ptcls_in,box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the reconstruction: ' + cmd)

###############################################################################

class SubtomoRec(_BandpassFpix):
    """Subtomogram reconstruction engine.

    Wraps the ``susan_rec_subtomos`` binary.  Each selected particle is
    reconstructed as an individual volume and written to *out_dir*.  Configure
    the attributes, then call :meth:`reconstruct`.

    The projections are cropped with ``box_size + 2*halo`` pixels, padded by
    :attr:`extra_padding`, CTF corrected in Fourier space and reconstructed
    into a ``box_size`` volume, either by direct Fourier reconstruction of the
    whole crop (``'dfr'``, then cropped to the box) or by weighted
    back-projection in real space of the box voxels (``'wbp'``).

    .. rubric:: Attributes

    Attributes
    ----------
    list_gpus_ids : list of int
        GPU device IDs to use.  Default: ``[0]``.
    workers_per_gpu : int
        Workers per GPU.  Each worker is a CPU thread that crops the particles
        and a GPU thread that processes them, so more workers help when the
        cropping is the bottleneck, at the cost of GPU memory per worker.
        Default: ``1``.
    rec_mode : str
        ``'dfr'``: direct Fourier reconstruction (with the sampling-function
        inversion); accurate near the box centre.  ``'wbp'``: the filtered
        projections are back-projected in real space (KB interpolation, the
        sum weighted by the projection weights and divided by their sum), as
        IMOD's ``tilt``; every voxel of the box is equally accurate when the
        crop covers the projected box at every tilt (see :attr:`halo`).  Only
        with ``ctf_correction`` ``'none'`` or ``'phase_flip'``; ``inversion``,
        ``boost_lowfreq`` and ``relion_ctf`` are not used.  Default: ``'dfr'``.
    radial_wgt : str
        ``'wbp'`` only: radial weight of the frequency rho (cycles/pixel)
        normal to the tilt axis.  ``'ramp'``: ``(1 - 1/W)*W*dt*rho + 1/W``, the
        exact inverse-Radon weight for the weighted average over the tilts (W
        the sum of the projection weights, dt the mean tilt step in radians);
        the low frequencies relative to the mean do not depend on the box.
        ``'crowther'``: the same, flat beyond the Crowther frequency of an
        object of the box size, ``rho_c = 1/(box_size*dt)``.
        ``'crowther:Y'``: flat beyond ``Y`` Fourier pixels of the box instead
        (``1/dt`` is ``'crowther'``); a lower ``Y`` raises the low
        frequencies relative to the high ones, as IMOD's exact filter with a
        large object size.  ``'exact:Y'`` is an alias.  ``',sirt:N'`` after
        ``'crowther'`` / ``'crowther:Y'`` (``'sirt:N'`` alone is
        ``'crowther,sirt:N'``): the weight of ``N`` SIRT iterations,
        ``(1 - (1 - mu)**N)/mu`` with ``mu`` the inverse of the clipped ramp
        over the box Fourier pixels (``W*dt*R``, at least 1), as IMOD's
        ``FakeSIRTiterations``; it tends to ``'crowther'`` for large ``N``.
        Both trade high-frequency amplitude for less noise: for viewing and
        picking, not for averaging.  ``'none'``: no weight.  The high
        frequencies are set by :attr:`bandpass_fpix`.  Default:
        ``'ramp'``.
    halo : int or str
        Extra pixels on each side of the crop.  ``'wbp'`` needs the crop to
        cover the projected box at every tilt (about ``(sqrt(2)-1)/2`` of the
        box for a tilt axis along x or y, more for an oblique axis);
        ``'auto'`` takes :meth:`suggested_halo` for the tomograms.  With
        ``'dfr'`` it widens the reconstructed region around the box.
        Default: ``0``.
    bandpass_fpix : :class:`~susan.utils.datatypes.bandpass`
        Bandpass in Fourier pixels of the box, applied during back-projection.  See
        :class:`~susan.utils.datatypes.bandpass` for the exact shape.  A
        lowpass <= 0 means the full range.  ``bandpass`` is an alias.
        Default: ``bandpass(0, -1, 2)``.
    extra_padding : int
        Extra zero-padding (pixels) added on each side before FFT.
        Default: ``0``.
    padding_type : str
        Fill of the padded region and of the box pixels outside the stack
        frame or on its alignment fill: ``'noise'`` (gaussian with the mean
        and std of the projection's valid pixels) or ``'zero'`` (their mean,
        0 once the mean is removed).  Default: ``'noise'``.
    normalize_type : str
        Per-substack normalisation.  One of ``'none'``, ``'zero_mean'``,
        ``'zero_mean_one_std'``, ``'zero_mean_unit_var'``, ``'poisson_raw'``,
        ``'poisson_normal'``.  Default: ``'none'``.
        ``'poisson_raw'`` (Anscombe transform) and ``'poisson_normal'``
        (generalized Anscombe transform with the camera gain and offset
        estimated per projection) are experimental: only for stacks of
        detector counts or a linear scaling of them, not for dose-weighted,
        binned by averaging or interpolated stacks.
        ``'local'``: per-pixel zero mean / unit variance over a square window of half-side half the box.
    ctf_correction : str
        CTF correction applied during back-projection.  One of ``'none'``,
        ``'phase_flip'``, ``'wiener'``, ``'wiener_ssnr'``, ``'pre_wiener'``.
        Default: ``'phase_flip'``.
    format : str
        Output file format: ``'mrc'`` or ``'em'``.  Default: ``'mrc'``.
    ssnr : :class:`~susan.utils.datatypes.ssnr`
        Ad-hoc SSNR model for Wiener filter denominator.
        Default: ``ssnr(1, 0.01)``.
    inversion : :class:`~susan.utils.datatypes.inversion_params`
        Parameters for iterative sampling-function inversion.  A ``std`` of
        ``0`` or less selects it from the gridding method.
        Default: ``inversion_params(0, -1)`` (inversion disabled).
    use_align : bool
        Apply stored 3-D alignment offsets during reconstruction.
        Default: ``False``.
    relion_ctf : bool
        Use RELION-style CTF convention (flipped sign).  Default: ``False``.
    invert_contrast : bool
        Invert the sign of the output volume.  Default: ``False``.
    verbosity : int
        Verbosity level passed to the binary: ``0`` one line and the
        progress, ``1`` basic, ``2`` full (as :class:`Reconstruct`).
        Default: ``1``.
    normalize_output : bool
        Normalise the output volume to unit standard deviation.
        Default: ``False``.
    boost_lowfreq : :class:`~susan.utils.datatypes.boost_lowfreq_params`
        Optional low-frequency boost before reconstruction.
        Default: ``boost_lowfreq_params(0, 3, 10)``.
    """

    def __init__(self):
        self.list_gpus_ids     = [0]
        self.workers_per_gpu   = 1
        self.rec_mode          = 'dfr'
        self.radial_wgt        = 'ramp'
        self.halo              = 0
        self.bandpass_fpix     = _dt.bandpass(0,-1,2)
        self.extra_padding     = 0
        self.padding_type      = 'noise'
        self.normalize_type    = 'none'
        self.ctf_correction    = 'phase_flip'
        self.format            = 'mrc'
        self.ssnr              = _dt.ssnr(1,0.01)
        self.inversion         = _dt.inversion_params(0,-1)
        self.use_align         = False
        self.relion_ctf        = False
        self.invert_contrast   = False
        self.verbosity         = 1
        self.normalize_output  = False
        self.boost_lowfreq     = _dt.boost_lowfreq_params(0,3,10)

    def _validate(self):
        if not self.padding_type in ['zero','noise']:
            raise ValueError('Invalid padding type. Only "zero" or "noise" are valid')

        _check_norm_type(self.normalize_type, False)

        if not self.ctf_correction in ['none','phase_flip','wiener','wiener_ssnr', 'pre_wiener']:
            raise ValueError('Invalid ctf correction type. Only "none", "phase_flip", "wiener", "pre_wiener" or "wiener_ssnr" are valid')

        if not self.format in ['mrc','em']:
            raise ValueError('Invalid output format. Only "mrc" or "em" are valid')

        if not self.rec_mode in ['dfr','wbp']:
            raise ValueError('Invalid reconstruction mode. Only "dfr" or "wbp" are valid')

        if not _valid_radial_wgt(self.radial_wgt):
            raise ValueError('Invalid radial weight %r. Valid: "none", "ramp", "crowther[:Y]" or "exact[:Y]" (Y > 0), optionally followed by ",sirt:N" (N > 0), or "sirt:N"' % (self.radial_wgt,))

        if self.rec_mode == 'wbp' and not self.ctf_correction in ['none','phase_flip']:
            raise ValueError('The "wbp" reconstruction supports only the ctf corrections "none" and "phase_flip"')

        if not (self.halo == 'auto' or (int(self.halo) == self.halo and self.halo >= 0)):
            raise ValueError('halo must be a non-negative integer or "auto"')

    @staticmethod
    def suggested_halo(tomograms, box_size):
        """Smallest halo whose crop covers the projected box at every used tilt of the tomograms.

        The box is projected with each tilt's rotation and scale (no particle
        rotation); its largest extent in x or y of the stack, plus the KB
        interpolation support, sets the crop.

        Parameters
        ----------
        tomograms : str or :class:`susan.data.Tomograms`
        box_size : int

        Returns
        -------
        int
        """
        import numpy as np
        import susan.data as ssa_data
        from susan.utils import euZYZ_to_rotm
        T = ssa_data.Tomograms(tomograms) if isinstance(tomograms, str) else tomograms
        h = 0.5*float(box_size)
        c = h*np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
        ext = 0.0
        for i in range(T.n_tomos):
            K = int(T.num_proj[i])
            use = T.proj_wgt[i, :K] > 0
            if not np.any(use):
                continue
            R = euZYZ_to_rotm(T.proj_eZYZ[i, :K][use].astype(np.float64), degrees=True)
            p = np.einsum('kij,cj->kci', R[:, :2], c)*T.proj_scale[i, :K][use, None, None]
            ext = max(ext, float((p.max(1) - p.min(1)).max()))
        return max(0, int(_math.ceil(0.5*(ext + _WBP_HALO_MARGIN - box_size))))

    def _halo(self, tomos_file, box_size):
        if self.halo == 'auto':
            return self.suggested_halo(tomos_file, box_size)
        h = int(self.halo)
        if self.rec_mode == 'wbp':
            s = self.suggested_halo(tomos_file, box_size)
            if h < s:
                import warnings
                warnings.warn('halo %d is below the suggested %d: the box corners miss data at some tilts.' % (h,s),stacklevel=3)
        return h

    def get_args(self, out_dir, tomos_file, ptcls_in, box_size):
        """Build the command-line argument string for ``susan_rec_subtomos``.

        Parameters
        ----------
        out_dir : str
            Output directory where individual subtomogram files are written.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Returns
        -------
        str
            Space-separated argument string ready to be appended to the
            ``susan_rec_subtomos`` command.
        """
        self._validate()
        if self.bandpass_fpix.lowpass <= 0:
            self.bandpass_fpix.lowpass = box_size/2-1
        n_threads = _get_n_threads(self.list_gpus_ids,self.workers_per_gpu)
        gpu_str   = _get_gpu_str(self.list_gpus_ids)
        args =        ' -tomos_file '      + tomos_file
        args = args + ' -out_dir '         + out_dir
        args = args + ' -ptcls_file '      + ptcls_in
        args = args + ' -n_threads %d'     % n_threads
        args = args + ' -gpu_list '        + gpu_str
        args = args + ' -box_size %d'      % box_size
        args = args + ' -halo %d'          % self._halo(tomos_file,box_size)
        args = args + ' -rec_mode '        + self.rec_mode
        args = args + ' -radial_wgt '      + self.radial_wgt
        args = args + ' -pad_size %d'      % self.extra_padding
        args = args + ' -pad_type '        + self.padding_type
        args = args + ' -norm_type '       + self.normalize_type
        args = args + ' -ctf_type '        + self.ctf_correction
        args = args + ' -format '          + self.format
        args = args + ' -bandpass %f,%f'   % (self.bandpass_fpix.highpass,self.bandpass_fpix.lowpass)
        args = args + ' -rolloff_f %f'     % self.bandpass_fpix.rolloff
        args = args + ' -ssnr_param %f,%f' % (self.ssnr.F,self.ssnr.S)
        args = args + ' -w_inv_iter %d'    % self.inversion.ite
        args = args + ' -w_inv_gstd %f'    % self.inversion.std
        args = args + ' -use_align %d'     % self.use_align
        args = args + ' -relion_ctf %d'    % self.relion_ctf
        args = args + ' -invert %d'        % self.invert_contrast
        args = args + ' -norm_output %d'   % self.normalize_output
        args = args + ' -boost_lowfq %f,%f,%f' % (self.boost_lowfreq.scale,self.boost_lowfreq.value,self.boost_lowfreq.decay)
        args = args + ' -verbosity %d'     % self.verbosity
        return args
    
    def reconstruct(self, out_pfx, tomos_file, ptcls_in, box_size):
        """Execute the subtomogram reconstruction on a single node.

        Parameters
        ----------
        out_pfx : str
            Output directory for the reconstructed subtomograms.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Raises
        ------
        RuntimeError
            If the ``susan_rec_subtomos`` binary returns a non-zero exit code.
        """
        cmd = 'susan_rec_subtomos ' + self.get_args(out_pfx,tomos_file,ptcls_in,box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the subtomogram reconstruction: ' + cmd)

###############################################################################

class CropProjection:
    """Projection-cropping engine for 2-D subtomogram alignment.

    Wraps the ``susan_crop_projections`` binary.  Crops 2-D projection patches
    around each particle position into *out_dir* for subsequent 2-D alignment.
    Configure the attributes, then call :meth:`extract`.

    .. rubric:: Attributes

    Attributes
    ----------
    num_threads : int
        Number of CPU threads to use.  Default: ``1``.
    normalize_type : str
        Per-patch normalisation.  One of ``'none'``, ``'zero_mean'``,
        ``'zero_mean_one_std'`` and ``'zero_mean_unit_var'``.
        ``'local'``: per-pixel zero mean / unit variance over a square window of half-side half the box.
        Default: ``'zero_mean_one_std'``.
    invert_contrast : bool
        Invert the sign of the cropped projections.  Default: ``False``.
    """

    def __init__(self):
        self.num_threads       = 1
        self.normalize_type    = 'zero_mean_one_std'
        self.invert_contrast   = False

    def _validate(self):
        _check_norm_type(self.normalize_type, False)

    def get_args(self, out_dir, tomos_file, ptcls_in, box_size):
        """Build the command-line argument string for ``susan_crop_projections``.

        Parameters
        ----------
        out_dir : str
            Output directory where cropped projection patches are written.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Patch size in pixels.

        Returns
        -------
        str
            Space-separated argument string ready to be appended to the
            ``susan_crop_projections`` command.
        """
        self._validate()
        args =        ' -tomos_file '      + tomos_file
        args = args + ' -out_dir '         + out_dir
        args = args + ' -ptcls_file '      + ptcls_in
        args = args + ' -box_size %d'      % box_size
        args = args + ' -n_threads %d'     % self.num_threads
        args = args + ' -norm_type '       + self.normalize_type
        args = args + ' -invert %d'        % self.invert_contrast
        return args

    def extract(self, out_pfx, tomos_file, ptcls_in, box_size):
        """Crop projection patches for all particles.

        Parameters
        ----------
        out_pfx : str
            Output directory for the cropped patches.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Patch size in pixels.

        Raises
        ------
        RuntimeError
            If the ``susan_crop_projections`` binary returns a non-zero exit
            code.
        """
        cmd = 'susan_crop_projections ' + self.get_args(out_pfx,tomos_file,ptcls_in,box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error cropping projections: ' + cmd)

###############################################################################

class CtfEstimator:
    """CTF estimation engine.

    Wraps the ``susan_estimate_ctf`` binary.  Estimates per-tilt defocus
    and astigmatism from the tilt-series stacks.  Configure the attributes,
    then call :meth:`estimate`.

    .. rubric:: Attributes

    Attributes
    ----------
    list_gpus_ids : list of int
        GPU device IDs to use.  Default: ``[0]``.
    workers_per_gpu : int
        Workers per GPU.  Each worker is a CPU thread that crops the particles
        and a GPU thread that processes them, so more workers help when the
        cropping is the bottleneck, at the cost of GPU memory per worker.
        Default: ``2``.
    resolution_max : float
        Highest resolution, in Ångströms, included in the CTF fit.  It sets the
        target sampling of the linearization (``new_apix = resolution_max/2``)
        and so the outer edge of every spectrum the estimator works on.
        Rarely needs changing.  Default: ``7``.
    defocus_angstroms : :class:`~susan.utils.datatypes.range_params`
        Defocus search range (min, max) in Ångströms.  Bounds the peak search
        in the linearized power spectrum, where defocus maps linearly onto the
        bin index.  It also frames the ellipse fit report.
        Default: ``range_params(10000, 65000)``.
    resolution_thres : float
        Correlation threshold that sets ``Defocus.max_res``.  The fitted CTF is
        correlated against the astigmatism-compensated radial average in
        sliding windows; the resolution limit is the highest frequency where
        that correlation stays above this value.  Lower values report a more
        optimistic limit.  Default: ``0.75``.
    overfocus : bool
        If ``True``, the signal is assumed to be overfocus and the estimated
        defocus is returned as a negative value; if ``False``, it is assumed
        to be underfocus and the defocus is returned as a positive value.
        Default: ``False``.
    est_phase_shift : bool
        If ``True``, the per-projection defocus sweep also scans a phase shift
        in ``nominal_phase_shift_deg`` +- 90 degrees and writes it to
        ``Defocus.ph_shft`` (radians).  If ``False``, ``ph_shft`` is
        ``nominal_phase_shift_deg`` for every projection.  Default: ``True``.
    nominal_phase_shift_deg : float
        Expected phase shift, in degrees: ``0`` without a phase plate, about
        ``90`` with a Volta phase plate.  The power spectrum cannot tell a
        phase shift from the same plus 180 degrees (the CTF with the opposite
        sign); the estimate is the one within +-90 degrees of this value.
        Default: ``0``.
    astigmatism : str
        Astigmatism model, from the ring of each projection's linearized
        spectrum (r = m + a cos 2theta + b sin 2theta):

        * ``'magnitude'`` (default): one U - V for the tilt series (the
          objective lens), kept only when significant; the angle per
          projection, where that projection's own astigmatism is significant.
        * ``'series'``: one U - V and one angle for the series.
        * ``'projection'``: U - V and angle fitted per projection.
        * ``'none'``: U = V.
    dechirp_cs : bool
        If ``True``, the spherical-aberration contribution is removed from the
        linearized signal before the peak search.  Under ``r = s**2`` its phase
        is exactly quadratic in ``r`` with a coefficient that holds only
        microscope constants, so it is removed without knowing the defocus.
        This sharpens the peak and removes a bias that grows quickly as
        ``resolution_max`` approaches ``2*pix_size``.  Default: ``True``.
    est_initial_snr : bool
        If ``True``, an initial per-projection weight is estimated from the
        depth of the Thon ring modulation and written as a ninth column of
        ``defocus.txt``, which :meth:`susan.data.Tomograms.set_defocus` loads
        into ``proj_wgt`` (and ``update_defocus`` then copies into the
        per-particle ``prj_w``).  The weight is sqrt(SSNR) of the projection
        (the weight enters linearly, so the amplitude ratio is the optimum),
        capped at 3 times the median of the stack (so one overestimated tilt
        cannot scale down the others) and normalised so the best tilt of each
        stack is ``1``; empty projections get ``0``.  If ``False``, the column is written as ``1`` for every
        projection.  Either way, projections whose estimate failed (no ring
        past the first zero follows the fitted CTF) get ``0``.
        Default: ``True``.
    verbosity : int
        Amount of progress information printed to the console, as in every
        other module: ``0`` silent, ``1`` basic, ``2`` full.  Default: ``1``.
    log_level : int
        Amount of debug data written to *out_dir*.  ``0`` writes only
        ``defocus.txt``; ``1`` adds the per-projection SVG reports and the
        main diagnostic volumes; ``2`` adds every intermediate power spectrum.
        This is what ``verbose`` used to control.  Default: ``0``.
    """

    _ASTIG = ('none','magnitude','series','projection')

    def __init__(self):
        self.list_gpus_ids     = [0]
        self.workers_per_gpu   = 2
        self.resolution_max    = 7
        self.defocus_angstroms = _dt.range_params(10000,65000)
        self.resolution_thres  = 0.75
        self.overfocus         = False
        self.est_phase_shift   = True
        self.nominal_phase_shift_deg = 0.0
        self.est_initial_snr   = True
        self.dechirp_cs        = True
        self.astigmatism       = 'magnitude'
        #self.mpi               = _dt.mpi_params('srun -n %d ',1)
        self.verbosity         = 1
        self.log_level         = 0
        
    def _validate(self):
        if not self.resolution_max > 0:
            raise ValueError('Resolution (angstroms): must be larger than 0')

        if self.defocus_angstroms.max_val < self.defocus_angstroms.min_val:
            raise ValueError('Defocus (angstroms): min is larger than max')

        if self.astigmatism not in self._ASTIG:
            raise ValueError('astigmatism: one of %s' % ', '.join("'%s'" % a for a in self._ASTIG))
            
    def get_args(self, out_dir, tomos_file, ptcls_in, box_size):
        """Build the command-line argument string for ``susan_estimate_ctf``.

        Parameters
        ----------
        out_dir : str
            Output directory where per-tilt CTF results are written.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file (used to select
            regions of interest).
        box_size : int
            Patch size in pixels used for CTF estimation.

        Returns
        -------
        str
            Space-separated argument string ready to be appended to the
            ``susan_estimate_ctf`` command.
        """
        self._validate()
        if out_dir[-1] == '/':
            out_dir = out_dir[:-1]
        n_threads = _get_n_threads(self.list_gpus_ids,self.workers_per_gpu)
        gpu_str   = _get_gpu_str(self.list_gpus_ids)
        args =        ' -tomos_in '        + tomos_file
        args = args + ' -data_out '        + out_dir
        args = args + ' -ptcls_file '      + ptcls_in
        args = args + ' -n_threads %d'     % n_threads
        args = args + ' -gpu_list '        + gpu_str
        args = args + ' -box_size %d'      % box_size
        args = args + ' -res_max %f'       % self.resolution_max
        args = args + ' -res_thres %f'     % self.resolution_thres
        args = args + ' -def_range %f,%f'  % (self.defocus_angstroms.min_val,self.defocus_angstroms.max_val)
        args = args + ' -overfocus %d'     % (1 if self.overfocus else 0)
        args = args + ' -est_phase_shift %d' % (1 if self.est_phase_shift else 0)
        args = args + ' -nominal_phase_shift %f' % _math.radians(self.nominal_phase_shift_deg)
        args = args + ' -est_initial_snr %d' % (1 if self.est_initial_snr else 0)
        args = args + ' -astig_type '      + self.astigmatism
        args = args + ' -dechirp_cs %d'      % (1 if self.dechirp_cs else 0)
        args = args + ' -verbosity %d'     % self.verbosity
        args = args + ' -log_level %d'     % self.log_level
        return args
    
    def estimate(self, out_dir, tomos_file, ptcls_in, box_size, tomos_out=None):
        """Execute the CTF estimation and return a tomograms object with the
        newly estimated defocus values applied.

        After the ``susan_estimate_ctf`` binary completes, ``tomos_file`` is
        re-loaded and each tomogram's defocus parameters are refreshed from
        ``<out_dir>/Tomo<tomo_id:05d>/defocus.txt``.

        Parameters
        ----------
        out_dir : str
            Output directory for CTF results.
        tomos_file : str
            Path to the input ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Patch size in pixels.
        tomos_out : str, optional
            If given, the updated tomograms object is saved to this path
            (``.tomostxt``).

        Returns
        -------
        :class:`susan.data.Tomograms`
            Tomograms loaded from ``tomos_file`` with the newly estimated
            defocus values applied for every tomogram.

        Raises
        ------
        RuntimeError
            If the ``susan_estimate_ctf`` binary returns a non-zero exit code.
        """
        cmd = 'susan_estimate_ctf ' + self.get_args(out_dir,tomos_file,ptcls_in,box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the CTF estimation: ' + cmd)

        from susan.data.Tomograms import Tomograms as _Tomograms
        if out_dir.endswith('/'):
            out_dir = out_dir[:-1]
        tomos = _Tomograms(tomos_file)
        for i in range(tomos.n_tomos):
            def_file = '%s/Tomo%05d/defocus.txt' % (out_dir, int(tomos.tomo_id[i]))
            tomos.set_defocus(i, def_file)
        if tomos_out is not None:
            tomos.save(tomos_out)
        return tomos

###############################################################################

class CtfRefiner(_BandpassFpix):
    """Per-particle CTF refinement engine.

    Wraps the ``susan_ctf_refiner`` binary.  Jointly refines defocus, tilt
    angles, and in-plane shifts for each particle.  Configure the attributes,
    then call :meth:`refine` (single-node) or :meth:`refine_mpi` (multi-node
    MPI).

    .. rubric:: Attributes

    Attributes
    ----------
    list_gpus_ids : list of int
        GPU device IDs to use.  Default: ``[0]``.
    workers_per_gpu : int
        Workers per GPU.  Each worker is a CPU thread that crops the particles
        and a GPU thread that processes them, so more workers help when the
        cropping is the bottleneck, at the cost of GPU memory per worker.
        Default: ``1``.
    bandpass_fpix : :class:`~susan.utils.datatypes.bandpass`
        Bandpass in Fourier pixels of the box, applied during refinement.  See
        :class:`~susan.utils.datatypes.bandpass` for the exact shape.  A
        lowpass <= 0 means the full range.  ``bandpass`` is an alias.
        Default: ``bandpass(0, -1, 2)``.
    extra_padding : int
        Extra zero-padding (pixels) added on each side before FFT.
        Default: ``0``.
    padding_type : str
        Fill of the padded region and of the box pixels outside the stack
        frame or on its alignment fill: ``'noise'`` (gaussian with the mean
        and std of the projection's valid pixels) or ``'zero'`` (their mean,
        0 once the mean is removed).  Default: ``'noise'``.
    normalize_type : str
        Per-substack normalisation.  One of ``'none'``, ``'zero_mean'``,
        ``'zero_mean_one_std'``, ``'zero_mean_unit_var'``,
        ``'poisson_raw'``, ``'poisson_normal'``.
        ``'poisson_raw'`` (Anscombe transform) and ``'poisson_normal'``
        (generalized Anscombe transform with the camera gain and offset
        estimated per projection) are experimental: only for stacks of
        detector counts or a linear scaling of them, not for dose-weighted,
        binned by averaging or interpolated stacks.
        ``'local'``: per-pixel zero mean / unit variance over a square window
        of half-side 1.2 x the reference radius; ``'local:<ratio>'`` sets the
        multiple (e.g. ``'local:0.75'``).  Half the box without a reference.
        Default: ``'zero_mean_one_std'``.
    cc_type : str
        Cross-correlation variant used for scoring: ``'basic'``, ``'cfsc'``
        or ``'cfsc_substack'``.  ``'cfsc'`` whitens both the substack and the
        3D reference map; ``'cfsc_substack'`` whitens only the substack and
        leaves the reference untouched.  Default: ``'cfsc_substack'``.
    halfsets_independ : bool
        Process the two half-sets with independent references.
        Default: ``False``.
    refine_astigmatism : bool
        Refine per-particle astigmatism (``def_U``, ``def_V``, ``def_ang``).
        Default: ``False``.
    phase_flip : bool
        Apply CTF phase-flipping to the projections instead of full CTF
        multiplication during refinement.  Useful when the data is noisy
        or to prevent overfitting. Default: ``False``.
    defocus_angstroms : :class:`~susan.utils.datatypes.search_params`
        Defocus search in Ångströms.  ``span`` is the total width, as in the
        aligner's angular search: the deltas go from ``-span/2`` to
        ``span/2`` around the current defocus, with the step adjusted to
        divide the half-width.
        Default: ``search_params(1000, 100)`` (``-500 .. 500`` Å).
    angles : :class:`~susan.utils.datatypes.search_params`
        Astigmatism-angle search in degrees (only with
        :attr:`refine_astigmatism`); ``span`` is the total width
        (``-span/2 .. span/2``).
        Default: ``search_params(2, 1)``.
    phase_shift_deg : :class:`~susan.utils.datatypes.search_params`
        Phase-shift search in sexagesimal degrees (converted to radians
        before being passed to the binary); ``span`` is the total width
        (``-span/2 .. span/2``).  ``span = 0`` disables the search (single
        iteration at the stored per-projection value).  Useful for Volta
        phase-plate data where the plate setting drifts.
        Default: ``search_params(0, 1)``.
    offset : :class:`~susan.utils.datatypes.offset_params`
        In-plane translational search range and step.
        Default: ``offset_params([4, 4, 4], 1, 'circle')``.
    ssnr : :class:`~susan.utils.datatypes.ssnr`
        Ad-hoc SSNR model for CTF weighting.
        Default: ``ssnr(0, 0.001)``.
    offset_sigma : float
        Standard deviation (pixels) of a Gaussian prior on the translation.
        The per-projection score of the joint (defocus, phase shift,
        translation) search is a log posterior in CC units,
        ``CC − λ·(|t|²/(2·offset_sigma²) + (dU² + dV²)/(2·defocus_sigma²) +
        dP²/(2·phase_sigma²))``, with ``λ = sd_CC² / A`` measured per
        projection at the starting CTF (CC noise on a ring of offsets outside
        the peak, peak height above its median), as the aligner's priors.
        So the priors' effect follows the data.  Raw CC values are kept in
        the outputs.  ``0`` (default) disables it.
    defocus_sigma : float
        Standard deviation (Ångströms) of a Gaussian prior on the defocus
        deviation ``(dU, dV)`` from the starting values (see
        :attr:`offset_sigma`).  Set it to the expected per-projection error
        of the starting defocus.  A single projection constrains the defocus
        weakly, so without this prior the per-projection estimate follows the
        noise (synthetic EMPIAR-10064-like data: 1200 Å error from a 400 Å
        start); with it the estimate stays near the start unless the data
        disagree clearly.  ``0`` (default) disables it.
    phase_sigma_deg : float
        Standard deviation (sexagesimal degrees) of a Gaussian prior on the
        phase-shift deviation (see :attr:`offset_sigma`).  Converted to
        radians before being passed to the binary.  ``0`` (default)
        disables it.
    output_type : str
        ``'refinement'`` (default): the free per-particle search; the refined
        particles are written to the output file.  ``'refinement_stats'``: no
        per-particle search and the particles are written unchanged, plus
        ``{output stem}.ctfstats.npz`` with the CTF statistics pooled per
        tomogram in equal-count groups of the particle x, y
        (:attr:`stats_groups`; with :attr:`halfsets_independ` drawn per
        half-set), over the defocus grid of :attr:`defocus_angstroms`; the
        substack and reference whitened as :attr:`cc_type` (``'basic'``
        recommended: the whitening biases the defocus).  Requires a
        :attr:`defocus_angstroms` span larger than 0.  Read it with
        :func:`susan.io.ctf_stats.read`, correct the particles with
        :class:`susan.solvers.SolverCTF`.  ``'refinement_covar'``: as
        ``'refinement'`` (the search with the priors), plus
        ``{output stem}.stats.npz`` (the layout of the aligner's
        ``'alignment_covar'``) with the evidence at the refined CTF of every
        particle and projection: the peak statistics of the raw CC over the
        offsets, the CC to log-likelihood factor of its noise ring and the
        curvature of the best CC along the mean defocus, the astigmatism, the
        astigmatism angle and the phase shift (each searched axis; one extra
        correlation, plus two per axis);
        :func:`susan.io.ali_stats.ctf_posterior` turns them into the
        posterior covariance of the shift and the CTF parameters.
    stats_groups : list of int
        Group sizes gs of ``'refinement_stats'``: gs x gs equal-count bins of
        the particle x, y per tomogram.  The solver needs 1.
        Default: ``[1]``.
    mpi : :class:`~susan.utils.datatypes.mpi_params`
        MPI launcher configuration used by :meth:`refine_mpi`.
        Default: ``mpi_params('srun -n %d ', 1)``.
    verbosity : int
        Verbosity level passed to the binary.  Default: ``0``.
    """

    def __init__(self):
        self.list_gpus_ids      = [0]
        self.workers_per_gpu    = 1
        self.bandpass_fpix      = _dt.bandpass(0,-1,2)
        self.extra_padding      = 0
        self.padding_type       = 'noise'
        self.normalize_type     = 'zero_mean_one_std'
        self.cc_type            = 'cfsc_substack'
        self.halfsets_independ  = False
        self.refine_astigmatism = False
        self.phase_flip         = False
        self.defocus_angstroms  = _dt.search_params(1000,100)
        self.angles             = _dt.search_params(2,1)
        self.phase_shift_deg    = _dt.search_params(0,1)
        self.offset             = _dt.offset_params([4,4,4],1,'circle')
        self.ssnr               = _dt.ssnr(0,0.001)
        self.offset_sigma       = 0.0
        self.defocus_sigma      = 0.0
        self.phase_sigma_deg    = 0.0
        self.output_type        = 'refinement'
        self.stats_groups       = [1]
        self.mpi                = _dt.mpi_params('srun -n %d ',1)
        self.verbosity          = 0

    def set_offset_search(self, off_range):
        """Set the in-plane offset search range.

        Parameters
        ----------
        off_range : float or sequence of float
            Search range in pixels.

            * **scalar** — same range applied to X, Y, and Z.
            * **2-element sequence** — ``[XY, Z]``.
            * **3-element sequence** — ``[X, Y, Z]``.

        Raises
        ------
        ValueError
            If *off_range* has more than 3 elements.
        """
        if isinstance(off_range,int) or isinstance(off_range,float):
            self.offset.span = (off_range,off_range,off_range)
        elif len(off_range) == 3:
            self.offset.span = off_range
        elif len(off_range) == 2:
            self.offset.span = (off_range[0],off_range[0],off_range[1])
        else:
            raise ValueError('Offset range can have up to 3 elements.')
        
    def _validate(self):
        if not self.padding_type in ['zero','noise']:
            raise ValueError('Invalid padding type. Only "zero" or "noise" are valid')
        
        _check_norm_type(self.normalize_type, True)
        
        if not self.cc_type in ['basic','cfsc','cfsc_substack']:
            raise ValueError('Invalid cc type. Only "basic", "cfsc" or "cfsc_substack" are valid')
        
        if not self.defocus_angstroms.step > 0 or not self.angles.step > 0 or not self.phase_shift_deg.step > 0:
            raise ValueError('The steps values must be larger than 0')

        if self.defocus_angstroms.span > 0 and self.defocus_angstroms.span < self.defocus_angstroms.step:
            raise ValueError('Defocus (Angstroms): Step cannot be larger than Range/Span')

        if self.angles.span > 0 and self.angles.span < self.angles.step:
            raise ValueError('Angles (degrees): Step cannot be larger than Range/Span')

        if self.phase_shift_deg.span > 0 and self.phase_shift_deg.span < self.phase_shift_deg.step:
            raise ValueError('Phase shift (degrees): Step cannot be larger than Range/Span')

        if self.offset_sigma < 0:
            raise ValueError('offset_sigma must be >= 0 (0 disables the translational prior).')

        if self.defocus_sigma < 0:
            raise ValueError('defocus_sigma must be >= 0 (0 disables the defocus prior).')

        if self.phase_sigma_deg < 0:
            raise ValueError('phase_sigma_deg must be >= 0 (0 disables the phase-shift prior).')

        if not self.output_type in ['refinement','refinement_stats','refinement_covar']:
            raise ValueError('Invalid output type. Only "refinement", "refinement_stats" or "refinement_covar" are valid')

        if self.output_type == 'refinement_stats' and not self.defocus_angstroms.span > 0:
            raise ValueError('output_type "refinement_stats" requires a defocus_angstroms span larger than 0')

        if not 1 <= len(self.stats_groups) <= 8 or any(int(g) < 1 for g in self.stats_groups):
            raise ValueError('stats_groups: 1 to 8 group sizes, each at least 1')

    def get_args(self, ptcls_out, refs_file, tomos_file, ptcls_in, box_size):
        """Build the command-line argument string for ``susan_ctf_refiner``.

        Parameters
        ----------
        ptcls_out : str
            Path for the output ``.ptclsraw`` file with refined CTF parameters.
        refs_file : str
            Path to the ``.refstxt`` references file.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Returns
        -------
        str
            Space-separated argument string ready to be appended to the
            ``susan_ctf_refiner`` command.
        """
        self._validate()
        _warn_multiclass(refs_file,'The CTF refinement')
        if self.bandpass_fpix.lowpass <= 0:
            self.bandpass_fpix.lowpass = (box_size/2) - 1
        n_threads = _get_n_threads(self.list_gpus_ids,self.workers_per_gpu)
        gpu_str   = _get_gpu_str(self.list_gpus_ids)
        args =        ' -tomos_file '      + tomos_file
        args = args + ' -ptcls_in '        + ptcls_in
        args = args + ' -ptcls_out '       + ptcls_out
        args = args + ' -refs_file '       + refs_file
        args = args + ' -n_threads %d'     % n_threads
        args = args + ' -gpu_list '        + gpu_str
        args = args + ' -box_size %d'      % box_size
        args = args + ' -pad_size %d'      % self.extra_padding
        args = args + ' -pad_type '        + self.padding_type
        args = args + ' -norm_type '       + self.normalize_type
        args = args + ' -cc_type '         + self.cc_type
        args = args + ' -ssnr_param %f,%f' % (self.ssnr.F,self.ssnr.S)
        args = args + ' -bandpass %f,%f'   % (self.bandpass_fpix.highpass,self.bandpass_fpix.lowpass)
        args = args + ' -rolloff_f %f'     % self.bandpass_fpix.rolloff
        args = args + ' -def_search %f,%f' % (self.defocus_angstroms.span,self.defocus_angstroms.step)
        args = args + ' -ang_search %f,%f' % (self.angles.span,self.angles.step)
        args = args + ' -phase_shift_search %f,%f' % (_math.radians(self.phase_shift_deg.span),_math.radians(self.phase_shift_deg.step))
        args = args + ' -use_halves %d'    % self.halfsets_independ
        args = args + ' -verbosity %d'     % self.verbosity
        args = args + ' -refine_astig %d'  % self.refine_astigmatism
        args = args + ' -phase_flip %d'    % self.phase_flip
        args = args + ' -off_params %f,%f,%f,%f'  % (self.offset.span[0],self.offset.span[1],self.offset.span[2],self.offset.step)
        args = args + ' -offset_sigma %f'  % self.offset_sigma
        args = args + ' -defocus_sigma %f' % self.defocus_sigma
        args = args + ' -phase_sigma %f'   % _math.radians(self.phase_sigma_deg)
        args = args + ' -output_type '     + self.output_type
        if self.output_type == 'refinement_stats':
            args = args + ' -stats_groups '    + ','.join('%d' % int(g) for g in self.stats_groups)
        return args

    def refine(self, ptcls_out, refs_file, tomos_file, ptcls_in, box_size):
        """Execute the CTF refinement on a single node.

        Parameters
        ----------
        ptcls_out : str
            Path for the output ``.ptclsraw`` file.
        refs_file : str
            Path to the ``.refstxt`` references file.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Raises
        ------
        RuntimeError
            If the ``susan_ctf_refiner`` binary returns a non-zero exit code.
        """
        cmd = 'susan_ctf_refiner ' + self.get_args(ptcls_out, refs_file, tomos_file, ptcls_in, box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the refinement: ' + cmd)

    def refine_mpi(self, ptcls_out, refs_file, tomos_file, ptcls_in, box_size):
        """Execute the CTF refinement using MPI across multiple nodes.

        The MPI command is taken from :attr:`mpi`.

        Parameters
        ----------
        ptcls_out : str
            Path for the output ``.ptclsraw`` file.
        refs_file : str
            Path to the ``.refstxt`` references file.
        tomos_file : str
            Path to the ``.tomostxt`` tomograms file.
        ptcls_in : str
            Path to the input ``.ptclsraw`` particles file.
        box_size : int
            Subvolume box size in pixels.

        Raises
        ------
        RuntimeError
            If the MPI binary returns a non-zero exit code.
        """
        cmd = self.mpi.gen_cmd() + ' ' + _os.path.dirname(_os.path.abspath(__file__)) + '/bin/susan_ctf_refiner_mpi ' + self.get_args(ptcls_out, refs_file, tomos_file, ptcls_in, box_size)
        rslt = _os.system(cmd)
        if not rslt == 0:
            raise RuntimeError('Error executing the refinement: ' + cmd)

