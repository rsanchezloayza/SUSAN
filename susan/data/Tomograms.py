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

import os as _os
import warnings as _warnings
import xml.etree.ElementTree as _ET
import susan.utils.txt_parser as _prsr
import numpy as _np

import susan.io.mrc as _mrc
from susan.io.mrc import get_info as _mrc_info
from susan.io import tlt as _tlt
from susan.io import xf  as _xf

from susan.utils import is_extension as _is_ext
from susan.utils import force_extension as _force_ext
from susan.utils import euZYZ_rotm as _euZYZ_rotm
from susan.utils import rotm_euZYZ as _rotm_euZYZ
from susan.utils import euZYZ_to_rotm as _euZYZ_to_rotm
from susan.utils import bin_frame as _bin_frame
from susan.utils import bin_frame_shape as _bin_frame_shape

_APIX_RTOL = 1e-4  # relative tolerance of the MRC header pixel size (float32 cell / sampling)
_WARP_GRID_SIGN  =  1  # raw-frame position = geometry + offset - sign*GridMovement
_WARP_PLANE_SIGN = -1  # slab slopes = sign*(-nx/nz, -ny/nz) from PlaneNormal
_WARP_DOSE_B     =  4  # Warp dose weighting: B = -4 A^2 per e/A^2 of accumulated dose

def _warp_grid(root,tag):
    """Warp XML grid ``tag`` as (Depth, Height, Width), or None if absent."""
    g = root.find(tag)
    if g is None:
        return None
    W,H,D = (int(g.get(k)) for k in ('Width','Height','Depth'))
    a = _np.zeros((D,H,W))
    for n in g:
        a[int(n.get('Z')),int(n.get('Y')),int(n.get('X'))] = float(n.get('Value'))
    return a

def _warp_grid_similarity(gx,gy,nx,ny,apix):
    """Per-tilt least-squares ``shift(p) = M p + t``, ``M = [[a,-s],[s,a]]``, of a Warp grid (Å).

    ``p`` in pixels from the image centre; the nodes span the image, edge to edge. Only the
    similarity part is kept: an anisotropic stretch would become a tilt change in
    :func:`_xf_geometry`, wrong away from depth 0. Returns M (K,2,2), t (K,2) in pixels, and the
    rms of the residual and of the grid (K,), in pixels.
    """
    K,H,W = gx.shape
    x,y = (v.ravel() for v in _np.meshgrid(_np.linspace(-0.5,0.5,W)*nx,_np.linspace(-0.5,0.5,H)*ny))
    o,z = _np.ones(x.size),_np.zeros(x.size)
    P = _np.concatenate([_np.column_stack([x,-y,o,z]),_np.column_stack([y,x,z,o])])
    M,t = _np.zeros((K,2,2)),_np.zeros((K,2))
    res,tot = _np.zeros(K),_np.zeros(K)
    for k in range(K):
        S = _np.concatenate([gx[k].ravel(),gy[k].ravel()])/apix
        a,s,t[k,0],t[k,1] = _np.linalg.lstsq(P,S,rcond=None)[0]
        M[k] = [[a,-s],[s,a]]
        res[k] = _np.sqrt(2*((S - P @ _np.array([a,s,*t[k]]))**2).mean())
        tot[k] = _np.sqrt(2*(S**2).mean())
    return M,t,res,tot

def tilt_eZYZ(eu):
    """Projection ZYZ angles (degrees, ``(..., 3)``) in the tilt convention of the .tomostxt.

    The same rotation as ``(a + 180, -b, c + 180)``; the one with the last Z in [-90, 90] is
    kept, so the Y angle is the signed tilt (in [-180, 180]) and the in-plane rotation goes to
    the first Z. All angles in [-180, 180).
    """
    e = _np.array(eu,_np.float64)
    wrap = lambda x: (x + 180.0) % 360.0 - 180.0
    flip = _np.abs(wrap(e[...,2])) > 90.0
    e[...,0] += 180.0*flip
    e[...,1] *= _np.where(flip,-1.0,1.0)
    e[...,2] += 180.0*flip
    return wrap(e)

def _imod_view(tilt,xtilt=0.0):
    """IMOD view rotation (float64) for a tilt and an x-axis tilt (degrees): ``Ry(tilt) Rx(xtilt)``."""
    t,a = _np.radians(tilt),_np.radians(xtilt)
    Ry = _np.array([[_np.cos(t),0.0,_np.sin(t)],[0.0,1.0,0.0],[-_np.sin(t),0.0,_np.cos(t)]])
    Rx = _np.array([[1.0,0.0,0.0],[0.0,_np.cos(a),-_np.sin(a)],[0.0,_np.sin(a),_np.cos(a)]])
    return Ry @ Rx

def _xf_geometry(A,d,tilt,xtilt=0.0):
    """Raw-stack projection for one IMOD .xf line, tilt and x-axis tilt (degrees).

    IMOD maps raw to aligned as ``A (x - c) + d`` about ``c = N/2 - 0.5``
    (0-based pixels, odd or even ``N``); SUSAN's stack centre is ``N/2``. The in-plane block of
    ``A^-1 R_view`` (:func:`_imod_view`) is split by SVD as
    ``s Rz(a) diag(cos b, 1) Rz(c)``, so stretch and skew become a 3D rotation
    and ``s`` an isotropic scale.

    Returns
    -------
    rot : ndarray, float32, shape (3, 3)
    shift : ndarray, float64, shape (2,)
        In pixels of the .xf.
    scale : float
    """
    Ai    = _np.linalg.inv(_np.asarray(A,_np.float64))
    G = Ai @ _imod_view(tilt,xtilt)[:2]
    U,S,Vt = _np.linalg.svd(G[:,:2])
    if _np.linalg.det(U) < 0:
        U[:,1] *= -1
        S[1]   *= -1
    if _np.linalg.det(Vt) < 0:
        Vt[1] *= -1
        S[1]  *= -1
    K  = _np.array([[0.0,-1.0],[1.0,0.0]])  # K diag(x,y) K^T = diag(y,x)
    Ra = _np.eye(3)
    Rc = _np.eye(3)
    Ra[:2,:2] = U @ K
    Rc[:2,:2] = K.T @ Vt
    b   = _np.arccos(_np.clip(S[1]/S[0],-1.0,1.0))
    rot,best = None,_np.inf
    for beta in (b,-b):  # the sign of the tilt is fixed by the z column
        Ry = _np.zeros([3,3],_np.float32)
        _euZYZ_rotm(Ry,_np.array([0.0,beta,0.0],_np.float32))
        R = Ra @ Ry.astype(_np.float64) @ Rc
        err = _np.abs(S[0]*R[:2,2] - G[:,2]).sum()
        if err < best:
            rot,best = R,err
    shift = Ai @ (-_np.asarray(d,_np.float64)) + (Ai - _np.eye(2)) @ _np.full(2,0.5)
    return rot.astype(_np.float32),shift,float(S[0])

def _geometry_xf(R,s,shift,use_xtilt):
    """Inverse of :func:`_xf_geometry`: IMOD view for ``R``, scale ``s`` and ``shift`` (pixels).

    With ``use_xtilt``, ``R = Rz(phi) Ry(tilt) Rx(xtilt)`` and the .xf is the
    similarity ``Rz(-phi) / s``: exact. Otherwise ``xtilt = 0`` and the .xf
    matches ``s R`` exactly at depth 0, with the tilt that best matches the
    depth direction; ``depth_err`` is what is left of it (pixels of position
    error per pixel of depth).

    Returns
    -------
    A : ndarray, float64, shape (2, 2)
    d : ndarray, float64, shape (2,)
    tilt, xtilt, depth_err : float
    """
    R = _np.asarray(R,_np.float64)
    if use_xtilt:
        tilt  = _np.degrees(_np.arctan2(-R[2,0],_np.hypot(R[0,0],R[1,0])))
        xtilt = _np.degrees(_np.arctan2(R[2,1],R[2,2]))
        phi   = _np.arctan2(R[1,0],R[0,0])
        c,sn  = _np.cos(phi),_np.sin(phi)
        Ai    = s*_np.array([[c,-sn],[sn,c]])
        depth_err = 0.0
    else:
        r0,r2 = R[:2,0],R[:2,2]
        tilt  = _np.degrees(_np.arctan2(r0 @ r2,r0 @ r0))
        xtilt = 0.0
        Ai    = s*R[:2,:2] @ _np.diag([1.0/_np.cos(_np.radians(tilt)),1.0])
        depth_err = float(s*_np.linalg.norm(r2 - r0*_np.tan(_np.radians(tilt))))
    A = _np.linalg.inv(Ai)
    d = 0.5 - A @ (0.5 + _np.asarray(shift,_np.float64))
    return A,d,float(tilt),float(xtilt),depth_err

def lookup_cix(id_table,tomo_id) -> tuple[_np.ndarray, _np.ndarray]:
    """Map tomogram IDs onto their index in ``id_table``.

    Parameters
    ----------
    id_table : ndarray, uint32, shape (N,)
        Tomogram IDs, in container order.  Need not be sorted.
    tomo_id : int or array_like of uint32
        IDs to look up.

    Returns
    -------
    cix : ndarray, int64
        Index into ``id_table``.  Undefined where *valid* is False.
    valid : ndarray of bool
        True where the ID was found.
    """
    ids = _np.asarray(tomo_id,dtype=_np.uint32)
    if id_table.shape[0] == 0:
        return _np.full(ids.shape,-1,dtype=_np.int64),_np.zeros(ids.shape,dtype=bool)
    order = _np.argsort(id_table)
    pos   = _np.searchsorted(id_table[order],ids).clip(0,id_table.shape[0]-1)
    cix   = order[pos].astype(_np.int64)
    valid = (id_table[cix] == ids)
    return cix,valid

class Tomograms:
    """Per-tomogram metadata container for SUSAN workflows.

    Holds geometry, CTF, and acquisition parameters for a set of tomograms.
    Each tomogram entry stores per-projection tilt angles, alignment shifts,
    defocus values, and microscope optics.

    File format: plain-text ``.tomostxt`` (key-value header per tomogram
    followed by one data row per projection).

    .. rubric:: Geometry & acquisition

    .. attribute:: tomo_id
       :type: ndarray, uint32, shape (N,)

       User-assigned integer ID for each tomogram.

    .. attribute:: tomo_size
       :type: ndarray, uint32, shape (N, 3)

       Tomogram dimensions (X, Y, Z) in pixels.

    .. attribute:: tomo_position
       :type: ndarray, float32, shape (N, 3)

       Origin offset (X, Y, Z) of the tomogram in Ångströms, subtracted from
       the particle position before projecting.  Same units as
       :attr:`Particles.position`.  Defaults to (0, 0, 0), which is a no-op.

    .. attribute:: stack_file
       :type: list of str, length N

       Path to the tilt-series image stack for each tomogram.

    .. attribute:: stack_size
       :type: ndarray, uint32, shape (N, 3)

       Stack dimensions (X, Y, n_proj) in pixels.

    .. attribute:: num_proj
       :type: ndarray, uint32, shape (N,)

       Number of valid projections for each tomogram.

    .. attribute:: pix_size
       :type: ndarray, float32, shape (N,)

       Pixel size in Ångströms.

    .. attribute:: proj_eZYZ
       :type: ndarray, float32, shape (N, P, 3)

       Per-projection tilt orientation as ZYZ Euler angles in degrees. Saved
       in the convention of :func:`tilt_eZYZ`: Y is the signed tilt, the last
       Z in [-90, 90].

    .. attribute:: proj_shift
       :type: ndarray, float32, shape (N, P, 2)

       Per-projection in-plane shifts (X, Y) in Ångströms.

    .. attribute:: proj_wgt
       :type: ndarray, float32, shape (N, P)

       Per-projection weight (0 = excluded, 1 = active).

    .. attribute:: proj_scale
       :type: ndarray, float32, shape (N, P)

       Per-projection magnification of the projected positions (x and y in
       the stack; 1 = none). Set by :meth:`set_angles` from the IMOD .xf.

    .. attribute:: doses
       :type: ndarray, float32, shape (N, P)

       Cumulative electron dose per projection in e⁻/Ų.

    .. attribute:: nominal_tilt_angles
       :type: ndarray, float32, shape (N, P)

       Stage tilt angles in degrees (from the .tlt file).

    .. rubric:: Optics

    .. attribute:: voltage
       :type: ndarray, float32, shape (N,)

       Accelerating voltage in kV.  Default 300.

    .. attribute:: sph_aber
       :type: ndarray, float32, shape (N,)

       Spherical aberration Cs in mm.  Default 2.7.

    .. attribute:: amp_cont
       :type: ndarray, float32, shape (N,)

       Amplitude contrast fraction.  Default 0.07.

    .. attribute:: handedness
       :type: ndarray, float32, shape (N,)

       Z-axis handedness (+1 or −1).  Default −1.

    .. attribute:: slab_plane
       :type: ndarray, float32, shape (N, 3)

       Specimen plane (dz/dx, dz/dy, z0): Z = dz/dx X + dz/dy Y + z0, with X, Y,
       Z in Ångströms from the tomogram centre (the slopes are dimensionless).
       Default 0 (the tomogram mid-plane; not set).

    .. attribute:: slab_thickness
       :type: ndarray, float32, shape (N,)

       Specimen thickness in Ångströms, centred on :attr:`slab_plane`.
       Default 0 (not set).

    .. rubric:: CTF

    .. attribute:: def_U, def_V
       :type: ndarray, float32, shape (N, P)

       Per-projection defocus major/minor axis in Ångströms.

    .. attribute:: def_ang
       :type: ndarray, float32, shape (N, P)

       Defocus astigmatism angle in degrees.

    .. attribute:: def_phas
       :type: ndarray, float32, shape (N, P)

       Phase shift in radians (as ``Defocus.ph_shft`` in the C++ code).

    .. attribute:: def_Bfct
       :type: ndarray, float32, shape (N, P)

       Per-projection B-factor in Å², applied as :math:`e^{-s^2 B/4}`.  Part of
       the CTF model, and therefore *compensated*: the Wiener inversion
       deconvolves it.  Seeds :attr:`susan.data.Particles.def_Bfct`.

    .. attribute:: def_ExFl
       :type: ndarray, float32, shape (N, P)

       Per-projection exposure filter (dose) in Å², applied as
       :math:`e^{-s^2 D/4}`.  Despite sharing its form with :attr:`def_Bfct`,
       it is *uncompensated*: it enters the Wiener numerator only, so it
       persists in the reconstructed map.  Seeds
       :attr:`susan.data.Particles.def_ExFl`.  See :doc:`/cryoet`.

    .. attribute:: def_mres
       :type: ndarray, float32, shape (N, P)

       Maximum resolution used for CTF fitting in Ångströms.

    .. attribute:: def_scor
       :type: ndarray, float32, shape (N, P)

       CTF fit score.

    .. attribute:: ctf_scale_factor
       :type: ndarray, float32, shape (N, P)

       Per-projection CTF scale factor (RELION convention).
    """

    def __init__(self, filename=None, n_tomo=0, n_proj=0):
        """Load from file or allocate an empty container.

        Parameters
        ----------
        filename : str, optional
            Path to a ``.tomostxt`` file to load.
        n_tomo : int
            Number of tomograms to allocate (used when filename is None).
            0 gives an empty container, to fill with :meth:`add_tomogram`.
        n_proj : int
            Maximum number of projections per tomogram (used when filename is
            None). It grows as needed in :meth:`add_tomogram`.
        """
        if isinstance(filename, str):
            self._load(filename)
        else:
            if n_tomo >= 0 and n_proj >= 0:
                self._alloc(n_tomo,n_proj)
            else:
                raise NameError('Invalid input')
    
    def get_n_tomos(self) -> int:
        """Return the number of tomograms stored."""
        return self.tomo_id.shape[0]

    def get_n_projs(self) -> int:
        """Return the maximum number of projections per tomogram."""
        return self.proj_eZYZ.shape[1]
    
    n_tomos = property(get_n_tomos)
    n_projs = property(get_n_projs)

    def _cix_lookup(self,tomo_id):
        return lookup_cix(self.tomo_id,tomo_id)

    def get_cix(self,tomo_id,strict=True) -> _np.ndarray | int:
        """Map tomogram IDs to their index in this ``Tomograms`` container.

        Parameters
        ----------
        tomo_id : int or array_like of uint32
            Tomogram ID, or array of IDs (e.g. ``Particles.tomo_id``).
        strict : bool, optional
            When True (default), raise if any ID is not present.  When False,
            missing IDs map to -1.

        Returns
        -------
        int or ndarray, int64
            Index into the tomogram arrays, matching the shape of the input.
            Scalar input gives a scalar result.

        Raises
        ------
        ValueError
            If *strict* and one or more IDs are not in this container.
        """
        cix,valid = self._cix_lookup(tomo_id)
        if not valid.all():
            if strict:
                missing = _np.unique(_np.asarray(tomo_id,dtype=_np.uint32)[~valid])
                raise ValueError('tomo_id not found in the tomograms: '
                                 + ','.join(str(m) for m in missing))
            cix = _np.where(valid,cix,-1)
        return cix if cix.ndim > 0 else int(cix)

    def has_tomo(self,tomo_id) -> _np.ndarray | bool:
        """Check which tomogram IDs are present in this container.

        Parameters
        ----------
        tomo_id : int or array_like of uint32
            Tomogram ID, or array of IDs (e.g. ``Particles.tomo_id``).

        Returns
        -------
        bool or ndarray of bool
            True where the ID exists in this container.  Scalar input gives a
            scalar result.
        """
        valid = self._cix_lookup(tomo_id)[1]
        return valid if valid.ndim > 0 else bool(valid)

    def get_is_set(self) -> _np.ndarray:
        """Return a boolean mask of the populated entries.

        An entry is considered *set* once it has a ``stack_file``: that is the
        only field :meth:`__init__` leaves empty, and every way of populating a
        tomogram (:meth:`set_stack`, :meth:`_load`, :meth:`merge_tomos`) fills
        it.  Unset entries are the slots reserved by
        :meth:`add_empty_tomogram_entries` (or by ``Tomograms(n_tomo=...)``)
        that have not been used yet; they are skipped by :meth:`save`.

        Returns
        -------
        ndarray, bool, shape (N,)
        """
        return _np.array([len(str(s)) > 0 for s in self.stack_file],dtype=bool)

    def get_n_set(self) -> int:
        """Return the number of populated entries.  See :meth:`get_is_set`."""
        return int(self.get_is_set().sum())

    def get_next_free_idx(self) -> int:
        """Return the index of the first unset entry, or -1 if there is none.

        Intended to fill a preallocated object without tracking indices::

            i = tomos.next_free_idx
            tomos.set_stack(i,'tomo_001.ali')
        """
        is_set = self.get_is_set()
        if is_set.all():
            return -1
        return int(_np.argmin(is_set))

    is_set        = property(get_is_set)
    n_set         = property(get_n_set)
    next_free_idx = property(get_next_free_idx)

    def _check_unique_ids(self):
        # Unset entries all carry tomo_id=0; they are not saved, so they must
        # not trigger a false collision.
        tomo_id = self.tomo_id[self.get_is_set()]
        uniq,count = _np.unique(tomo_id,return_counts=True)
        if _np.any(count > 1):
            raise ValueError('Repeated tomo_id in the tomograms: '
                             + ','.join(str(u) for u in uniq[count > 1]))

    @staticmethod
    def _check_filename(filename):
        if not _is_ext(filename,'tomostxt'):
            raise ValueError( 'Wrong file extension, do you mean ' + _force_ext(filename,'tomostxt') + '?')
    
    #def __repr__(self):
    #    return "Tomograms"
    
    def _alloc(self,n_tomos,n_projs):
        self.tomo_id    = _np.zeros( n_tomos   ,dtype=_np.uint32 )
        self.tomo_size  = _np.zeros((n_tomos,3),dtype=_np.uint32 )
        self.tomo_position = _np.zeros((n_tomos,3),dtype=_np.float32) # in Angstroms
        self.stack_file = []
        self.stack_size = _np.zeros((n_tomos,3),dtype=_np.uint32 )
        self.num_proj   = _np.zeros( n_tomos   ,dtype=_np.uint32 )
        self.pix_size   = _np.zeros( n_tomos   ,dtype=_np.float32)
        self.proj_eZYZ  = _np.zeros((n_tomos,n_projs,3),dtype=_np.float32)
        self.proj_shift = _np.zeros((n_tomos,n_projs,2),dtype=_np.float32)
        self.proj_wgt   = _np.zeros((n_tomos,n_projs)  ,dtype=_np.float32)
        self.proj_scale = _np.ones ((n_tomos,n_projs)  ,dtype=_np.float32)
        self.voltage    = 300 *_np.ones( n_tomos,dtype=_np.float32)
        self.sph_aber   = 2.7 *_np.ones( n_tomos,dtype=_np.float32)
        self.amp_cont   = 0.07*_np.ones( n_tomos,dtype=_np.float32)
        self.handedness = (-1.0)*_np.ones( n_tomos,dtype=_np.float32)
        self.slab_plane     = _np.zeros((n_tomos,3),dtype=_np.float32) # dz/dx, dz/dy, z0 (Angstroms)
        self.slab_thickness = _np.zeros( n_tomos   ,dtype=_np.float32) # Angstroms
        
        # Defocus
        self.def_U    = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # U (angstroms)
        self.def_V    = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # V (angstroms)
        self.def_ang  = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # angles (sexagesimal)
        self.def_phas = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # phase shift (radians)
        self.def_Bfct = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # Bfactor
        self.def_ExFl = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # Exposure filter
        self.def_mres = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # Max. resolution (angstroms)
        self.def_scor = _np.zeros((n_tomos,n_projs),dtype=_np.float32) # score
        
        # Doses
        self.doses = _np.zeros((n_tomos,n_projs),dtype=_np.float32)
        
        # Nominal tilt angles (sorting reasons)
        self.nominal_tilt_angles = _np.zeros((n_tomos,n_projs),dtype=_np.float32)
        
        # CTF Scale Factor (for relion)
        self.ctf_scale_factor = _np.zeros((n_tomos,n_projs),dtype=_np.float32)
        
        for i in range(n_tomos):
            self.stack_file.append('')

    @staticmethod
    def _resolve_stack_path(stack_file,base_dir):
        # If stack_file is a relative path that cannot be found from the current
        # working directory, try to resolve it relative to base_dir (the location
        # of the tomostxt file). Absolute paths are left untouched.
        if _os.path.isabs(stack_file) or _os.path.exists(stack_file):
            return stack_file
        candidate = _os.path.join(base_dir,stack_file)
        if _os.path.exists(candidate):
            return candidate
        return stack_file

    def _load(self,filename):
        Tomograms._check_filename(filename)

        base_dir = _os.path.dirname(filename) or '.'

        fp = open(filename,"rb")
        header  = _prsr.parse_args(fp)
        n_tomos = int(header['num_tomos'])
        n_projs = int(header['num_projs'])
        self._alloc(n_tomos,n_projs)
        for i in range(n_tomos):
            args = _prsr.parse_args(fp)
            self.tomo_id[i]      = _np.uint32(args['tomo_id'])
            self.tomo_size[i,:]  = _np.fromstring(args['tomo_size'],_np.uint32,sep=',')
            if 'tomo_pos' in args:
                self.tomo_position[i,:] = _np.fromstring(args['tomo_pos'],_np.float32,sep=',')
            self.stack_file[i]   = Tomograms._resolve_stack_path(args['stack_file'],base_dir)
            self.stack_size[i,:] = _np.fromstring(args['stack_size'],_np.uint32,sep=',')
            self.pix_size[i]     = _np.float32(args['pix_size'])
            self.voltage[i]      = _np.float32(args['kv'])
            self.sph_aber[i]     = _np.float32(args['cs'])
            self.amp_cont[i]     = _np.float32(args['ac'])
            self.handedness[i]   = _np.float32(args.get('handedness',self.handedness[i]))
            if 'slab_plane' in args:
                self.slab_plane[i,:] = _np.fromstring(args['slab_plane'],_np.float32,sep=',')
            self.slab_thickness[i] = _np.float32(args.get('slab_thickness',0))
            self.num_proj[i]     = _np.uint32(args['num_proj'])

            P = self.num_proj[i]
            for p in range(P):
                buffer = _np.fromstring(_prsr.read_line(fp),dtype=_np.float32,sep=' ')
                self.proj_eZYZ [i,p,:] = buffer[0:3]
                self.proj_shift[i,p,:] = buffer[3:5]
                self.proj_wgt  [i,p]   = buffer[5]
                self.def_U     [i,p]   = buffer[6]
                self.def_V     [i,p]   = buffer[7]
                self.def_ang   [i,p]   = buffer[8]
                self.def_phas  [i,p]   = buffer[9]
                self.def_Bfct  [i,p]   = buffer[10]
                self.def_ExFl  [i,p]   = buffer[11]
                self.def_mres  [i,p]   = buffer[12]
                self.def_scor  [i,p]   = buffer[13]
                if len(buffer) > 14:
                    self.doses[i,p]    = buffer[14]
                if len(buffer) > 15:
                    self.nominal_tilt_angles[i,p] = buffer[15]
                if len(buffer) > 16:
                    self.ctf_scale_factor[i,p] = buffer[16]
                if len(buffer) > 17:
                    self.proj_scale[i,p] = buffer[17]

        self._check_unique_ids()

    def save(self, filename):
        """Save to a ``.tomostxt`` file.

        Parameters
        ----------
        filename : str
            Output path; must have a ``.tomostxt`` extension.

        Notes
        -----
        Unset entries (see :meth:`get_is_set`) are skipped, so a preallocated
        object can be over-dimensioned and only partially filled.

        Raises
        ------
        ValueError
            If ``tomo_id`` is not unique: the IDs are the key particles are
            matched against, so duplicates cannot be resolved.
        """
        Tomograms._check_filename(filename)
        self._check_unique_ids()

        idx_set = _np.nonzero(self.get_is_set())[0]
        n_skip  = self.n_tomos - idx_set.size
        if n_skip > 0:
            print('[Tomograms.save] %d unset entries skipped (%d saved).'%(n_skip,idx_set.size))

        fp=open(filename,'w')
        _prsr.write(fp,'num_tomos',str(idx_set.size))
        _prsr.write(fp,'num_projs',str(self.n_projs))
        for n,i in enumerate(idx_set):
            fp.write('## Tomogram/Stack '+str(n+1)+'\n')
            _prsr.write(fp,'tomo_id'   , str(self.tomo_id[i]))
            _prsr.write(fp,'tomo_size' , '%d,%d,%d'%(self.tomo_size[i,0],self.tomo_size[i,1],self.tomo_size[i,2]))
            _prsr.write(fp,'tomo_pos'  , '%f,%f,%f'%(self.tomo_position[i,0],self.tomo_position[i,1],self.tomo_position[i,2]))
            _prsr.write(fp,'stack_file', str(self.stack_file[i] ))
            _prsr.write(fp,'stack_size','%d,%d,%d'%(self.stack_size[i,0],self.stack_size[i,1],self.stack_size[i,2]))
            _prsr.write(fp,'pix_size'  , str(self.pix_size[i]))
            _prsr.write(fp,'kv'        , str(self.voltage[i]))
            _prsr.write(fp,'cs'        , str(self.sph_aber[i]))
            _prsr.write(fp,'ac'        , str(self.amp_cont[i]))
            _prsr.write(fp,'handedness', str(self.handedness[i]))
            _prsr.write(fp,'slab_plane', '%f,%f,%f'%(self.slab_plane[i,0],self.slab_plane[i,1],self.slab_plane[i,2]))
            _prsr.write(fp,'slab_thickness', '%f'%self.slab_thickness[i])
            _prsr.write(fp,'num_proj'  , str(self.num_proj[i]))
            
            fp.write('#euler.Z  euler.Y  euler.Z  shift.X  shift.Y    weight')
            fp.write('  Defocus.U  Defocus.V  Def.ang  PhShift')
            fp.write('  BFactor  ExpFilt')
            fp.write(' Res.angs FitScore')
            fp.write('  Dose  NomTilt  CtfScale  Mag\n')
            
            P = self.num_proj[i]
            eu = tilt_eZYZ(self.proj_eZYZ[i,:P])
            for p in range(P):
                fp.write('%8.8f %8.8f %8.8f ' % (eu[p,0],eu[p,1],eu[p,2]))
                fp.write('%8.8f %8.8f '       % (self.proj_shift[i,p,0],self.proj_shift[i,p,1]))
                fp.write('%8.8f '             % (self.proj_wgt[i,p]))
                fp.write('%8.8f %8.8f '       % (self.def_U   [i,p],self.def_V   [i,p]))             # Defocus.U    Defocus.V
                fp.write('%8.8f %8.8f '       % (self.def_ang [i,p],self.def_phas[i,p]))             # Def.ang      Def.ph_shft
                fp.write('%8.8f %8.8f '       % (self.def_Bfct[i,p],self.def_ExFl[i,p]))             # Def.BFactor  Def.ExpFilt
                fp.write('%8.8f %8.8f '       % (self.def_mres[i,p],self.def_scor[i,p]))             # Def.max_res  Def.score
                fp.write('%8.8f %8.8f '       % (self.doses[i,p]   ,self.nominal_tilt_angles[i,p]))  # Dose         NominalTiltAngle
                fp.write('%8.8f '             % (self.ctf_scale_factor[i,p]))                        # CTF Scale Factor
                fp.write('%8.8f '             % (self.proj_scale[i,p]))                              # Magnification
                fp.write('\n')
        fp.close()

    # Fields copied verbatim, grouped by shape:
    _FIELDS_TOMO   = ('tomo_id','num_proj','pix_size','voltage','sph_aber',
                            'amp_cont','handedness','slab_thickness')
    _FIELDS_TOMO_3 = ('tomo_size','tomo_position','stack_size','slab_plane')
    _FIELDS_PROJ_N = ('proj_eZYZ','proj_shift')
    _FIELDS_PROJ_1 = ('proj_wgt','def_U','def_V','def_ang','def_phas','def_Bfct',
                            'def_ExFl','def_mres','def_scor','doses',
                            'nominal_tilt_angles','ctf_scale_factor','proj_scale')

    @staticmethod
    def merge_tomos(tomos_list, absolute_paths=False) -> Tomograms:
        """Merge several tomogram sets into a new one.

        The per-projection arrays of the inputs are padded to the largest
        ``num_proj`` found, and the tomograms are stored in the order given.
        The ``tomo_id`` values are preserved, so the particles of each input
        remain valid; this requires the IDs to be unique across all inputs.

        Parameters
        ----------
        tomos_list : sequence of Tomograms or str
            Tomogram sets to merge, either already loaded or as paths to
            ``.tomostxt`` files.  The two forms can be mixed.
        absolute_paths : bool
            If True, store ``stack_file`` as absolute paths.  By default the
            paths are kept as they are resolved (relative when the input was
            relative), which keeps the merged file portable as long as it is
            saved next to the inputs.

        Returns
        -------
        Tomograms
            A new object holding all the input tomograms.

        Raises
        ------
        ValueError
            If a ``tomo_id`` appears in more than one input (renumber the
            tomograms and their particles before merging), or if a
            ``stack_file`` cannot be found.

        Examples
        --------
        >>> tomos = susan.data.Tomograms.merge_tomos(['setA.tomostxt',
        ...                                           'setB.tomostxt'])
        >>> tomos.save('merged.tomostxt')
        """
        if isinstance(tomos_list,(str,Tomograms)):
            tomos_list = [tomos_list]

        tomos_in = []
        for entry in tomos_list:
            if isinstance(entry,str):
                tomos_in.append(Tomograms(entry))
            elif isinstance(entry,Tomograms):
                tomos_in.append(entry)
            else:
                raise ValueError('Invalid input: expected a Tomograms object or '
                                 'the path to a .tomostxt file, got '+type(entry).__name__)

        if len(tomos_in) == 0:
            raise ValueError('Empty list of tomograms')

        # Unset entries are ignored: they hold no data and would all collide
        # on tomo_id=0.
        idx_set = [ _np.nonzero(t.get_is_set())[0] for t in tomos_in ]

        # Colliding tomo_ids cannot be resolved here: the particles refer to
        # them, and they are not available at this point.
        all_ids = _np.concatenate( [t.tomo_id[ix] for t,ix in zip(tomos_in,idx_set)] )
        uniq,count = _np.unique(all_ids,return_counts=True)
        if (count>1).any():
            raise ValueError('Repeated tomo_id across the input tomograms: '
                             + str(uniq[count>1])
                             + '. Renumber them (and their particles) before merging.')

        # All the stacks must exist: a merged set pointing to a missing stack
        # only fails much later, inside the GPU modules.
        missing = []
        for t,ix in zip(tomos_in,idx_set):
            for i in ix:
                if not _os.path.exists(t.stack_file[i]):
                    missing.append(t.stack_file[i])
        if len(missing) > 0:
            raise ValueError('Stack file(s) not found: ' + ', '.join(missing))

        n_tomos = sum( ix.size    for ix in idx_set )
        n_projs = max( t.n_projs for t in tomos_in )
        tomos_out = Tomograms(n_tomo=n_tomos,n_proj=n_projs)

        k = 0
        for t,ix in zip(tomos_in,idx_set):
            for i in ix:
                P = int(t.num_proj[i])
                for f in Tomograms._FIELDS_TOMO:
                    getattr(tomos_out,f)[k] = getattr(t,f)[i]
                for f in Tomograms._FIELDS_TOMO_3:
                    getattr(tomos_out,f)[k,:] = getattr(t,f)[i,:]
                for f in Tomograms._FIELDS_PROJ_N:
                    getattr(tomos_out,f)[k,:P,:] = getattr(t,f)[i,:P,:]
                for f in Tomograms._FIELDS_PROJ_1:
                    getattr(tomos_out,f)[k,:P] = getattr(t,f)[i,:P]
                if absolute_paths:
                    tomos_out.stack_file[k] = _os.path.abspath(t.stack_file[i])
                else:
                    tomos_out.stack_file[k] = t.stack_file[i]
                k += 1

        print('[Tomograms.merge_tomos] %d tomograms merged (%d projections max).'%(n_tomos,n_projs))
        print('  Remember to merge the corresponding particles '
              '(Particles.append_ptcls) and to update them with '
              'update_tomo_cix(tomos) before saving.')

        return tomos_out

    def remove_tomograms(self, tid_list):
        """Remove tomograms by ``tomo_id``, in-place.

        The entries matching *tid_list* are dropped from every field.  The
        projection dimension (:attr:`n_projs`) is left untouched, even if the
        widest tomogram was removed.  Unset entries (see :meth:`get_is_set`)
        are never matched, so removing ``0`` does not discard the free slots.

        Parameters
        ----------
        tid_list : int or array_like of uint32
            Tomogram ID, or any sequence of IDs (list, tuple, ndarray).  IDs
            that are not present are reported and ignored.

        Examples
        --------
        >>> tomos.remove_tomograms([3,7])
        >>> tomos.remove_tomograms(12)
        """
        tids = _np.unique(_np.asarray(tid_list,dtype=_np.uint32).reshape(-1))
        if tids.size == 0:
            return

        is_set  = self.get_is_set()
        present = _np.isin(tids,self.tomo_id[is_set])
        if not present.all():
            print('[Tomograms.remove_tomograms] tomo_id not found (ignored): '
                  + ','.join(str(t) for t in tids[~present]))
        if not present.any():
            return

        keep = ~( _np.isin(self.tomo_id,tids[present]) & is_set )
        for f in Tomograms._FIELDS_TOMO + Tomograms._FIELDS_TOMO_3 \
               + Tomograms._FIELDS_PROJ_N + Tomograms._FIELDS_PROJ_1:
            setattr(self,f,getattr(self,f)[keep])
        self.stack_file = [ s for s,k in zip(self.stack_file,keep) if k ]

        print('[Tomograms.remove_tomograms] %d tomograms removed, %d remaining.'
              %(int((~keep).sum()),self.n_tomos))

    def add_empty_tomogram_entries(self, num_entries, n_proj=0):
        """Reserve *num_entries* new (unset) tomogram slots, in-place.

        The new entries are appended at the end and carry the same defaults as
        a freshly allocated object (300 kV, Cs 2.7 mm, 7% amplitude contrast,
        handedness -1) with an empty ``stack_file``, so they are reported as
        unset by :meth:`get_is_set` and skipped by :meth:`save` until they are
        populated (see :meth:`set_stack` and :attr:`next_free_idx`).

        Parameters
        ----------
        num_entries : int
            Number of slots to add.
        n_proj : int, optional
            Minimum number of projections the buffers must hold.  If larger
            than the current :attr:`n_projs`, all the per-projection arrays are
            padded with zeros to that width; the existing data is preserved.

        Examples
        --------
        >>> tomos.add_empty_tomogram_entries(4,n_proj=61)
        >>> tomos.set_stack(tomos.next_free_idx,'tomo_008.ali')
        """
        num_entries = int(num_entries)
        if num_entries < 0:
            raise ValueError('num_entries must be positive')

        n_projs_new = max(self.n_projs,int(n_proj))
        if n_projs_new > self.n_projs:
            pad = n_projs_new - self.n_projs
            for f in Tomograms._FIELDS_PROJ_N:
                arr = getattr(self,f)
                setattr(self,f,_np.pad(arr,((0,0),(0,pad),(0,0))))
            for f in Tomograms._FIELDS_PROJ_1:
                setattr(self,f,_np.pad(getattr(self,f),((0,0),(0,pad))))
            self.proj_scale[:,-pad:] = 1

        if num_entries == 0:
            return

        # The defaults live in _alloc: build the new entries there and append.
        blank = Tomograms(n_tomo=num_entries,n_proj=n_projs_new)
        for f in Tomograms._FIELDS_TOMO + Tomograms._FIELDS_TOMO_3 \
               + Tomograms._FIELDS_PROJ_N + Tomograms._FIELDS_PROJ_1:
            setattr(self,f,_np.concatenate((getattr(self,f),getattr(blank,f)),axis=0))
        self.stack_file = self.stack_file + blank.stack_file

    def add_tomogram(self, tomo_id, stack, tomo_size, tlt=None, xf=None, xtilt=None, defocus=None,
                     warp_xml=None, pix_size=None, xf_apix=None, tilt_arr=None) -> int:
        """Fill the next free entry (growing the storage if needed) and return its index.

        Runs, in this order: :meth:`set_stack`; ``pix_size`` over the header
        (with a warning if they differ); ``tomo_id`` and ``tomo_size``; the
        geometry, :meth:`set_warp_xml` or :meth:`set_angles`; then
        :meth:`set_defocus` (after the geometry, which resets
        :attr:`proj_wgt`). If any step fails the entry is left blank (unset).

        Parameters
        ----------
        tomo_id : int
            Must not be in use by another entry.
        stack : str
            Tilt-series stack (MRC).
        tomo_size : array_like of 3 int
            Tomogram size (X, Y, Z) in pixels of the stack.
        tlt, xf, xtilt : str, optional
            IMOD files for :meth:`set_angles` (``tlt`` or ``tilt_arr`` is
            needed for the others).
        defocus : str, optional
            File for :meth:`set_defocus`.
        warp_xml : str, optional
            Warp TiltSeries XML for :meth:`set_warp_xml` (default arguments);
            excludes ``tlt``, ``xf``, ``xtilt`` and ``defocus``.
        pix_size : float, optional
            Stack pixel size in Ångströms, when the header is wrong.
        xf_apix : float, optional
            Pixel size of the .xf shifts, when it differs from the stack.
        tilt_arr : array_like, optional
            Tilt angles in degrees, one per projection of the stack, in place
            of ``tlt``.

        Returns
        -------
        int
            Index of the new entry.
        """
        if tlt is not None and tilt_arr is not None:
            raise ValueError('tlt and tilt_arr are exclusive')
        if tilt_arr is not None:
            tlt = _np.asarray(tilt_arr,_np.float64)
        if warp_xml is not None and any(v is not None for v in (tlt,xf,xtilt,defocus)):
            raise ValueError('warp_xml excludes tlt, tilt_arr, xf, xtilt and defocus')
        if tlt is None and (xf is not None or xtilt is not None):
            raise ValueError('xf and xtilt need tlt or tilt_arr')
        if _np.any(self.tomo_id[self.get_is_set()] == tomo_id):
            raise ValueError('tomo_id %d is already in use' % tomo_id)
        K = int(_mrc_info(stack)[0][2])
        idx = self.get_next_free_idx()
        if idx < 0:
            idx = self.n_tomos
            self.add_empty_tomogram_entries(1,n_proj=K)
        else:
            self.add_empty_tomogram_entries(0,n_proj=K)
        try:
            self.set_stack(idx,stack)
            if pix_size is not None:
                if not _np.isclose(pix_size,self.pix_size[idx],rtol=_APIX_RTOL):
                    _warnings.warn('%s: header pixel size %.4f A replaced by %.4f A' % (stack,self.pix_size[idx],pix_size),stacklevel=2)
                self.pix_size[idx] = pix_size
            self.tomo_id  [idx]   = tomo_id
            self.tomo_size[idx,:] = _np.asarray(tomo_size,_np.uint32).reshape(3)
            if warp_xml is not None:
                self.set_warp_xml(idx,warp_xml)
            elif tlt is not None:
                self.set_angles(idx,tlt,xf,xf_apix,xtilt)
            if defocus is not None:
                self.set_defocus(idx,defocus)
        except Exception:
            blank = Tomograms(n_tomo=1,n_proj=self.n_projs)
            for f in Tomograms._FIELDS_TOMO + Tomograms._FIELDS_TOMO_3 \
                   + Tomograms._FIELDS_PROJ_N + Tomograms._FIELDS_PROJ_1:
                getattr(self,f)[idx] = getattr(blank,f)[0]
            self.stack_file[idx] = ''
            raise
        return idx

    @staticmethod
    def _rewrite_paths(tomo_file, out_file, absolute):
        Tomograms._check_filename(tomo_file)
        if out_file is None:
            out_file = tomo_file
        Tomograms._check_filename(out_file)

        tomos   = Tomograms(tomo_file)
        base    = _os.path.abspath(_os.path.dirname(out_file) or '.')
        idx_set = _np.nonzero(tomos.get_is_set())[0]

        missing = []
        for i in idx_set:
            stack = tomos.stack_file[i]
            if not _os.path.exists(stack):
                missing.append(stack)
            stack = _os.path.abspath(stack)
            tomos.stack_file[i] = stack if absolute else _os.path.relpath(stack,base)
        if len(missing) > 0:
            print('[Tomograms] warning, stack file(s) not found: ' + ', '.join(missing))

        tomos.save(out_file)
        return tomos

    @staticmethod
    def relativize_paths(tomo_file, out_file=None) -> Tomograms:
        """Rewrite the ``stack_file`` entries of a ``.tomostxt`` as relative paths.

        The paths are made relative to the directory of the *saved* file, which
        is what :meth:`_load` falls back to when a stack cannot be found from
        the current working directory.  The tomostxt and its stacks can then be
        moved together to another machine.

        Parameters
        ----------
        tomo_file : str
            Path to the ``.tomostxt`` file to rewrite.
        out_file : str, optional
            Where to save the result.  Defaults to *tomo_file* (in-place).

        Returns
        -------
        Tomograms
            The rewritten object, already saved.

        Notes
        -----
        Missing stacks are reported but do not stop the rewrite: the operation
        is purely textual.
        """
        return Tomograms._rewrite_paths(tomo_file,out_file,absolute=False)

    @staticmethod
    def absolutize_paths(tomo_file, out_file=None) -> Tomograms:
        """Rewrite the ``stack_file`` entries of a ``.tomostxt`` as absolute paths.

        Useful when the tomostxt is going to be used from a different working
        directory than the one it was created in.

        Parameters
        ----------
        tomo_file : str
            Path to the ``.tomostxt`` file to rewrite.
        out_file : str, optional
            Where to save the result.  Defaults to *tomo_file* (in-place).

        Returns
        -------
        Tomograms
            The rewritten object, already saved.

        Notes
        -----
        Missing stacks are reported but do not stop the rewrite: the operation
        is purely textual.
        """
        return Tomograms._rewrite_paths(tomo_file,out_file,absolute=True)

    def to_tomo(self, cix, pt):
        """Specimen-space positions (Å, ``(..., 3)``) to the frame of tomogram ``cix``."""
        return _np.asarray(pt) - self.tomo_position[cix]

    def project(self, cix, pt, k, shift=True):
        """Project tomogram-frame positions (Å, ``(M, 3)``) onto projection ``k``.

        Returns ``(M, 3)`` in the stack frame (Å, from the stack centre): ``R pt``
        with x, y scaled by ``proj_scale``, plus ``proj_shift`` when ``shift``.
        Column 2 is the depth (not scaled).
        """
        R = _euZYZ_to_rotm(self.proj_eZYZ[cix,k],degrees=True)
        out = _np.asarray(pt) @ R.T
        out[...,:2] *= self.proj_scale[cix,k]
        if shift:
            out[...,:2] += self.proj_shift[cix,k]
        return out

    def set_stack(self, idx, stk_name):
        """Populate tomogram entry from a tilt-series stack file.

        Reads the MRC header to fill ``stack_file``, ``stack_size``,
        ``pix_size``, and ``num_proj``.  Projection weights are set to 1
        for all valid projections and 0 for the rest.

        Parameters
        ----------
        idx : int
            Tomogram index to update.
        stk_name : str
            Path to the MRC tilt-series stack.
        """
        stk_dims,apix,_ = _mrc_info(stk_name)
        P = stk_dims[2]
        self.stack_file[idx]   = stk_name
        self.stack_size[idx,:] = stk_dims
        self.pix_size[idx]     = apix[:2].mean()
        self.num_proj[idx]     = P
        self.proj_wgt[idx,:]   = 0
        self.proj_wgt[idx,:P]  = 1
    
    def set_angles(self, idx, tlt_filename, xf_filename=None, xf_apix=None, xtilt_filename=None):
        """Set per-projection tilt angles and optional IMOD alignment transforms.

        If only ``tlt_filename`` is provided, tilt angles are set directly
        as the Y Euler angle (ZYZ convention) with no in-plane shifts.
        If ``xf_filename`` is also provided, the IMOD .xf affine transforms
        are combined with the tilt angles to produce full ZYZ orientations,
        X/Y shifts in Ångströms and the magnification (``proj_scale``); a
        stretch or skew in the .xf becomes part of the 3D rotation. This is
        exact for a similarity .xf; for a stretch or skew it matches IMOD in
        the central plane only (IMOD applies it as a 2D affine at all depths).

        Parameters
        ----------
        idx : int
            Tomogram index to update.
        tlt_filename : str or array_like
            Path to a IMOD .tlt file with one tilt angle per line (degrees),
            or the angles, one per projection.
        xf_filename : str, optional
            Path to a IMOD .xf alignment transform file.
        xf_apix : float, optional
            Pixel size to use when converting .xf shifts to Ångströms.
            Defaults to ``pix_size[idx]`` if not given.
        xtilt_filename : str, optional
            Path to a IMOD .xtilt file (one x-axis tilt per view, degrees, as
            ``tilt -XTILTFILE``), applied before the tilt: ``Ry(tilt) Rx(xtilt)``.
        """
        self.proj_eZYZ [idx,:,:] = 0
        self.proj_shift[idx,:,:] = 0
        self.proj_wgt  [idx,:, ] = 0
        self.proj_scale[idx,:, ] = 1

        K   = int(self.num_proj[idx])
        if isinstance(tlt_filename,str):
            tlt = _np.atleast_1d(_tlt.read(tlt_filename))
        else:
            tlt = _np.asarray(tlt_filename,_np.float64).ravel()
            if tlt.size != K:
                raise ValueError('%d tilt angles for %d projections' % (tlt.size,K))
        self.nominal_tilt_angles[idx, :K] = tlt[:K]
        if (xf_filename is None and xtilt_filename is None):
            self.proj_eZYZ[idx, :K, 1] = tlt[:K]
            self.proj_wgt [idx, :K,  ] = 1
            return
        xtl = _np.zeros(K) if xtilt_filename is None else _np.atleast_1d(_tlt.read(xtilt_filename))
        if xf_filename is None:
            xf = _np.tile(_np.array([[1.0,0.0,0.0],[0.0,1.0,0.0]]),(K,1,1))
        else:
            xf = _xf.read(xf_filename).reshape(-1,2,3)
        apix = self.pix_size[idx] if xf_apix is None else xf_apix
        self._set_xf(idx, tlt, xf[:K,:,:2], xf[:K,:,2], xtl, apix)

    def _set_xf(self, idx, tlt, A, d, xtl, apix):
        """Per-projection geometry from IMOD .xf blocks ``A`` (K,2,2), ``d`` (K,2) in pixels of size ``apix``."""
        for i in range(len(tlt)):
            rot,vec,scl = _xf_geometry(A[i],d[i],tlt[i],xtl[i])
            euler = _np.zeros(3, _np.float32)
            _rotm_euZYZ(euler, rot)
            self.proj_eZYZ [idx, i, :] = tilt_eZYZ(euler * 180.0 / _np.pi)
            self.proj_shift[idx, i, :] = vec*apix
            self.proj_scale[idx, i   ] = scl
            self.proj_wgt  [idx, i,  ] = 1

    def set_warp_xml(self, idx, xml_file, use_grid=True, parse_dose_bfactor=False):
        """Set geometry, CTF, doses and specimen plane from a Warp TiltSeries XML.

        The stack (:meth:`set_stack`) must hold the XML tilts in the XML order;
        ``pix_size`` is the stack pixel size (the XML is in Ångströms and µm,
        so any binning works). The tilt axis (``AxisAngle``) and the offsets
        (``AxisOffsetX/Y``) become an IMOD .xf on the raw stack and go through
        :meth:`set_angles`' conversion. With ``use_grid``, ``GridMovementX/Y``
        is fitted per tilt by a similarity (rotation, isotropic scale, shift:
        what the per-projection geometry carries exactly) and composed into the
        .xf. The rest is not carried; an anisotropic stretch, as a tilt change,
        made TS15001 worse. Defocus per tilt from ``GridCTF*``
        (µm, U/V = defocus ± delta/2), phase shift from units of π to radians,
        voltage, Cs and amplitude contrast from ``CTF``, ``Dose`` to
        :attr:`doses`, ``UseTilt`` to :attr:`proj_wgt`, ``PlaneNormal`` to
        :attr:`slab_plane` (z0 = 0; on TS15001 the sign matches the depth of the
        content, the slope 0.133 against 0.178 from the data). With
        ``parse_dose_bfactor``, :attr:`def_Bfct` gets Warp's dose weighting,
        B = -4 Å² per e⁻/Å² of ``Dose`` plus ``GridDoseBfacs`` (per tilt, when
        refined), as Bfct = -B relative to its minimum over the used tilts (a
        damping of the data, compensated; a common part would only sharpen).
        Not read: ``GridAngle*``,
        ``GridVolumeWarp*``, ``GridDoseWeights``, ``MagnificationCorrection``.

        Returns
        -------
        dict or None
            With ``use_grid``: ``grid_rms`` and ``grid_resid`` (K,), the rms of
            the grid shifts and of what the similarity fit leaves, in Ångströms.
        """
        root = _ET.parse(xml_file).getroot()
        vec = lambda tag: _np.array(root.find(tag).text.split(),_np.float64)
        tlt = vec('Angles')
        K = len(tlt)
        if K != int(self.num_proj[idx]):
            raise ValueError('%d tilts in %s, %d projections in the stack' % (K,xml_file,self.num_proj[idx]))
        if root.get('AreAnglesInverted','False').lower() == 'true':
            raise NotImplementedError('AreAnglesInverted=True is not validated')
        apix = float(self.pix_size[idx])
        self.proj_eZYZ [idx,:,:] = 0
        self.proj_shift[idx,:,:] = 0
        self.proj_wgt  [idx,:, ] = 0
        self.proj_scale[idx,:, ] = 1
        self.nominal_tilt_angles[idx,:K] = tlt

        phi = _np.radians(-vec('AxisAngle'))
        c,s = _np.cos(phi),_np.sin(phi)
        A = _np.stack([_np.stack([c,-s],-1),_np.stack([s,c],-1)],-2)
        d = -_np.einsum('nij,nj->ni',A,_np.stack([vec('AxisOffsetX'),vec('AxisOffsetY')],-1)/apix)
        info = None
        gx,gy = _warp_grid(root,'GridMovementX'),_warp_grid(root,'GridMovementY')
        if use_grid and gx is not None and gx.shape[0] == K:
            M,t,res,tot = _warp_grid_similarity(gx,gy,self.stack_size[idx,0],self.stack_size[idx,1],apix)
            d = d + _WARP_GRID_SIGN*_np.einsum('nij,nj->ni',A,t)
            A = _np.einsum('nij,njk->nik',A,_np.eye(2) + _WARP_GRID_SIGN*M)
            info = dict(grid_rms=tot*apix,grid_resid=res*apix)
        self._set_xf(idx,tlt,A,d,_np.zeros(K),apix)
        use = _np.array([u.lower() == 'true' for u in root.find('UseTilt').text.split()])
        self.proj_wgt[idx,:K] *= use

        ctf = {p.get('Name'): p.get('Value') for p in root.find('CTF')}
        def per_tilt(tag,key):
            g = _warp_grid(root,tag)
            if g is not None and g.shape[0] == K:
                return g.reshape(K,-1).mean(1)
            return _np.full(K,float(ctf[key]))
        dfc,ddf = per_tilt('GridCTF','Defocus'),per_tilt('GridCTFDefocusDelta','DefocusDelta')
        self.def_U   [idx,:K] = 1e4*(dfc + 0.5*ddf)
        self.def_V   [idx,:K] = 1e4*(dfc - 0.5*ddf)
        self.def_ang [idx,:K] = per_tilt('GridCTFDefocusAngle','DefocusAngle')
        self.def_phas[idx,:K] = _np.pi*per_tilt('GridCTFPhase','PhaseShift')
        self.voltage [idx] = float(ctf['Voltage'])
        self.sph_aber[idx] = float(ctf['Cs'])
        self.amp_cont[idx] = float(ctf['Amplitude'])
        self.doses   [idx,:K] = vec('Dose')
        if parse_dose_bfactor:
            gb = _warp_grid(root,'GridDoseBfacs')
            gb = gb.reshape(K,-1).mean(1) if gb is not None and gb.shape[0] == K else 0.0
            B = _WARP_DOSE_B*self.doses[idx,:K] - gb
            self.def_Bfct[idx,:K] = B - B[use].min()

        n = _np.array(root.get('PlaneNormal').split(','),_np.float64)
        self.slab_plane[idx,:] = (_WARP_PLANE_SIGN*-n[0]/n[2],_WARP_PLANE_SIGN*-n[1]/n[2],0.0)
        return info

    def set_defocus(self, idx, def_file, skip_max_res=True):
        """Load CTF defocus parameters from file into a tomogram entry.

        Supports two file formats:

        * ``.defocus`` — IMOD CTFPlotter output (versions 2 and 3).
          Version 2 stores one isotropic defocus per projection; version 3
          stores astigmatic defocus (def_U, def_V, def_ang).
        * ``.txt`` — SUSAN per-projection text format with eight columns:
          def_U, def_V, def_ang, def_phas, def_Bfct, def_ExFl, def_mres, def_scor.

        Projections the CTF estimator flagged as empty (blank frames, written
        out with ``def_U == def_V == 0``) have their projection weight zeroed
        so they are excluded from downstream alignment and reconstruction.

        Parameters
        ----------
        idx : int
            Tomogram index to update.
        def_file : str
            Path to the defocus file (``.defocus`` or ``.txt``).
        skip_max_res : bool, optional
            If True (default), zero out ``def_mres`` after loading so the
            stored maximum-resolution limit is ignored during processing.
        """
        if( _is_ext(def_file,'defocus') ):
            line = _np.loadtxt(def_file,dtype=_np.float32,comments='#',max_rows=1)
            version = int(line[-1])
            if version == 2:
                self.def_U  [idx,0] = 10*line[4]
                self.def_V  [idx,0] = 10*line[4]
                self.def_ang[idx,0] = 0
                data = _np.loadtxt(def_file,dtype=_np.float32,comments='#',skiprows=1)
                n = data.shape[0]
                self.def_U  [idx,1:n+1] = 10*data[:,4]
                self.def_V  [idx,1:n+1] = 10*data[:,4]
                self.def_ang[idx,1:n+1] = 0
            elif version == 3:
                data = _np.loadtxt(def_file,dtype=_np.float32,comments='#',skiprows=1)
                n = data.shape[0]
                self.def_U  [idx,:n] = 10*data[:,4]
                self.def_V  [idx,:n] = 10*data[:,5]
                self.def_ang[idx,:n] = data[:,6]
            else:
                raise NameError('Invalid DEFOCUS format')
        elif _is_ext(def_file,'txt'):
            P = self.num_proj[idx]
            buffer = _np.loadtxt(def_file,dtype=_np.float32,comments='#',ndmin=2,max_rows=P)
            self.def_U     [idx,:P]   = buffer[:,0]
            self.def_V     [idx,:P]   = buffer[:,1]
            self.def_ang   [idx,:P]   = buffer[:,2]
            self.def_phas  [idx,:P]   = buffer[:,3]
            self.def_Bfct  [idx,:P]   = buffer[:,4]
            self.def_ExFl  [idx,:P]   = buffer[:,5]
            self.def_mres  [idx,:P]   = buffer[:,6]
            self.def_scor  [idx,:P]   = buffer[:,7]
            # Optional ninth column: the initial per-projection weight from the
            # Thon ring modulation depth (CtfEstimator.est_initial_snr).  It is
            # proportional to the SSNR of the projection, which is how prj_w
            # enters the reconstruction.  Files written before this column
            # existed simply keep the current proj_wgt.
            if buffer.shape[1] > 8:
                self.proj_wgt[idx,:P] = buffer[:,8]
            # Disable empty projections: the CTF estimator zeroes def_U/def_V
            # (and def_ang, max_res, score) for blank frames in the stack, see
            # mark_empty_projections in src/ctf_linearizer.h.  Mirror that here
            # by zeroing their projection weight so they are excluded from
            # alignment and reconstruction (update_defocus copies proj_wgt into
            # the per-particle prj_w, which the C++/CUDA kernels mask on).
            empty = _np.where((buffer[:,0] == 0) & (buffer[:,1] == 0))[0]
            self.proj_wgt[idx,empty] = 0
            if skip_max_res:
                self.def_mres[idx,:P] = 0
        else:
            raise NameError('Invalid filename')

    def export_imod(self, suffix='_uptd', save_xtilt=False) -> dict:
        """Write the geometry and defocus of every tomogram as IMOD files.

        For a stack ``dir/tomo1.st`` the files are ``dir/tomo1<suffix>.tlt``,
        ``.xf``, ``.defocus`` and, with ``save_xtilt``, ``.xtilt``. They refer
        to the stack this entry uses, at its binning: the .xf shifts are in
        its pixels (export from the bin-8 ``Tomograms`` for the bin-8 stack).
        IMOD then reconstructs the tomogram frame of SUSAN (``tomo_position``
        does not enter), so particle positions stay valid: in the output of
        ``tilt`` (before ``clip rotx``) z points the other way, and the origin
        is at voxel ``N/2`` in y and ``floor(N/2)`` in x (IMOD's convention).
        Reading the files back with :meth:`set_angles` (and
        :meth:`set_defocus`) gives the same geometry.

        * ``save_xtilt=True``: each view is ``Rz(phi) Ry(tilt) Rx(xtilt)``; the
          .xf is a similarity and the x-axis tilts go to the .xtilt, for
          ``tilt -XTILTFILE`` (a ``-XAXISTILT`` is subtracted from them by
          IMOD, so do not combine both). Exact in IMOD.
        * ``save_xtilt=False``: the x-axis tilts are folded into the .xf as a
          stretch / skew, exact in the central plane. IMOD applies the .xf at
          all depths, so at depth ``z`` a view is off by up to
          ``depth_err * z`` (printed and returned); across views this is
          mostly blur, the displacement in the tomogram is smaller. It is 0
          when the geometry has no x-axis tilt (e.g. from a similarity .xf).

        The .tlt holds the tilts of this geometry, not the nominal ones. The
        .defocus is ctfplotter version 3 (astigmatism in degrees, phase
        shift in radians when any is non-zero). ``def_ang`` is in the frame
        of the stack SUSAN reads, so ``ctfphaseflip`` needs
        ``-xform <exported .xf>`` on that stack; it ignores the x-axis tilts.
        Views with ``proj_wgt == 0`` are written too and listed in
        ``exclude`` (1-based, for ``tilt -EXCLUDELIST2``).

        Parameters
        ----------
        suffix : str, optional
            Added to the stack name; must not be empty (it would overwrite
            the original IMOD files).
        save_xtilt : bool, optional
            Write a .xtilt with the x-axis tilts instead of folding them into
            the .xf.

        Returns
        -------
        dict
            ``{tomo_id: {'tlt', 'xf', 'xtilt', 'defocus': paths ('xtilt' is
            None without save_xtilt), 'exclude': str, 'depth_err': largest
            error of a view per 100 nm of depth, in pixels}}``.
        """
        if not suffix:
            raise ValueError('suffix must not be empty')
        out = {}
        for c in range(self.n_tomos):
            K    = int(self.num_proj[c])
            apix = float(self.pix_size[c])
            stem = _os.path.splitext(self.stack_file[c])[0] + suffix
            tlt,xtl,xf,err = _np.zeros(K),_np.zeros(K),_np.zeros((K,6)),0.0
            for k in range(K):
                R = _euZYZ_to_rotm(_np.asarray(self.proj_eZYZ[c,k],_np.float64),degrees=True)
                A,d,tlt[k],xtl[k],e = _geometry_xf(R,float(self.proj_scale[c,k]),
                                                   _np.asarray(self.proj_shift[c,k],_np.float64)/apix,save_xtilt)
                xf[k] = (A[0,0],A[0,1],A[1,0],A[1,1],d[0],d[1])
                err   = max(err,e)
            files = {'tlt':stem+'.tlt','xf':stem+'.xf','defocus':stem+'.defocus',
                     'xtilt':stem+'.xtilt' if save_xtilt else None}
            _np.savetxt(files['tlt'],tlt,fmt='%.6f')
            _np.savetxt(files['xf'],xf,fmt='%14.9f%14.9f%14.9f%14.9f%12.4f%12.4f')
            if save_xtilt:
                _np.savetxt(files['xtilt'],xtl,fmt='%.6f')
            phase = bool(_np.any(self.def_phas[c,:K] != 0))
            with open(files['defocus'],'w') as fp:
                fp.write('%d 0 0. 0. 0 3\n' % (13 if phase else 1))
                for k in range(K):
                    fp.write('%d %d %.4f %.4f %.2f %.2f %.3f' % (k+1,k+1,tlt[k],tlt[k],
                             self.def_U[c,k]/10,self.def_V[c,k]/10,self.def_ang[c,k]))
                    fp.write(' %.5f\n' % self.def_phas[c,k] if phase else '\n')
            files['exclude']   = ','.join(str(k+1) for k in range(K) if self.proj_wgt[c,k] <= 0)
            files['depth_err'] = 1000.0*err/apix
            if not save_xtilt:
                print('tomo %d: x-axis tilt folded into the .xf, IMOD position error up to %.3f px per 100 nm of depth'
                      % (self.tomo_id[c],files['depth_err']))
            out[int(self.tomo_id[c])] = files
        return out

    def bin(self, scale, in_subfolder=True, filename=None, write_if_mismatch=False) -> Tomograms:
        """Downsample every tilt-series stack and return a binned ``Tomograms``.

        Each MRC stack referenced in ``stack_file`` is read, every projection
        is downsampled in real space by ``scale`` using a centred area-weighted
        kernel (see :func:`susan.utils.bin_frame`), and the result is written
        to a new MRC alongside the original.  Per-tomogram metadata is updated
        consistently:

        * ``pix_size`` ← ``pix_size * scale``
        * ``stack_size[:, 0:2]`` ← ``ceil(stack_size[:, 0:2] / scale)``
        * ``tomo_size`` ← ``ceil(tomo_size / scale)`` (all three axes)
        * ``stack_file`` ← new path with the ``bSCALE`` tag inserted

        All other fields (tilt angles, shifts in Å, defocus, doses, etc.) are
        binning-invariant and copied verbatim.

        .. note::
           Always bin from the unbinned (b1) stack.  Chaining
           ``b1.bin(2).bin(2)`` is geometrically centre-consistent but applies
           the box kernel twice, which is *not* equivalent to ``b1.bin(4)``
           in the frequency domain.

        Parameters
        ----------
        scale : float, > 1.0
            Downsampling factor.  Integer values are formatted without a
            decimal in the filename tag (``2 → 'b2'``); fractional values use
            ``'p'`` instead of ``'.'`` (``1.5 → 'b1p5'``).
        in_subfolder : bool, optional
            If True (default), each binned stack is written under a
            ``bSCALE/`` sibling directory next to the original stack.
            If False, the binned stack is written in the same directory as
            the original with the tag appended to the stem.
        filename : str, optional
            If given, also save the returned ``Tomograms`` to this
            ``.tomostxt`` file.
        write_if_mismatch : bool, optional
            If False (default), every stack is binned and written. If True, a
            binned stack that already exists at the output path with the
            expected shape and pixel size is kept as it is, and only the
            missing or different ones are binned; useful to refresh the
            metadata of a binned set (e.g. new geometry) without rewriting
            its stacks. The existing stacks must have been binned about the
            same centre as :func:`susan.utils.bin_frame`.

        Returns
        -------
        Tomograms
            New ``Tomograms`` instance referencing the binned stacks.
        """
        if scale <= 1.0:
            raise ValueError("scale must be > 1.0")

        s = float(scale)
        tag = ('b%d' % int(s)) if s == int(s) else (('b%g' % s).replace('.', 'p'))
        new = Tomograms(n_tomo=self.n_tomos, n_proj=self.n_projs)

        new.tomo_id[:]              = self.tomo_id
        new.tomo_position[:]        = self.tomo_position # in Angstroms: scale invariant
        new.num_proj[:]             = self.num_proj
        new.pix_size[:]             = self.pix_size * float(scale)
        new.voltage[:]              = self.voltage
        new.sph_aber[:]             = self.sph_aber
        new.amp_cont[:]             = self.amp_cont
        new.handedness[:]           = self.handedness
        new.slab_plane[:]           = self.slab_plane     # in Angstroms: scale invariant
        new.slab_thickness[:]       = self.slab_thickness
        new.proj_eZYZ[:]            = self.proj_eZYZ
        new.proj_shift[:]           = self.proj_shift
        new.proj_wgt[:]             = self.proj_wgt
        new.def_U[:]                = self.def_U
        new.def_V[:]                = self.def_V
        new.def_ang[:]              = self.def_ang
        new.def_phas[:]             = self.def_phas
        new.def_Bfct[:]             = self.def_Bfct
        new.def_ExFl[:]             = self.def_ExFl
        new.def_mres[:]             = self.def_mres
        new.def_scor[:]             = self.def_scor
        new.doses[:]                = self.doses
        new.nominal_tilt_angles[:]  = self.nominal_tilt_angles
        new.ctf_scale_factor[:]     = self.ctf_scale_factor
        new.proj_scale[:]           = self.proj_scale

        for i in range(self.n_tomos):
            new.tomo_size[i, 0] = int(_np.ceil(float(self.tomo_size[i, 0]) / float(scale)))
            new.tomo_size[i, 1] = int(_np.ceil(float(self.tomo_size[i, 1]) / float(scale)))
            new.tomo_size[i, 2] = int(_np.ceil(float(self.tomo_size[i, 2]) / float(scale)))

            in_path  = self.stack_file[i]
            in_dir   = _os.path.dirname(in_path)
            in_base  = _os.path.basename(in_path)
            stem, ext = _os.path.splitext(in_base)
            out_base = '%s_%s%s' % (stem, tag, ext if ext else '.mrc')
            if in_subfolder:
                out_dir = _os.path.join(in_dir, tag) if in_dir else tag
                _os.makedirs(out_dir, exist_ok=True)
            else:
                out_dir = in_dir
            out_path = _os.path.join(out_dir, out_base) if out_dir else out_base

            W, H, P = (int(v) for v in _mrc_info(in_path)[0])
            H_b, W_b = _bin_frame_shape(H, W, float(scale))

            keep = False
            if write_if_mismatch and _os.path.exists(out_path):
                shape, apix, _ = _mrc_info(out_path)
                keep = (tuple(int(v) for v in shape) == (W_b, H_b, P)) and \
                       bool(_np.isclose(apix[0], new.pix_size[i], rtol=_APIX_RTOL))

            if not keep:
                stk_in, _ = _mrc.read(in_path)
                stk_out = _np.empty((P, H_b, W_b), dtype=_np.float32)
                stk_in_f32 = _np.ascontiguousarray(stk_in, dtype=_np.float32)
                for p in range(P):
                    _bin_frame(stk_in_f32[p], float(scale), out_frame=stk_out[p])
                _mrc.write(stk_out, out_path, apix=float(new.pix_size[i]))

            new.stack_file[i]    = out_path
            new.stack_size[i, 0] = W_b
            new.stack_size[i, 1] = H_b
            new.stack_size[i, 2] = P

        if filename is not None:
            new.save(filename)

        return new
