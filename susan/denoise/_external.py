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

import os     as _os
import shlex  as _shlex
import shutil as _shutil
import subprocess as _subprocess
import tempfile   as _tempfile

import numpy as _np

from susan.io.mrc import read  as _mrc_read
from susan.io.mrc import write as _mrc_write
from ._base import MapDenoiser

IN_NAME  = 'den_in_r%02d_h%d.mrc'
OUT_NAME = 'den_out_r%02d_h%d.mrc'


class External(MapDenoiser):
    """Denoise with an external program (e.g. EMReady) through a shell command.

    Parameters
    ----------
    command : str
        Command template with the placeholders ``{input}``, ``{output}`` (both required) and ``{apix}``
        (pixel size in Angstroms), filled with :meth:`str.format`; the paths are shell-quoted.  The first
        word must be an executable found in ``PATH`` or an executable file path.

    Attributes
    ----------
    keep_files : bool
        Keep the input and output MRC files.  Default: ``False``.

    The files go to the iteration folder inside a project and to a temporary folder otherwise.
    """

    def __init__(self, command: str):
        super().__init__()
        if '{input}' not in command or '{output}' not in command:
            raise ValueError("The command needs the placeholders '{input}' and '{output}'")
        words = _shlex.split(command)
        if not words:
            raise ValueError('Empty command')
        exe = words[0]
        if _shutil.which(exe) is None and not (_os.path.isfile(exe) and _os.access(exe, _os.X_OK)):
            raise FileNotFoundError('Executable not found: %s' % exe)
        self.command = command
        self.keep_files = False

    def apply(self, vol, ctx):
        vol = _np.ascontiguousarray(vol, dtype=_np.float32)
        ite_dir = getattr(ctx.cur, 'ite_dir', None) if ctx.cur is not None else None
        tmp = None if ite_dir else _tempfile.mkdtemp()
        folder = ite_dir if ite_dir else tmp + '/'
        f_in = folder + IN_NAME % (ctx.ref_index + 1, ctx.half)
        f_out = folder + OUT_NAME % (ctx.ref_index + 1, ctx.half)
        try:
            if _os.path.exists(f_out):
                _os.remove(f_out)
            _mrc_write(vol, f_in, ctx.pix_size)
            cmd = self.command.format(input=_shlex.quote(f_in), output=_shlex.quote(f_out), apix=ctx.pix_size)
            _subprocess.run(cmd, shell=True, check=True)
            if not _os.path.exists(f_out):
                raise RuntimeError('The command did not write the output file %s' % f_out)
            out = _np.asarray(_mrc_read(f_out)[0], dtype=_np.float32)
            if out.shape != vol.shape:
                raise RuntimeError('The command returned shape %s, expected %s' % (out.shape, vol.shape))
            return out
        finally:
            if not self.keep_files:
                for f in (f_in, f_out):
                    if _os.path.exists(f):
                        _os.remove(f)
            if tmp is not None and not self.keep_files:
                _shutil.rmtree(tmp, ignore_errors=True)
