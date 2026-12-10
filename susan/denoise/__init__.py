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


"""Map denoisers for :class:`~susan.project.SubtomoAvg` (``mngr.map_denoiser``); numpy only, the optional
packages (scikit-image, bm4d) are imported by the classes that need them."""

from ._base import MapDenoiser, MapContext, Spectral, Function, fom_weight
from ._external import External
from ._classic import TV, NLM, BM4D

__all__ = ['MapDenoiser', 'MapContext', 'Spectral', 'Function', 'fom_weight', 'External', 'TV', 'NLM', 'BM4D']
