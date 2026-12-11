susan.denoise
=============

Map denoisers applied by :class:`~susan.project.SubtomoAvg.SubtomoAvg` after the FSC of every
iteration (``mngr.map_denoiser``).  The learned denoiser is :class:`susan.ml.N2N`.

.. toctree::
   :maxdepth: 2
   :caption: Classes

   susan.denoise.MapDenoiser.rst
   susan.denoise.MapContext.rst
   susan.denoise.Spectral.rst
   susan.denoise.Function.rst
   susan.denoise.External.rst
   susan.denoise.TV.rst
   susan.denoise.NLM.rst
   susan.denoise.BM4D.rst

.. rubric:: Functions

.. autofunction:: susan.denoise.fom_weight
