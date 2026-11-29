susan.project.SubtomoAvgMonitor
===============================

.. autoclass:: susan.project.SubtomoAvg.SubtomoAvgMonitor
   :show-inheritance:
   :no-members:

   .. rubric:: Project State

   .. autoattribute:: current
   .. autoattribute:: previous
   .. automethod:: history
   .. automethod:: checkpoints

   .. rubric:: Path Helpers

   .. automethod:: iteration_dir
   .. automethod:: iteration_files
   .. automethod:: path_map
   .. automethod:: path_halfmap
   .. automethod:: path_mask
   .. automethod:: path_refstxt
   .. automethod:: path_ptcls
   .. automethod:: path_map_rec

   .. rubric:: Data Access

   .. automethod:: get_map
   .. automethod:: get_mask
   .. automethod:: get_ptcls
   .. automethod:: get_cc
   .. automethod:: get_fsc
   .. automethod:: map_change
