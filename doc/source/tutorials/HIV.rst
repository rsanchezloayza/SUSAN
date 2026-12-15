HIV (Relion STA tutorial)
=========================

This tutorial reproduces the subtomogram averaging workflow of the
`Relion 5 STA tutorial <https://zenodo.org/records/11068319>`_ using SUSAN.
The data is the one used in that tutorial, which is a subset of the
`EMPIAR-10164 <https://www.ebi.ac.uk/empiar/EMPIAR-10164/>`_ dataset
(HIV-1 immature capsid). It consists of five tilt series (41 projections each,
pixel size 1.35 Å, 3838 × 3710 × 2080 voxels at bin 1), and C6 symmetry is
applied during the averaging.

The data must be downloaded manually from Zenodo: keep the
``relion-5-sta-results.tar.gz`` file in the ``tutorials/hiv_tutorial`` folder,
and the first notebook extracts the files it needs directly from it.

Jupyter Notebooks
-----------------

- **Step 1 – Data setup:** Extract the needed files from the downloaded
  dataset and assemble the tomogram metadata.
  `01_setup_data.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/hiv_tutorial/01_setup_data.ipynb>`_

- **Step 2 – CTF estimation:** Estimate the CTF, create the binned working
  data, and reconstruct the tomograms used for picking.
  `02_ctf_estimation.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/hiv_tutorial/02_ctf_estimation.ipynb>`_

- **Step 3 – Template matching:** Prepare the reference and a mask, run
  SUSAN's template matching, and pick the particles from the score maps.
  `03_template_matching.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/hiv_tutorial/03_template_matching.ipynb>`_

- **Step 4 – Subtomogram averaging:** Run multi-resolution subtomogram
  averaging with C6 symmetry, from bin 6 to bin 2, including 2D refinement,
  multi-reference classification, and UMAP/HDBSCAN-based particle selection.
  `04_STA.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/hiv_tutorial/04_STA.ipynb>`_

  .. note::

     The UMAP and HDBSCAN part of this step uses scikit-learn (included in
     the ``analysis`` extra, see :ref:`install-pip`) and ``umap-learn``, which
     is not included in any extra. To install them in an existing
     environment:

     .. code-block:: bash

        pip install "SUSAN[analysis] @ git+https://github.com/rsanchezloayza/SUSAN"
        pip install umap-learn


- **Step 5 – Processing with the central tilts (coming soon):** Continue the
  processing using only the central tilts to speed it up. New stacks are
  created that contain only the selected projections.

Python scripts
--------------

Coming soon...
