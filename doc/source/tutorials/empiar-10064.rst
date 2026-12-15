EMPIAR-10064
============

This tutorial walks through a complete subtomogram averaging (STA) workflow
on the EMPIAR-10064 dataset: four tilt series (59 projections each, pixel
size 2.62 Å, reconstructed to 3710 × 3710 × 1000 voxels at bin 1), in which
ribosomes are picked by template matching and refined to high resolution.

The raw tilt series can be downloaded with
`download_data.sh <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/empiar_10064/data/download_data.sh>`_,
which is located in ``tutorials/empiar_10064/data``.

Jupyter Notebooks
-----------------

- **Step 1 – Data setup:** Assemble the tomogram metadata, estimate the CTF,
  and create the binned working data.
  `01_set_data.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/empiar_10064/01_set_data.ipynb>`_

- **Step 2 – Template matching:** Prepare the reference and a mask, and run
  SUSAN's template matching to pick the particles.
  `02_TM.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/empiar_10064/02_TM.ipynb>`_

- **Step 3 – Subtomogram averaging:** Run multi-resolution subtomogram
  averaging, from bin 4 to bin 1, including multi-reference alignment (MRA)
  and 2D and CTF refinement.
  `03_STA.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/empiar_10064/03_STA.ipynb>`_

- **Step 4 (optional) – ML-assisted refinement:** Refine at bin 1 using the
  Noise2Noise unbiased denoiser.
  `04_STA_ML.ipynb <https://github.com/rsanchezloayza/SUSAN/blob/main/tutorials/empiar_10064/04_STA_ML.ipynb>`_

  .. note::

     This step uses the SUSAN ML module, which requires PyTorch. See
     :ref:`install-pip` for the installation options. To add it to an
     existing installation:

     .. code-block:: bash

        pip install "SUSAN[ml] @ git+https://github.com/rsanchezloayza/SUSAN"


Python scripts
--------------

Coming soon...
