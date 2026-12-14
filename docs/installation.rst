Installation
============

Prerequisites
-------------

* **Python** ``>= 3.9``
* **Git** (with submodule support for ``superglue_lib``)
* **Poetry** for dependency management
* *(Optional)* **CUDA-capable GPU** for accelerated SuperPoint/SuperGlue inference

Clone the Repository
--------------------

Clone the repository and initialize the ``superglue_lib`` git submodule
(`Magic Leap SuperGluePretrainedNetwork <https://github.com/magicleap/SuperGluePretrainedNetwork>`_):

.. code-block:: bash

   git clone https://github.com/TerboucheHacene/visual_localization.git
   cd visual_localization
   git submodule update --init --recursive

.. note::

   If you forget to initialize the submodule, imports from ``superglue_lib`` (used by
   :class:`~svl.keypoint_pipeline.detection_and_description.SuperPointAlgorithm` and
   :class:`~svl.keypoint_pipeline.matcher.SuperGlueMatcher`) will fail.

Install Dependencies with Poetry
--------------------------------

If Poetry is not installed yet:

.. code-block:: bash

   pip install poetry

Install all dependencies (including development, testing, linting, and documentation groups):

.. code-block:: bash

   poetry install

To install only the core runtime dependencies:

.. code-block:: bash

   poetry install --only main

Activate the virtual environment:

.. code-block:: bash

   poetry shell

Verify Installation
-------------------

Run the test suite with ``pytest``:

.. code-block:: bash

   poetry run pytest

Run the end-to-end sample script (uses the bundled dataset under ``data/map/`` and
``data/query/``):

.. code-block:: bash

   poetry run python scripts/main.py

.. tip::

   ``scripts/main.py`` defaults to ``device="cuda"``. If you are running on a CPU-only machine,
   change ``device="cpu"`` in ``SuperPointConfig`` and ``SuperGlueConfig``.

Building Documentation Locally
------------------------------

To build the HTML documentation locally using Sphinx:

.. code-block:: bash

   poetry run sphinx-build -b html docs docs/_build/html

Then open ``docs/_build/html/index.html`` in your browser.
