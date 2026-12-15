Installation
============

Prerequisites
-------------

* **Python** ``>= 3.10, < 3.13``
* **Git**
* **uv** for fast dependency management
* *(Optional)* **CUDA-capable GPU** for accelerated Kornia feature extraction and LightGlue matching

Clone the Repository
--------------------

.. code-block:: bash

   git clone https://github.com/TerboucheHacene/visual_localization.git
   cd visual_localization

Pretrained feature extractor and LightGlue weights are downloaded automatically on first run
by Kornia into your PyTorch hub cache.

Install Dependencies with uv
----------------------------

If ``uv`` is not installed yet:

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh

Install the package along with the default test and lint dependency groups:

.. code-block:: bash

   uv sync

To install only the core runtime dependencies:

.. code-block:: bash

   uv sync --no-default-groups

To include optional documentation or notebook development dependencies:

.. code-block:: bash

   uv sync --group docs --group dev

Verify Installation
-------------------

Run the test suite, linter, and type checker:

.. code-block:: bash

   uv run pytest
   uv run ruff check src tests scripts
   uv run mypy src/svl

Run the end-to-end sample script (uses the bundled dataset under ``data/map/`` and
``data/query/``, with automatic CUDA/CPU detection):

.. code-block:: bash

   uv run svl-localize
   # or:
   uv run python scripts/main.py

Building Documentation Locally
------------------------------

To build the HTML documentation locally using Sphinx:

.. code-block:: bash

   uv sync --group docs
   uv run sphinx-build -b html docs docs/_build/html

Then open ``docs/_build/html/index.html`` in your browser.
