"""Single place where ``sys.path`` is touched.

Two dependencies cannot be installed with pip:

* ``jepa-wms`` — Meta's world-model repository, which provides the
  action-conditioned predictor. It ships no packaging metadata.
* ``LIBERO`` — installable with ``pip install -e .``, but often just cloned
  next to this project.

Both helpers try a plain import first and only fall back to extending
``sys.path``, so a properly installed environment never relies on path magic.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

#: Repository root, i.e. the directory containing ``src/``.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _is_importable(module: str) -> bool:
    """Report whether a module can be imported without importing it.

    Args:
        module: Dotted module name.

    Returns:
        ``True`` if the module is already loaded or a spec can be found.
    """
    if module in sys.modules:
        return True
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        # ImportError: a parent package is missing.
        # ValueError: a parent package is loaded but has no __spec__.
        return False


def _ensure_importable(module: str, fallback_dir: str | Path, human_name: str, clone_url: str) -> None:
    """Make ``module`` importable, adding ``fallback_dir`` to ``sys.path`` if needed.

    Args:
        module: Dotted name used to probe whether the package is already importable.
        fallback_dir: Directory to prepend to ``sys.path`` when the probe fails;
            relative paths are resolved against :data:`PROJECT_ROOT`.
        human_name: Name shown in the error message.
        clone_url: Repository URL shown in the error message.

    Raises:
        ImportError: If the package is neither installed nor present at
            ``fallback_dir``.
    """
    if _is_importable(module):
        return

    directory = Path(fallback_dir)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    directory = directory.resolve()

    if not directory.is_dir():
        raise ImportError(
            f"{human_name} not found. Install it, or clone it with `git clone {clone_url}` into {directory}."
        )

    path = str(directory)
    if path not in sys.path:
        sys.path.insert(0, path)


def ensure_jepa_wms(directory: str | Path = "jepa-wms") -> None:
    """Make the ``jepa-wms`` package importable.

    Args:
        directory: Location of the ``jepa-wms`` clone.
    """
    _ensure_importable(
        module="src.models.ac_predictor",
        fallback_dir=directory,
        human_name="jepa-wms",
        clone_url="https://github.com/facebookresearch/jepa-wms.git",
    )


def ensure_libero(directory: str | Path = "LIBERO") -> None:
    """Make the ``libero`` package importable.

    Args:
        directory: Location of the LIBERO clone.
    """
    _ensure_importable(
        module="libero",
        fallback_dir=directory,
        human_name="LIBERO",
        clone_url="https://github.com/Lifelong-Robot-Learning/LIBERO.git",
    )
