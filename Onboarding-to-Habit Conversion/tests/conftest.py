import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def artifacts():
    """Ensure trained artifacts exist (quick run if not)."""
    from src.utils.config import MODELS
    if not (MODELS / "manifest.json").exists():
        from run_end_to_end import run
        run(quick=True)
    return True


@pytest.fixture(scope="session")
def small_data():
    from src.data.synthetic_generator import generate
    return generate(4000, seed=7)
