"""Locations of the inputs. TCM-SD and the knowledge files are not part of this repository (see docs/reproduce.md)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE = Path(os.environ.get("TCMTOOLS_KNOWLEDGE", ROOT / "knowledge"))
DATA = Path(os.environ.get("TCMTOOLS_DATA", ROOT / "data"))
