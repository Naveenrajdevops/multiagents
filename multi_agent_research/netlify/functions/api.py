"""Netlify Function entrypoint wrapping the FastAPI application via Mangum."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is importable inside Netlify's function bundle
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("NETLIFY", "true")

from mangum import Mangum

from main import app

handler = Mangum(app, lifespan="on")
