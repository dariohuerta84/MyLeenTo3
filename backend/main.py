import os

if os.getenv("VERCEL"):
    os.environ.setdefault("MYLEENTO3_LOCAL_3D_ENGINE", "0")

from app.main import app

__all__ = ["app"]
