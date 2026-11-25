"""FastAPI REST server mirroring Datalab Convert, Extract, Pipelines, and Forge Evals."""

from datalab_ocr.api.server import app, create_app

__all__ = ["app", "create_app"]
