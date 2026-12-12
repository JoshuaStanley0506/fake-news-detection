"""Store fitted models in the project's trusted local model directory."""

from contextlib import contextmanager
import hmac
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
from tempfile import NamedTemporaryFile

import joblib
from sklearn.pipeline import Pipeline

from src.prediction import fitted_model_metadata

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}")
MAGIC = b"ISMLA-MODEL-1\n"
SIGNATURE_SIZE = 32
KEY_NAME = ".model-signing-key"


def _filename(model_id: str) -> str:
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
        raise ValueError("Invalid model ID.")
    return f"{model_id}.joblib"


def _approved_path(path: str | Path) -> Path:
    root = MODEL_DIR.resolve()
    candidate = Path(path)
    if candidate.parent == Path("."):
        candidate = root / candidate
    if (
        candidate.parent.resolve() != root
        or candidate.suffix != ".joblib"
        or not MODEL_ID.fullmatch(candidate.stem)
        or candidate.is_symlink()
    ):
        raise ValueError("Use a model filename inside the local models directory.")
    return root / candidate.name


@contextmanager
def _staged_file(root: Path, data: bytes):
    file = NamedTemporaryFile(dir=root, delete=False)
    path = Path(file.name)
    try:
        with file:
            file.write(data)
        yield path
    finally:
        path.unlink(missing_ok=True)


def _signing_key(root: Path, *, create: bool = False) -> bytes:
    path = root / KEY_NAME
    if path.is_symlink():
        raise ValueError("The local model signing key must be a regular file.")
    if create and not path.exists():
        with _staged_file(root, secrets.token_bytes(32)) as staged:
            try:
                os.link(staged, path)
            except FileExistsError:
                pass
    try:
        key = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError("The local signing key for this model store is missing.") from exc
    if len(key) != 32:
        raise ValueError("Invalid local model signing key.")
    return key


def _read_model(path: Path) -> tuple[dict, bytes]:
    content = path.read_bytes()
    prefix = len(MAGIC)
    signature = content[prefix:prefix + SIGNATURE_SIZE]
    body = content[prefix + SIGNATURE_SIZE:]
    if not content.startswith(MAGIC) or len(signature) != SIGNATURE_SIZE:
        raise ValueError("This file was not created by the local model store.")
    actual = hmac.digest(_signing_key(path.parent), body, "sha256")
    if not hmac.compare_digest(signature, actual):
        raise ValueError("Model authentication failed for this local store.")
    header, delimiter, payload = body.partition(b"\n")
    if not delimiter or not payload:
        raise ValueError("Incomplete model artifact.")
    metadata = json.loads(header)
    if not isinstance(metadata, dict) or metadata.get("model_id") != path.stem:
        raise ValueError("Artifact metadata does not match the model filename.")
    return metadata, payload


def save_model(pipeline: Pipeline, metadata: dict, path: str | Path | None = None) -> Path:
    """Atomically save a complete pipeline under its model ID."""
    if metadata != fitted_model_metadata(pipeline):
        raise ValueError("Metadata must match the fitted pipeline.")
    filename = _filename(metadata["model_id"])
    target = _approved_path(path if path is not None else filename)
    if target.name != filename:
        raise ValueError("Filename must match the fitted model ID.")
    target.parent.mkdir(parents=True, exist_ok=True)

    buffer = BytesIO()
    joblib.dump(pipeline, buffer, compress=3)
    header = json.dumps(metadata, sort_keys=True, allow_nan=False).encode("utf-8")
    body = header + b"\n" + buffer.getvalue()
    signature = hmac.digest(_signing_key(target.parent, create=True), body, "sha256")
    with _staged_file(target.parent, MAGIC + signature + body) as staged:
        os.replace(staged, target)
    return target


def load_model(path: str | Path) -> tuple[Pipeline, dict]:
    """Verify a local artifact before Joblib deserialization."""
    metadata, payload = _read_model(_approved_path(path))
    pipeline = joblib.load(BytesIO(payload))
    if fitted_model_metadata(pipeline) != metadata:
        raise ValueError("Saved pipeline metadata does not match the artifact.")
    return pipeline, metadata


def list_models() -> list[dict]:
    """List authenticated model metadata without deserializing pipelines."""
    models = []
    for entry in MODEL_DIR.glob("*.joblib"):
        try:
            metadata, _ = _read_model(_approved_path(entry))
        except (OSError, ValueError):
            continue
        models.append(metadata)
    return sorted(models, key=lambda model: model["trained_at"], reverse=True)


def delete_model(model_id: str) -> None:
    """Delete an authenticated, locally saved model by ID."""
    path = _approved_path(_filename(model_id))
    _read_model(path)
    path.unlink()
