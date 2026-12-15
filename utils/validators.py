from __future__ import annotations

import os

from config import MAX_DURATION_S, MAX_FILE_MB, SUPPORTED_EXTENSIONS


class ValidationError(ValueError):
    pass


def validate_upload(filename: str, size: int) -> None:
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported format '.{ext}'. Use: {', '.join(e.upper() for e in SUPPORTED_EXTENSIONS)}.")
    if size > MAX_FILE_MB * 1024 * 1024:
        raise ValidationError(f"File is larger than {MAX_FILE_MB} MB.")
    if size == 0:
        raise ValidationError("File is empty.")


def validate_duration(seconds: float) -> None:
    if seconds > MAX_DURATION_S:
        raise ValidationError(f"Audio is longer than {MAX_DURATION_S // 60} minutes.")
