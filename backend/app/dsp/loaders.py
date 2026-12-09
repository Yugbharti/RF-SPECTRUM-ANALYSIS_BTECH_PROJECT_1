import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import settings
from app.core.constants import ALLOWED_EXTENSIONS
from app.core.errors import InvalidSignalError


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and unsafe characters from a client filename."""
    if not filename:
        return "uploaded_signal"
    base = os.path.basename(filename.replace("\\", "/"))
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "uploaded_signal"


def _to_complex64_array(arr: np.ndarray) -> np.ndarray:
    """Convert a 1D complex or 2-channel real array into 1D complex64."""
    if np.iscomplexobj(arr):
        if arr.ndim != 1:
            raise InvalidSignalError(
                f"Expected 1D complex array, got shape {arr.shape}.",
                code="invalid_shape",
            )
        return arr.astype(np.complex64, copy=False)

    if arr.ndim == 2:
        if arr.shape[1] == 2:
            i_vals = arr[:, 0].astype(np.float32)
            q_vals = arr[:, 1].astype(np.float32)
            return (i_vals + 1j * q_vals).astype(np.complex64)
        if arr.shape[0] == 2:
            i_vals = arr[0, :].astype(np.float32)
            q_vals = arr[1, :].astype(np.float32)
            return (i_vals + 1j * q_vals).astype(np.complex64)

    raise InvalidSignalError(
        f"Unsupported array shape {arr.shape} or dtype {arr.dtype}. "
        "Expected 1D complex or 2-channel real (N, 2) / (2, N).",
        code="invalid_shape",
    )


def _validate_iq(iq: np.ndarray, min_samples: int) -> np.ndarray:
    if iq.size == 0:
        raise InvalidSignalError("Signal file contains zero samples.", code="empty_signal")
    if not np.all(np.isfinite(iq.real)) or not np.all(np.isfinite(iq.imag)):
        raise InvalidSignalError("Signal contains NaN or Inf values.", code="non_finite_samples")
    if len(iq) < min_samples:
        raise InvalidSignalError(
            f"Signal has {len(iq)} samples; minimum required is {min_samples}.",
            code="signal_too_short",
        )
    return iq.astype(np.complex64, copy=False)


def _load_npy(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        arr = np.load(path, allow_pickle=False)
    except ValueError as exc:
        raise InvalidSignalError(
            "Refusing to load .npy file that requires pickle or is malformed.",
            code="pickle_forbidden",
        ) from exc
    except Exception as exc:
        raise InvalidSignalError(f"Failed to read .npy file: {exc}", code="invalid_npy") from exc

    iq = _to_complex64_array(arr)
    return iq, {}


def _load_npz(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "iq" not in archive.files:
                raise InvalidSignalError(
                    "Archive .npz must contain an 'iq' array key.",
                    code="missing_iq_key",
                )
            iq = _to_complex64_array(archive["iq"])
            meta: dict[str, Any] = {}
            if "fs" in archive.files:
                meta["sample_rate_hz"] = float(np.asarray(archive["fs"]).item())
            if "center_freq" in archive.files:
                meta["center_freq_hz"] = float(np.asarray(archive["center_freq"]).item())
            return iq, meta
    except InvalidSignalError:
        raise
    except ValueError as exc:
        raise InvalidSignalError(
            "Refusing to load .npz file that requires pickle or is malformed.",
            code="pickle_forbidden",
        ) from exc
    except Exception as exc:
        raise InvalidSignalError(f"Failed to read .npz file: {exc}", code="invalid_npz") from exc


def _load_csv(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise InvalidSignalError(f"Failed to parse CSV file: {exc}", code="invalid_csv") from exc

    if df.empty:
        raise InvalidSignalError("CSV file is empty.", code="empty_signal")

    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    if "i" in cols_lower and "q" in cols_lower:
        i_col, q_col = cols_lower["i"], cols_lower["q"]
    elif "in_phase" in cols_lower and "quadrature" in cols_lower:
        i_col, q_col = cols_lower["in_phase"], cols_lower["quadrature"]
    elif len(df.columns) == 2:
        # Check if headerless numeric CSV
        try:
            float(df.columns[0])
            float(df.columns[1])
            df = pd.read_csv(path, header=None)
        except ValueError:
            pass
        i_col, q_col = df.columns[0], df.columns[1]
    else:
        raise InvalidSignalError(
            "CSV must have 2 numeric columns or columns named (i, q) / (in_phase, quadrature).",
            code="invalid_csv_columns",
        )

    i_series = pd.to_numeric(df[i_col], errors="coerce")
    q_series = pd.to_numeric(df[q_col], errors="coerce")
    if i_series.isna().any() or q_series.isna().any():
        raise InvalidSignalError(
            "CSV contains non-numeric or missing I/Q values.",
            code="non_numeric_csv",
        )

    iq = (i_series.to_numpy(dtype=np.float32) + 1j * q_series.to_numpy(dtype=np.float32)).astype(
        np.complex64
    )
    return iq, {}


def _load_complex64(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    size = path.stat().st_size
    if size == 0:
        raise InvalidSignalError("Signal file is empty.", code="empty_signal")
    if size % 8 != 0:
        raise InvalidSignalError(
            f".complex64 file size ({size} bytes) must be a multiple of 8 bytes.",
            code="invalid_complex64_size",
        )
    iq = np.fromfile(path, dtype="<c8").astype(np.complex64, copy=False)
    return iq, {}


def load_iq_file(
    path: Path,
    max_samples: int | None = None,
    min_samples: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Load and validate an IQ signal file (.npy, .npz, .csv, .complex64).

    Returns (iq_complex64, extracted_metadata).
    """
    if not path.exists() or not path.is_file():
        raise InvalidSignalError("Signal file does not exist.", code="file_not_found")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidSignalError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
            code="unsupported_extension",
        )

    if path.stat().st_size == 0:
        raise InvalidSignalError("Uploaded file is empty.", code="empty_file")

    if ext == ".npy":
        iq, meta = _load_npy(path)
    elif ext == ".npz":
        iq, meta = _load_npz(path)
    elif ext == ".csv":
        iq, meta = _load_csv(path)
    else:
        iq, meta = _load_complex64(path)

    min_req = min_samples if min_samples is not None else settings.min_signal_samples
    iq = _validate_iq(iq, min_samples=min_req)

    total_samples = len(iq)
    if max_samples is not None and total_samples > max_samples:
        iq = iq[:max_samples]

    meta["total_file_samples"] = total_samples
    meta["file_format"] = ext.lstrip(".")
    return iq, meta
