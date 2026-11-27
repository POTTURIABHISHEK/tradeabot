"""Keeps the Kotak consumer key on this PC, encrypted with Windows DPAPI (tied to this Windows user account), so the dashboard can reconnect by itself.

The file output/.kotak_key.dat is unreadable on any other PC or account. Delete the file (or press 'Forget saved key' in the dashboard) to remove it.
The key is never printed, logged or put in a URL.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
from pathlib import Path

DEFAULT = Path("output") / ".kotak_key.dat"


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes) -> _Blob:
    buf = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf


def _protect(data: bytes, encrypt: bool) -> bytes:
    if os.name != "nt":
        raise OSError("Windows DPAPI is only available on Windows; set NSE_KOTAK_CONSUMER_KEY instead")
    inp, keep = _blob(data)
    out = _Blob()
    fn = ctypes.windll.crypt32.CryptProtectData if encrypt else ctypes.windll.crypt32.CryptUnprotectData
    args = (ctypes.byref(inp), None, None, None, None, 0, ctypes.byref(out)) if encrypt else (ctypes.byref(inp), None, None, None, None, 0, ctypes.byref(out))
    if not fn(*args):
        raise OSError("Windows could not (de)crypt the saved key")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out.pbData)


def save_key(key: str, path: Path = DEFAULT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_protect(key.strip().encode("utf-8"), True))


def load_key(path: Path = DEFAULT) -> str | None:
    env_key = (os.environ.get("NSE_KOTAK_CONSUMER_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        return _protect(path.read_bytes(), False).decode("utf-8") or None
    except Exception:
        return None


def has_key(path: Path = DEFAULT) -> bool:
    return bool((os.environ.get("NSE_KOTAK_CONSUMER_KEY") or "").strip()) or path.exists()


def forget_key(path: Path = DEFAULT) -> bool:
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


AUTH_SECRET_FILE = Path("output") / ".auth_secret.dat"


def save_auth_secret(secret: str, path: Path | None = None) -> None:
    save_key(secret, path or AUTH_SECRET_FILE)


def load_auth_secret(path: Path | None = None) -> str | None:
    return load_key(path or AUTH_SECRET_FILE)


def forget_auth_secret(path: Path | None = None) -> bool:
    return forget_key(path or AUTH_SECRET_FILE)
