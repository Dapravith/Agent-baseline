"""Minimal PEP 517 stdlib-only build backend for offline-reproducible installs."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parent


def _load_project() -> tuple[str, str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    return project["name"], project["version"]


def _dist_name(name: str) -> str:
    return name.replace("-", "_")


def _record_line(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def build_wheel(wheel_directory: str, config_settings=None, metadata_directory=None) -> str:
    name, version = _load_project()
    dist = _dist_name(name)
    wheel_name = f"{dist}-{version}-py3-none-any.whl"
    wheel_path = Path(wheel_directory) / wheel_name
    dist_info = f"{dist}-{version}.dist-info"
    src_root = ROOT / "src"

    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_root.rglob("*")):
            if file_path.is_dir() or "__pycache__" in file_path.parts or file_path.suffix == ".pyc":
                continue
            arcname = file_path.relative_to(src_root).as_posix()
            data = file_path.read_bytes()
            zf.writestr(arcname, data)
            records.append(_record_line(arcname, data))

        metadata = (
            f"Metadata-Version: 2.1\n"
            f"Name: {name}\n"
            f"Version: {version}\n"
            f"Requires-Python: >=3.11\n"
        ).encode("utf-8")
        metadata_arc = f"{dist_info}/METADATA"
        zf.writestr(metadata_arc, metadata)
        records.append(_record_line(metadata_arc, metadata))

        wheel_meta = (
            "Wheel-Version: 1.0\n"
            "Generator: unified-llm-stdlib-backend\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ).encode("utf-8")
        wheel_arc = f"{dist_info}/WHEEL"
        zf.writestr(wheel_arc, wheel_meta)
        records.append(_record_line(wheel_arc, wheel_meta))

        record_arc = f"{dist_info}/RECORD"
        records.append(f"{record_arc},,")
        zf.writestr(record_arc, ("\n".join(records) + "\n").encode("utf-8"))

    return wheel_name


def get_requires_for_build_wheel(config_settings=None) -> list[str]:
    return []
