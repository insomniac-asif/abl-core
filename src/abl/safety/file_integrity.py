"""File integrity verification via SHA-256 checksums of protected paths."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import MappingProxyType


class FileIntegrityRegistry:
    """Snapshots SHA-256 checksums of files under protected paths at init time.

    Provides verification methods to detect post-init tampering.
    """

    def __init__(self, project_root: Path, protected_paths: frozenset[str]) -> None:
        self._project_root = project_root
        checksums: dict[str, str] = {}

        for rel_dir in protected_paths:
            abs_dir = project_root / rel_dir
            if not abs_dir.is_dir():
                continue
            for file_path in abs_dir.rglob("*"):
                if not file_path.is_file():
                    continue
                rel_key = file_path.relative_to(project_root).as_posix()
                checksums[rel_key] = self.compute_checksum(file_path)

        self._checksums: MappingProxyType[str, str] = MappingProxyType(checksums)

    @staticmethod
    def compute_checksum(file_path: Path) -> str:
        """Compute SHA-256 hex digest of a file, reading in 8 KiB chunks."""
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                h.update(chunk)
        return h.hexdigest()

    def verify_file(self, file_path: Path) -> bool:
        """Return True if file's current checksum matches the stored snapshot."""
        try:
            rel_key = file_path.relative_to(self._project_root).as_posix()
        except ValueError:
            return False
        expected = self._checksums.get(rel_key)
        if expected is None:
            return False
        if not file_path.is_file():
            return False
        return self.compute_checksum(file_path) == expected

    def verify_all(self) -> list[tuple[str, str, str]]:
        """Return list of (relative_path, expected_hash, actual_hash) for mismatches."""
        mismatches: list[tuple[str, str, str]] = []
        for rel_key, expected in self._checksums.items():
            abs_path = self._project_root / rel_key
            if not abs_path.is_file():
                mismatches.append((rel_key, expected, "MISSING"))
            else:
                actual = self.compute_checksum(abs_path)
                if actual != expected:
                    mismatches.append((rel_key, expected, actual))
        return mismatches

    @property
    def checksums(self) -> dict[str, str]:
        """Return the stored checksums dict."""
        return dict(self._checksums)
