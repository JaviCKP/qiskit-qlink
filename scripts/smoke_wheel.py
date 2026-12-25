"""Install the built wheel in a clean temp venv and verify Qiskit 2.x plugins."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import venv
from pathlib import Path


def _venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _venv_cli(venv_dir: Path, name: str) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / f"{name}.exe"
    return venv_dir / "bin" / name


def main() -> int:
    dist_dir = Path("dist")
    wheels = sorted(dist_dir.glob("qiskit_qlink-*.whl"))
    if not wheels:
        raise FileNotFoundError("No built wheel found under dist/")
    wheel = wheels[-1].resolve()

    with tempfile.TemporaryDirectory(prefix="qiskit-qlink-wheel-smoke-") as tmp:
        venv_dir = Path(tmp) / "venv"
        venv.create(venv_dir, with_pip=True)
        py = _venv_python(venv_dir)
        cli = _venv_cli(venv_dir, "qiskit-qlink")

        subprocess.run(
            [str(py), "-m", "pip", "install", "--quiet", str(wheel)],
            check=True,
        )
        subprocess.run([str(cli), "validate"], check=True)
        subprocess.run([str(cli), "ecosystem-check"], check=True)
        subprocess.run(
            [
                str(py),
                "-c",
                (
                    "from qiskit.transpiler.preset_passmanagers.plugin import "
                    "list_stage_plugins; "
                    "plugins = list_stage_plugins('init'); "
                    "assert 'qiskit_qlink' in plugins, plugins; "
                    "print('Entry-point discovery OK:', plugins)"
                ),
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
