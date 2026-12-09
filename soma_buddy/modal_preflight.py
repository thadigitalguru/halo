"""Launch preflight, run by the ops launch workflow before `modal run`: each Modal entry module imports from exactly
the files its images ship, the Modal secret it names exists, and each pinned registry image resolves. A container
that fails at import takes no input, so Modal restarts it every ten minutes until the app is stopped.

python -m soma_buddy.modal_preflight
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from soma_buddy.modal_pilot import SERVING_REF, SPEC, TRAINING_REF, is_not_shipped

PACKAGE = Path(__file__).parent
# The files `modal run soma_buddy/<name>.py::<function>` starts a container from; Modal mounts each at /root/<name>.py.
ENTRY_MODULES = ("modal_pilot", "modal_train")


def _ship(root: Path, ignore: Callable[[Path], bool]) -> None:
    """Lay out the container's /root: the package as add_local_python_source ships it, and the entry files beside it."""
    for path in PACKAGE.rglob("*"):
        if path.is_file() and not ignore(path.relative_to(PACKAGE.parent)):
            target = root / path.relative_to(PACKAGE.parent)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ENTRY_MODULES:
        shutil.copy2(PACKAGE / f"{name}.py", root / f"{name}.py")


def verify_shipped_imports(ignore: Callable[[Path], bool] = is_not_shipped) -> None:
    """Raises RuntimeError naming the module and its error when an entry module fails to import from the shipped
    files alone, as it would at container startup."""
    with tempfile.TemporaryDirectory() as tmp:
        _ship(Path(tmp), ignore)
        for name in ENTRY_MODULES:
            result = subprocess.run(
                [sys.executable, "-c", f"import {name}"], cwd=tmp, env={**os.environ, "PYTHONPATH": tmp},
                capture_output=True, text=True, timeout=300,
            )  # fmt: skip
            if result.returncode:
                raise RuntimeError(
                    f"{name} fails to import from the files the Modal images ship, so every container would crash at "
                    f"startup; ship the file it reads (is_not_shipped) or stop reading it at import:\n"
                    f"{result.stderr[-2000:]}"
                )


def verify_secrets() -> None:
    """Raises RuntimeError when Modal has no secret under the name the spec gives (runs.modal_secret)."""
    listed = subprocess.run(["modal", "secret", "list", "--json"], capture_output=True, text=True, check=True)
    names = {secret["name"] for secret in json.loads(listed.stdout)}
    wanted = SPEC["runs"]["modal_secret"]
    if wanted not in names:
        raise RuntimeError(f"Modal has no secret named {wanted!r} (eval_spec.yaml runs.modal_secret); create it first")


def verify_images() -> None:
    """Raises RuntimeError when a pinned registry image's manifest does not resolve."""
    for reference in (SERVING_REF, TRAINING_REF):
        result = subprocess.run(["docker", "manifest", "inspect", reference], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"the registry has no image {reference}: {result.stderr.strip()[-500:]}")


def main() -> None:
    verify_shipped_imports()
    sys.stdout.write(f"shipped files import: {', '.join(ENTRY_MODULES)}\n")
    verify_secrets()
    sys.stdout.write(f"secret exists: {SPEC['runs']['modal_secret']}\n")
    verify_images()
    sys.stdout.write(f"images resolve: {SERVING_REF}, {TRAINING_REF}\n")


if __name__ == "__main__":
    main()
