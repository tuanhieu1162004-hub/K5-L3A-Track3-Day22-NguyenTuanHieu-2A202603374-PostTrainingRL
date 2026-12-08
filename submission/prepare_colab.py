"""Package current source for the dev GPU phase without committing or pushing.

Run: python submission/prepare_colab.py
The archive is temporary under .work/; never commit it. The original frozen
notebooks and all training hyperparameters are left intact.
"""

import hashlib
from pathlib import Path
import subprocess
import zipfile


def prepare(root: Path) -> Path:
    from rlvr.check_run import frozen_violations

    issues = frozen_violations(root)
    if issues:
        raise ValueError("\n".join(issues))
    tracked = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z"], encoding="utf-8"
    ).split("\0")
    # Only source and public exercise infrastructure, using an explicit allowlist.
    directories = {"rlvr", "gpu", "labkit", "scripts", "tests", "data", "configs", "notebooks"}
    top_files = {"run.py", "check.py", "evaluate.py", "pyproject.toml", "uv.lock",
                 "requirements.lock", "requirements-gpu.txt", "requirements-smoke.lock",
                 "FROZEN.sha256", "LICENSE", "README.md", "GUIDE.md", "RULES.md",
                 "RUBRIC.md", "CHECKPOINTS.md", "SUBMISSION.md", "ACCEPTANCE.yaml",
                 ".python-version", ".gitattributes", ".gitignore"}
    selected = {name for name in tracked if name and (
        name.split("/", 1)[0] in directories or name in top_files)}
    selected.update(line.split("  ", 1)[1]
                    for line in (root / "FROZEN.sha256").read_text(encoding="utf-8").splitlines())
    # Include the current student regression even if not yet tracked.
    selected.add("student_tests/test_reward_regression.py")
    archive = root / ".work" / "t3d22-colab-dev-source.zip"
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(selected):
            path = root / name
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Invalid source path: {name}")
            bundle.write(path, arcname=name)
    print(f"Source archive: {archive}")
    print(f"Files: {len(selected)}; SHA-256: {hashlib.sha256(archive.read_bytes()).hexdigest()}")
    print("Upload this archive in submission/train_colab_dev.ipynb; dev phase only.")
    return archive


if __name__ == "__main__":
    import sys

    repository = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repository))
    prepare(repository)
