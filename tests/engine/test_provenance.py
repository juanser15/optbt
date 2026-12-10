import subprocess

from optbt.engine.loop import code_version


def test_code_version_is_the_package_commit_and_counts_untracked_files(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout.strip()
    pkg = tmp_path / "optbt"
    pkg.mkdir()
    (pkg / "a.py").write_text("x = 1\n")
    (tmp_path / ".gitignore").write_text("__pycache__/\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "pkg")
    c1 = git("rev-parse", "--short", "HEAD")
    assert code_version(pkg) == c1
    (tmp_path / "registry.jsonl").write_text("{}\n")  # a commit outside the package (e.g. the registry)
    git("add", ".")
    git("commit", "-qm", "registry")
    assert code_version(pkg) == c1
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "a.pyc").write_bytes(b"\0")  # ignored files do not count
    assert code_version(pkg) == c1
    (pkg / "new.py").write_text("y = 2\n")  # an untracked module does
    assert code_version(pkg) == c1 + "-dirty"
