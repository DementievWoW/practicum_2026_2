"""Verify that the default submission is complete without experimental weights."""
from pathlib import Path

import pytest

import cpu90_package


def test_submission_includes_candidate_sources_and_default_weights():
    root = cpu90_package.ROOT
    names = list(cpu90_package.files())
    assert len(names) == len(set(names))
    for path in (root / "scripts/ner/cpu90_candidate").glob("*.py"):
        assert path.relative_to(root).as_posix() in names
    assert {
        "Dockerfile", ".dockerignore", "predict.py", "requirements-docker.txt",
        "scripts/score.py", "extracted/docs/classes.md",
        "scripts/ner/cpu90_candidate/fields.txt", "scripts/ner/cpu90_candidate/roles.json",
        "experiments/ner/lex-pilot/E8.pt", "experiments/ner/ml_scraber/c200/sparse.pt",
        "experiments/ner/ml_scraber/c200/verifier.joblib",
    }.issubset(names)


def test_only_field_head_is_optional(tmp_path, monkeypatch):
    head = Path("experiments/ner/field47/mlp.npz")
    (tmp_path / ".dockerignore").write_text(f"!{head.as_posix()}\n!predict.py\n")
    monkeypatch.setattr(cpu90_package, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="predict.py"):
        list(cpu90_package.files())
    (tmp_path / "predict.py").touch()
    assert head.as_posix() not in cpu90_package.files()
    (tmp_path / head).parent.mkdir(parents=True)
    (tmp_path / head).touch()
    assert head.as_posix() in cpu90_package.files()
