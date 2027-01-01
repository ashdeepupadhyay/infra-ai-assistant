from pathlib import Path

import pytest

from step4_agent.tools import make_tools, resolve_safe_markdown_path


def _seed_docs(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    (docs / "nginx").mkdir(parents=True)
    (docs / "nginx" / "README.md").write_text(
        "# Nginx\nserver backend1:8000 max_fails=3 fail_timeout=5s;\n",
        encoding="utf-8",
    )
    (docs / ".terraform").mkdir()
    (docs / ".terraform" / "CHANGELOG.md").write_text("vendor noise", encoding="utf-8")
    (docs / ".env").write_text("API_KEY=secret", encoding="utf-8")

    # Outside file + symlink escape attempt
    outside = tmp_path / "secret.md"
    outside.write_text("TOP SECRET", encoding="utf-8")
    (docs / "escape.md").symlink_to(outside)
    return docs


def test_resolve_safe_markdown_path_allows_valid_doc(tmp_path: Path) -> None:
    docs = _seed_docs(tmp_path)
    p = resolve_safe_markdown_path(docs, "nginx/README.md")
    assert p.name == "README.md"


@pytest.mark.parametrize(
    "bad_path",
    [
        "../../etc/passwd",
        "/etc/passwd",
        "nginx/../../secret.md",
        "escape.md",  # symlink pointing outside DOCS_DIR
        ".terraform/CHANGELOG.md",  # excluded vendor dir
        ".env",  # non-Markdown file
        "nginx/README.md\x00.txt",
    ],
)
def test_resolve_safe_markdown_path_blocks_escapes(tmp_path: Path, bad_path: str) -> None:
    docs = _seed_docs(tmp_path)
    with pytest.raises(PermissionError):
        resolve_safe_markdown_path(docs, bad_path)


def test_search_docs_finds_exact_flag_and_skips_vendor(tmp_path: Path) -> None:
    docs = _seed_docs(tmp_path)
    registry = make_tools(docs)
    schema_cls, fn = registry["search_docs"]
    res = fn(schema_cls(query="max_fails=3 vendor"))
    assert len(res["matches"]) == 1
    assert res["matches"][0]["relative_path"] == "nginx/README.md"
