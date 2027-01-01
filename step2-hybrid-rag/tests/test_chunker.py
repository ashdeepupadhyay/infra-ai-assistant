from pathlib import Path

from step2_rag.chunker import chunk_markdown, discover_markdown_files


def test_chunk_markdown_preserves_headings_lines_and_code_fences() -> None:
    doc = (
        "# Nginx Lab\n"
        "\n"
        "Intro line.\n"
        "\n"
        "## Upstream\n"
        "```bash\n"
        "# comment inside code block is NOT a heading\n"
        "server backend1:8000 max_fails=3 fail_timeout=5s;\n"
        "```\n"
        "Passive health check config.\n"
    )
    chunks = chunk_markdown(doc, "nginx/README.md", max_chars=1200)
    assert len(chunks) == 2
    assert chunks[0].heading == "Nginx Lab"
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 3
    assert chunks[0].citation == "nginx/README.md:1-3"

    assert chunks[1].heading == "Nginx Lab > Upstream"
    assert "# comment inside code block" in chunks[1].content
    assert chunks[1].start_line == 5
    assert chunks[1].end_line == 10


def test_chunk_markdown_splits_large_section_with_overlap() -> None:
    lines = ["# Big Section", *[f"line {i}: max_fails=3 fail_timeout=5s" for i in range(1, 30)]]
    chunks = chunk_markdown("\n".join(lines), "doc.md", max_chars=260, overlap_lines=2)
    assert len(chunks) >= 3
    # Next chunk starts before previous chunk ended (2-line overlap).
    assert chunks[1].start_line <= chunks[0].end_line
    assert all(c.heading == "Big Section" for c in chunks)


def test_discover_markdown_files_skips_vendor_dirs(tmp_path: Path) -> None:
    (tmp_path / "nginx").mkdir()
    (tmp_path / "nginx" / "README.md").write_text("# Nginx", encoding="utf-8")
    vendor = tmp_path / "terraform" / "docker" / ".terraform" / "providers"
    vendor.mkdir(parents=True)
    (vendor / "CHANGELOG.md").write_text("# Provider changelog", encoding="utf-8")

    found = discover_markdown_files(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ["nginx/README.md"]
