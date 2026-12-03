"""Every demo excerpt quoted in the README must appear verbatim in a fresh run."""

import re
from pathlib import Path

from cross_sell import demo

README = Path(__file__).resolve().parents[1] / "README.md"


def _excerpts() -> list[str]:
    demo_section = README.read_text().split("## Demo", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"```text\n(.*?)\n```", demo_section, flags=re.S)


def test_readme_demo_excerpts_match_a_fresh_run(capsys):
    excerpts = _excerpts()
    assert len(excerpts) == 3
    demo.main([])
    output = capsys.readouterr().out
    for block in excerpts:
        assert block in output, block.splitlines()[0]
