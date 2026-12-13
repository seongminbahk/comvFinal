import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("report_build", Path(__file__).resolve().parent.parent / "report" / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_parse_log_with_continuation():
    text = "# title\n\n## 2026-12-13\n- 첫 항목\n  이어지는 줄\n- 둘째\n\n## 2026-12-14\n- 셋째\n"
    assert build.parse_log(text) == [
        {"date": "2026-12-13", "items": ["첫 항목 이어지는 줄", "둘째"]},
        {"date": "2026-12-14", "items": ["셋째"]},
    ]


def test_parse_md_table_skips_header_and_separator():
    text = "| a | b |\n|---|:-:|\n| 1 | 2 |\n| 3 | 4 |\n"
    assert build.parse_md_table(text) == [["1", "2"], ["3", "4"]]


def test_segments_code_spans():
    assert build.segments("run `x.py` now") == [
        {"code": False, "text": "run "}, {"code": True, "text": "x.py"}, {"code": False, "text": " now"}]


def test_collect_without_results():
    d = build.collect()
    assert set(d["experiments"]) == set(build.EXPERIMENTS)
    for e in d["experiments"].values():
        assert set(e) == {"stats", "figures"}
