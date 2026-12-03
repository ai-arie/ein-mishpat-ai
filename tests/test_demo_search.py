"""The demo's search module: Mishnah merging, order by layer, and the licences of the index files."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = next((p for p in (ROOT / "demo/search.py", ROOT / "release/space/search.py") if p.exists()), None)
pytestmark = pytest.mark.skipif(SRC is None, reason="demo/search.py not present")


def _module():
    spec = importlib.util.spec_from_file_location("demo_search", SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _index(m, rows: list[tuple], scores: list[float]):
    """An Index without a model: fixed scores for the rows (id, work, mishnah)."""
    ix = object.__new__(m.Index)
    ix.P = pl.DataFrame({"id": [r[0] for r in rows], "title": "t", "work": [r[1] for r in rows], "he": "x", "en": None,
                         "license_he": "public_domain", "license_en": None,
                         "mishnah": [r[2] for r in rows]},
                        schema_overrides={"en": pl.String, "license_en": pl.String, "mishnah": pl.List(pl.String)})
    ix.works = [w for w in m.LAYERS if w in set(ix.P["work"].to_list())]
    ix._work = ix.P["work"].to_numpy()
    ix._row = {x: i for i, x in enumerate(ix.P["id"].to_list())}
    ix._mishnah = ix.P["mishnah"].to_list()
    ix.scores = lambda *a, **k: np.array(scores, dtype=np.float32)
    return ix


ROWS = [
    ("Mishneh Torah, Reading the Shema 1:9", "Mishneh Torah", None),
    ("Berakhot 2b:8", "Bavli", None),
    ("Berakhot 2a:1", "Bavli", ["Mishnah Berakhot 1:1"]),
    ("Berakhot 2a:2", "Bavli", ["Mishnah Berakhot 1:1"]),
    ("Mishnah Berakhot 1:1", "Mishnah", None),
    ("Mishnah Berakhot 4:1", "Mishnah", None),
    ("Rashi on Exodus 1:1:1", "Torah commentary", None),
    ("Genesis 1:1", "Tanakh", None),
]
SCORES = [0.65, 0.58, 0.57, 0.50, 0.45, 0.54, 0.30, 0.10]


def test_printed_mishnah_is_merged_and_labelled():
    m = _module()
    r = _index(m, ROWS, SCORES).search("q", k=10)
    refs = [x["ref"] for x in r]
    assert refs.count("Mishnah Berakhot 1:1") == 1  # 2a:1, 2a:2 and the standalone Mishnah are one result
    hit = r[refs.index("Mishnah Berakhot 1:1")]
    assert hit["layer"] == "Mishnah" and hit["id"] == "Berakhot 2a:1" and hit["rank"] == 3
    assert hit["printed_in"] == ["Berakhot 2a:1", "Berakhot 2a:2"] and hit["also"] == ["Mishnah Berakhot 1:1"]
    assert [x["rank"] for x in r] == sorted(x["rank"] for x in r)


def test_without_merging_the_talmud_passage_stays_talmud():
    m = _module()
    r = _index(m, ROWS, SCORES).search("q", k=10, merge_mishnah=False)
    assert [x["id"] for x in r][:3] == ["Mishneh Torah, Reading the Shema 1:9", "Berakhot 2b:8", "Berakhot 2a:1"]
    assert all(x["layer"] == x["work"] for x in r)


def test_order_by_layer_is_historical_and_limited_to_the_pool():
    m = _module()
    ix = _index(m, ROWS, SCORES)
    r = ix.search("q", order="layers", pool=6, per_layer=2)
    assert [x["layer"] for x in r] == ["Mishnah", "Mishnah", "Bavli", "Mishneh Torah"]
    assert [x["ref"] for x in r][:2] == ["Mishnah Berakhot 1:1", "Mishnah Berakhot 4:1"]
    # Genesis 1:1 (rank 8) and the commentary (rank 7) are outside the pool of 6
    assert not {"Tanakh", "Torah commentary"} & {x["layer"] for x in r}


def test_works_filter_and_exclude():
    m = _module()
    ix = _index(m, ROWS, SCORES)
    assert {x["work"] for x in ix.search("q", works=["Bavli"])} == {"Bavli"}
    assert "Berakhot 2b:8" not in [x["id"] for x in ix.search("q", exclude=["Berakhot 2b:8"])]


def test_short_passages_only_when_asked():
    """Rows from n_main on are the short part (2026-12-03): left out by default, searched with short=True, and
    merged into the printed Mishnah in reading order (the main part's order + their `pos`)."""
    m = _module()
    rows = [r for r in ROWS if r[0] != "Berakhot 2a:2"] + [("Berakhot 2a:2", "Bavli", ["Mishnah Berakhot 1:1"])]
    scores = [0.65, 0.58, 0.57, 0.45, 0.54, 0.30, 0.10, 0.70]  # the short line scores highest
    ix = _index(m, rows, scores)
    ix.n_main = len(rows) - 1
    ix._row = {"Berakhot 2a:1": 2, "Berakhot 2a:2": 3}  # reading order: 2a:1 before 2a:2
    off = ix.search("q", k=10)
    assert all(not x["short"] for x in off) and "Berakhot 2a:2" not in [x["id"] for x in off]
    assert all(x["short"] is False for x in ix.search("q", k=10, merge_mishnah=False))
    on = ix.search("q", k=10, merge_mishnah=False, short=True)
    assert on[0]["id"] == "Berakhot 2a:2" and on[0]["short"] and not on[1]["short"]
    merged = ix.search("q", k=10, short=True)
    hit = merged[0]
    assert hit["ref"] == "Mishnah Berakhot 1:1" and hit["id"] == "Berakhot 2a:2"
    assert hit["printed_in"] == ["Berakhot 2a:1", "Berakhot 2a:2"]


def test_index_without_short_part_ignores_short():
    m = _module()
    ix = _index(m, ROWS, SCORES)
    ix.load_short = lambda: False
    assert [x["id"] for x in ix.search("q", short=True)] == [x["id"] for x in ix.search("q")]


def test_short_part_fits_the_main_part():
    """The built short part: disjoint from the main part, positions fill the reading order of both exactly."""
    d = ROOT / "artifacts/index_build"
    if not (d / "short/passages.parquet").exists():
        pytest.skip("short part not built")
    main = pl.read_parquet(d / "passages.parquet", columns=["id", "work"])
    s = pl.read_parquet(d / "short/passages.parquet", columns=["id", "work", "he", "pos"])
    assert not set(main["id"]) & set(s["id"])
    assert s["pos"].is_unique().all() and s["pos"].min() >= 0 and s["pos"].max() < main.height + s.height
    assert (s["he"].str.len_chars() < 50).all() and "Tanakh" not in set(s["work"])
    for k in ("0.6b", "1.7b", "14b"):
        f = d / "short" / k / "embeddings.npy"
        if f.exists():
            assert np.load(f, mmap_mode="r").shape[0] == s.height


def test_join_refs():
    m = _module()
    assert m._join_refs(["Mishnah Makkot 1:7", "Mishnah Makkot 1:8"]) == "Mishnah Makkot 1:7-8"
    assert m._join_refs(["Mishnah Berakhot 2:1", "Mishnah Berakhot 3:1"]) == "Mishnah Berakhot 2:1-3:1"
    assert m._join_refs(["Mishnah Berakhot 1:1"]) == "Mishnah Berakhot 1:1"


@pytest.mark.parametrize("idx", ["demo/index", "release/space/index", "release/datasets/ein-mishpat-ai-index",
                                 "artifacts/index_build/short", "release/datasets/ein-mishpat-ai-index/short"])
def test_index_licences(idx):
    f = ROOT / idx / "passages.parquet"
    if not f.exists():
        pytest.skip(f"{idx} not built")
    p = pl.read_parquet(f, columns=["license_he", "license_en", "en"])
    allowed = {"public_domain", "cc0", "cc_by", "cc_by_sa", "unknown"}  # "unknown": Hebrew of 1,307 commentaries (+184 in short/)
    assert set(p["license_he"].unique().to_list()) <= allowed
    en = p.filter(pl.col("en").is_not_null())
    assert set(en["license_en"].unique().to_list()) <= allowed - {"unknown"}  # no "unknown" English is shown
