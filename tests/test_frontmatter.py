from contextlib import closing
import sqlite3

import pytest

from conftest import run_cli
from kbindex.search import Searcher


def index_notes(corpus, tmp_path, docs):
    notes = corpus / "docs" / "notes"
    for path, text in docs.items():
        file = notes / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    assert run_cli("--config", str(corpus / "sources.example.yaml"), "--db", str(out / "work.db"), "index") == 0
    return out / "index.db"


def test_frontmatter_weights_both_rrf_legs_before_top_k(corpus, tmp_path, monkeypatch):
    types = {
        "team/logs/history.md": "fact",
        "logs/root.md": "log",
        "history.md": "log",
        "team/logs/untagged.md": None,
        "logs.md": "todo",
        "fact.md": "fact",
        "guide.md": "guide",
        "index.md": "index",
    }
    body = "# Results\n\nCommon needle for controlled ranking and chunk-level metadata."
    db = index_notes(corpus, tmp_path, {
        path: (f"---\ntype: {kind}\n---\n\n" if kind else "") + body for path, kind in types.items()
    })
    with closing(sqlite3.connect(db)) as connection:
        ids = dict(connection.execute("select path, id from chunks where repo='notes' and depth=1"))
    searcher = Searcher(db)
    candidates = [(ids[path], 1.0) for path in types]
    monkeypatch.setattr(searcher, "vector_leg", lambda *_: candidates)
    monkeypatch.setattr(searcher, "bm25_leg", lambda *_: candidates)

    hits = searcher.search("common needle", k=8)["hits"]
    assert [hit["path"] for hit in hits] == [
        "fact.md", "guide.md", "index.md", "logs.md",
        "team/logs/history.md", "logs/root.md", "history.md", "team/logs/untagged.md",
    ]
    assert searcher.search("common needle", k=1)["hits"][0]["path"] == "fact.md"
    weights = [0.85, 0.85, 0.85, 0.85, 1.0, 1.2, 1.2, 1.2]
    scores = {path: round(2 * weight / (searcher.rrf_k + rank), 4)
              for rank, (path, weight) in enumerate(zip(types, weights), start=1)}
    assert {hit["path"]: hit["score"] for hit in hits} == scores


def test_frontmatter_status_weights_archived_and_deprecated(corpus, tmp_path, monkeypatch):
    docs = {
        "deprecated.md": "---\nstatus: deprecated\n---\n\n",
        "archived.md": "---\nstatus: archived\n---\n\n",
        "active.md": "---\nstatus: active\n---\n\n",
        "archived-fact.md": "---\ntype: fact\nstatus: archived\n---\n\n",
        "active-fact.md": "---\ntype: fact\nstatus: active\n---\n\n",
    }
    body = "# Results\n\nCommon status needle for controlled ranking."
    db = index_notes(corpus, tmp_path, {path: header + body for path, header in docs.items()})
    with closing(sqlite3.connect(db)) as connection:
        ids = dict(connection.execute("select path, id from chunks where repo='notes' and depth=1"))
    searcher = Searcher(db)
    candidates = [(ids[path], 1.0) for path in docs]
    monkeypatch.setattr(searcher, "vector_leg", lambda *_: candidates)
    monkeypatch.setattr(searcher, "bm25_leg", lambda *_: candidates)

    hits = searcher.search("common status needle", k=5)["hits"]
    assert [hit["path"] for hit in hits] == [
        "active-fact.md", "archived-fact.md", "active.md", "archived.md", "deprecated.md",
    ]
    weights = [0.6, 0.85, 1.0, 1.2 * 0.85, 1.2]
    scores = {path: round(2 * weight / (searcher.rrf_k + rank), 4)
              for rank, (path, weight) in enumerate(zip(docs, weights), start=1)}
    assert {hit["path"]: hit["score"] for hit in hits} == scores
    statuses = {hit["path"]: hit.get("doc_status") for hit in hits}
    assert statuses == {
        "active-fact.md": None,
        "archived-fact.md": "archived",
        "active.md": None,
        "archived.md": "archived",
        "deprecated.md": "deprecated",
    }


@pytest.mark.parametrize("header,expected", [
    ("---\nupdated: 2026-12-08\n---\n", "2026-12-08"),
    ("\ufeff---\n# YAML heading-like comment\n" + "padding: " + "x" * 1400
     + "\nupdated: '2026-11-22' # verified\n...\n", "2026-11-22"),
    ("Introductory body text that is long enough to form a preamble.\n\n"
     "---\ntype: fact\nupdated: 2026-12-08\n---\n", None),
    ("---\nmetadata:\n  type: fact\n  updated: 2026-12-08\n---\n", None),
    ("---\ntype: fact\nupdated: 2026-12-08\n", None),
])
def test_updated_on_all_read_surfaces(corpus, tmp_path, header, expected):
    db = index_notes(corpus, tmp_path, {
        "fixture.md": header + "\n# Detail\n\nA distinct marker fixtureword occurs in this body section."
    })
    searcher = Searcher(db)
    hits = searcher.search("fixtureword", repos=["notes"], k=5)["hits"]
    results = [
        next(hit for hit in hits if hit["path"] == "fixture.md" and hit["heading"].endswith("Detail")),
        searcher.grep("fixtureword", repos=["notes"])["matches"][0],
        searcher.read_doc("fixture.md", repo="notes", max_chars=1),
    ]
    for result in results:
        if expected is None:
            assert "updated" not in result
        else:
            assert result["updated"] == expected


def test_updated_from_older_index_with_split_preamble(corpus, tmp_path):
    db = index_notes(corpus, tmp_path, {
        "legacy.md": "---\nupdated: 2026-11-22\n---\n\n# Detail\n\nA long enough legacy body containing legacyword."
    })
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("update chunks set text=? where path='legacy.md' and ord=0", ("---\ntype: fact",))
        connection.execute("update chunks set ord=2 where path='legacy.md' and ord=1")
        connection.execute(
            "insert into chunks(repo, domain, path, ord, heading, text, hash, depth) "
            "values ('notes', 'personal', 'legacy.md', 1, 'legacy > (preamble)', ?, 'legacy-piece', 0)",
            ("updated: 2026-11-22\n---",),
        )
    assert Searcher(db).read_doc("legacy.md", repo="notes")["updated"] == "2026-11-22"
