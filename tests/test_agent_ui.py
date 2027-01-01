from __future__ import annotations

import runpy
from pathlib import Path


_UI = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "horizonkv_agent_ui.py")
)


def test_agent_ui_chunks_long_text_with_bounded_overlapping_chunks() -> None:
    chunk_text = _UI["_chunks"]
    chunk_size = _UI["_CHUNK_CHARS"]
    text = "0123456789\n" * 300

    chunks = chunk_text(text)

    assert len(chunks) > 1
    assert all(0 < len(chunk) <= chunk_size for chunk in chunks)
    assert chunks[0][-80:] in chunks[1]
    assert chunk_text(" \n\t ") == []


def test_agent_ui_keeps_model_indexes_separate_and_under_local_app_data(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    path = _UI["_index_directory"]("model-key")

    assert path == tmp_path / "HorizonKV" / "agent-ui" / "model-key" / "retrieval.sqlite"
