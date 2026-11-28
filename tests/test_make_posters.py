"""make_posters.py tests — no real ffmpeg needed, we monkeypatch _run_ffmpeg."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import make_posters as mp


@pytest.fixture
def fake_outputs(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    (outputs / "sceneA").mkdir(parents=True)
    (outputs / "sceneB").mkdir(parents=True)
    (outputs / "sceneC_no_video").mkdir(parents=True)
    (outputs / "sceneA" / "orbit.mp4").write_bytes(b"MP4A")
    (outputs / "sceneB" / "orbit.mp4").write_bytes(b"MP4B")

    calls = []

    def fake_ffmpeg(ffmpeg, video, poster, frame, size):
        calls.append({
            "ffmpeg": ffmpeg, "video": str(video), "poster": str(poster),
            "frame": frame, "size": size,
        })
        Path(poster).write_bytes(b"FAKE-JPG-BYTES")
        return True, ""

    monkeypatch.setattr(mp, "_run_ffmpeg", fake_ffmpeg)
    return outputs, calls


def test_find_posters_skips_dirs_without_video(fake_outputs):
    outputs, _ = fake_outputs
    jobs = mp.find_posters(outputs)
    names = sorted(j.scene for j in jobs)
    assert names == ["sceneA", "sceneB"]
    for j in jobs:
        assert j.poster.name == "poster.jpg"


def test_make_posters_writes_all(fake_outputs):
    outputs, calls = fake_outputs
    jobs = mp.make_posters(str(outputs))
    assert len(jobs) == 2
    for j in jobs:
        assert j.ok
        assert j.poster.exists()
        assert not j.skipped
    # ffmpeg called once per scene, default frame=0
    assert len(calls) == 2
    assert all(c["frame"] == 0 for c in calls)


def test_make_posters_skips_existing(fake_outputs):
    outputs, calls = fake_outputs
    # Pre-populate one poster
    (outputs / "sceneA" / "poster.jpg").write_bytes(b"EXISTING")
    jobs = mp.make_posters(str(outputs))
    a = next(j for j in jobs if j.scene == "sceneA")
    b = next(j for j in jobs if j.scene == "sceneB")
    assert a.skipped and a.ok
    assert not b.skipped and b.ok
    # Only sceneB extracted
    assert len(calls) == 1
    assert calls[0]["poster"].endswith("sceneB/poster.jpg")


def test_make_posters_force_overwrites(fake_outputs):
    outputs, calls = fake_outputs
    (outputs / "sceneA" / "poster.jpg").write_bytes(b"OLD")
    mp.make_posters(str(outputs), force=True)
    # Both scenes get re-extracted
    assert len(calls) == 2
    # Content replaced by fake ffmpeg
    assert (outputs / "sceneA" / "poster.jpg").read_bytes() == b"FAKE-JPG-BYTES"


def test_make_posters_single_scene(fake_outputs):
    outputs, calls = fake_outputs
    jobs = mp.make_posters(str(outputs), scene="sceneB")
    assert len(jobs) == 1
    assert jobs[0].scene == "sceneB"
    assert len(calls) == 1


def test_make_posters_reports_failure(fake_outputs, monkeypatch):
    outputs, _ = fake_outputs

    def failing_ffmpeg(ffmpeg, video, poster, frame, size):
        return False, "codec not found"

    monkeypatch.setattr(mp, "_run_ffmpeg", failing_ffmpeg)
    jobs = mp.make_posters(str(outputs))
    for j in jobs:
        assert not j.ok
        assert "codec" in j.stderr_tail
        assert not j.poster.exists()
