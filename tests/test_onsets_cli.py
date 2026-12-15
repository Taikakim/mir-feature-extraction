# Owner: WINTERMUTE (created 2026-12-15)
"""The single-folder mode of rhythm/onsets.py writes into that folder's own .INFO."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SRC = Path(__file__).resolve().parent.parent / "src"


def test_single_folder_mode_writes_the_tracks_info(tmp_path):
    track = tmp_path / "Some Track"
    track.mkdir()
    sr = 22050
    audio = np.zeros(sr * 4, dtype=np.float32)
    audio[::sr // 2] = 0.9                      # a click twice a second
    sf.write(track / "full_mix.flac", audio, sr)

    run = subprocess.run([sys.executable, str(SRC / "rhythm" / "onsets.py"), str(track), "--no-save-onsets"],
                         capture_output=True, text=True)

    assert run.returncode == 0, run.stderr
    info = json.loads((track / "Some Track.INFO").read_text())
    assert info["onset_density"] > 0
    assert not list(tmp_path.glob("*.INFO"))
