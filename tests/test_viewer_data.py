"""The web viewer shows recordings, so a recording has to say what really happened."""
import base64
import functools
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from nbv_wildlife.episode import run_episode
from nbv_wildlife.occupancy import OCC
from nbv_wildlife.recording import Recorder, contact_sheet, encode_belief, world_payload

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


def test_recording_matches_the_run_and_does_not_change_it(small_world, small_cfg):
    steps, frames, maps, sims = [], [], [], []
    rec = Recorder(small_world, lambda p, f, b: (steps.append(p), frames.append(f), maps.append(b)))

    def on_step(sim, obs, oracle, row):
        rec.step(sim, obs, oracle, row)
        sims.append(sim)

    watched = run_episode(small_world, small_cfg, "proposed_nbv", 3, on_step=on_step)
    alone = run_episode(small_world, small_cfg, "proposed_nbv", 3)
    assert watched["trajectory"] == alone["trajectory"]
    assert len(steps) == len(frames) == len(maps) == len(watched["history"])
    assert [s["tp"] for s in steps] == [h["tp"] for h in watched["history"]]
    assert np.allclose([s["at"] for s in steps], watched["trajectory"], atol=0.006)
    assert all(len(s["found"]) == s["tp"] for s in steps)
    # each step lists only newly mapped voxels, and together they are the drone's final map
    voxels = np.concatenate([np.frombuffer(base64.b64decode(s["voxels"]), np.uint8).reshape(-1, 3) for s in steps])
    assert len(np.unique(voxels, axis=0)) == len(voxels) == (sims[-1].occ.grid == OCC).sum()
    json.dumps([world_payload(small_world, small_cfg), steps])


def test_belief_encoding_keeps_unseen_and_empty_apart():
    unseen, empty, likely = encode_belief(np.array([0.03, 0.002, 0.9]))
    assert int(unseen) - int(empty) > 30 and likely > 240


def test_contact_sheet_layout():
    images = [np.full((2, 3), i, np.uint8) for i in range(8)]
    sheet = contact_sheet(images, columns=6)
    assert sheet.shape == (4, 18) and sheet[0, 15] == 5 and sheet[2, 3] == 7


@pytest.fixture(scope="module")
def live():
    import live_viewer
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(live_viewer.Handler, directory=str(ROOT / "web")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


def test_live_viewer_streams_a_run(live):
    assert json.load(urllib.request.urlopen(live + "api/ping")) == {"live": True}
    world = json.load(urllib.request.urlopen(live + "api/world?seed=5&scenario=walking"))
    assert world["moving"] and len(world["animals"]) == 16 and len(world["trees"]) == 288
    with urllib.request.urlopen(live + "api/run?seed=5&scenario=walking&method=grid") as r:
        assert r.readline() == b"event: step\n"
        step = json.loads(r.readline()[6:])
    assert step["photo"].startswith("data:image/webp") and len(base64.b64decode(step["belief"])) == 6400
    assert len(step["animals"]) == 16


@pytest.mark.parametrize("query", ["seed=-1", "seed=abc", "scenario=../x", "method=nope"])
def test_live_viewer_rejects_bad_requests(live, query):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(live + "api/run?" + query)
    assert e.value.code == 400


def test_website_has_every_world_it_lists():
    index = json.loads((ROOT / "web" / "data" / "index.json").read_text())
    for w in index["worlds"]:
        folder = ROOT / "web" / "data" / f"{w['scenario']}-{w['seed']}"
        found = json.loads((folder / "world.json").read_text())["found"]
        for method, curve in found.items():
            assert [s["tp"] for s in json.loads((folder / f"{method}.json").read_text())] == curve
            assert (folder / f"{method}-photos.webp").exists() and (folder / f"{method}-belief.webp").exists()
