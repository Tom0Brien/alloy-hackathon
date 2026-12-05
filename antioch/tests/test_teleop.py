import json
import socket
import time

import numpy as np
import pytest

from so101.episodes import Episodes, load_episode
from so101.recording import KEYS, UNITS
from so101.transport import MAX_LINE, TeleopServer

HEADER = {"protocol": "alloy-so101-v1", "units": UNITS, "keys": list(KEYS), "source": "synthetic"}


def send(sock, row):
    sock.sendall(json.dumps(row).encode() + b"\n")


def connect(server):
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=2)
    send(sock, HEADER)
    assert json.loads(sock.recv(256))["ack"] is True
    return sock


def wait_for(predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("server did not reach expected state")
        time.sleep(0.005)


def test_connection_needs_new_handshake_and_disconnect_invalidates_target():
    with TeleopServer(0, "127.0.0.1") as server:
        with connect(server) as sock:
            send(sock, {"seq": 0, **dict.fromkeys(KEYS, 0)})
            wait_for(lambda: server.frames == 1)
            assert server.snapshot()[0] == dict.fromkeys(KEYS, 0)
        wait_for(lambda: server.latest is None)
        with socket.create_connection(("127.0.0.1", server.port), timeout=2) as sock:
            send(sock, {"seq": 1, **dict.fromkeys(KEYS, 0)})
            wait_for(lambda: server.rejected == 1)
        assert server.frames == 1


def test_explicit_save_survives_disconnect_but_not_a_new_connection():
    with TeleopServer(0, "127.0.0.1") as server:
        with connect(server) as sock:
            send(sock, {"cmd": "save"})
            wait_for(lambda: len(server.commands) == 1)
        wait_for(lambda: server.source is None)
        assert server.snapshot()[2] == ["save"]
        with connect(server) as sock:
            send(sock, {"cmd": "reset"})
            wait_for(lambda: len(server.commands) == 1)
        with connect(server):
            assert server.snapshot()[2] == []


@pytest.mark.parametrize("bad", ["nan", "sequence", "oversized", "array"])
def test_protocol_rejects_malformed_or_replayed_commands(bad):
    with TeleopServer(0, "127.0.0.1") as server, connect(server) as sock:
        frame = {"seq": 0, **dict.fromkeys(KEYS, 0)}
        send(sock, frame)
        wait_for(lambda: server.frames == 1)
        if bad == "nan":
            send(sock, {**frame, "seq": 1, KEYS[0]: float("nan")})
        elif bad == "sequence":
            send(sock, frame)
        elif bad == "oversized":
            sock.sendall(b"x" * (MAX_LINE + 1))
        else:
            send(sock, [])
        wait_for(lambda: server.rejected == 1)
        assert server.latest is None


def test_episode_keeps_pre_action_state_and_reset_discards_partial(tmp_path):
    episodes = Episodes(tmp_path, {"asset": "test", "version": "v1", "fps": 30})
    episodes.start("physical-leader")
    for i in range(3):
        episodes.add(np.zeros(6), np.ones(6), [1, 2, 3], i / 30, i / 20)
    saved = episodes.finish(save=True)
    data, metadata = load_episode(saved)
    assert np.all(data["state"] == 0) and np.all(data["action"] == 1)
    assert metadata["source"] == "physical-leader"
    assert metadata["success"].startswith("unlabelled")
    episodes.start("synthetic")
    episodes.add(np.zeros(6), np.ones(6), [0, 0, 0], 0, 0)
    assert episodes.finish(save=False) is None
    assert len(list(tmp_path.glob("*.npz"))) == 1
