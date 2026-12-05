"""Bounded, per-connection teleop protocol. No simulator or hardware imports."""

import json
import socket
import threading
import time
from collections import deque

from so101.recording import KEYS, UNITS, joint_values

MAX_LINE = 8192
COMMANDS = {"reset", "start", "save", "discard", "stop"}


class TeleopServer:
    def __init__(self, port=56321, host="0.0.0.0"):
        self.socket = socket.socket()
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((host, port))  # bind errors propagate to the scenario
        self.port = self.socket.getsockname()[1]
        self.socket.listen(1)
        self.socket.settimeout(0.2)
        self.lock = threading.Lock()
        self.latest = None
        self.received_at = 0.0
        self.commands = deque(maxlen=32)
        self.frames = 0
        self.connections = 0
        self.rejected = 0
        self.source = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=2)
        self.socket.close()

    def snapshot(self):
        with self.lock:
            commands = list(self.commands)
            self.commands.clear()
            return self.latest, self.received_at, commands, self.source, self.connections

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.socket.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(0.2)
                with self.lock:
                    self.connections += 1
                    self.latest = None
                    self.source = None
                    self.commands.clear()
                try:
                    self._connection(conn)
                except (OSError, ValueError, KeyError, TypeError):
                    with self.lock:
                        self.rejected += 1
                finally:
                    with self.lock:
                        self.latest = None
                        self.source = None

    def _connection(self, conn):
        buf = b""
        ready = False
        last_seq = -1
        while not self.stop.is_set():
            try:
                chunk = conn.recv(4096)
            except TimeoutError:
                continue
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if len(line) > MAX_LINE:
                    raise ValueError("oversized frame")
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("expected object")
                if not ready:
                    if (
                        row.get("protocol") != "alloy-so101-v1"
                        or row.get("units") != UNITS
                        or row.get("keys") != list(KEYS)
                        or row.get("source") not in {"physical-leader", "synthetic"}
                    ):
                        raise ValueError("invalid handshake")
                    with self.lock:
                        self.source = row["source"]
                    ready = True
                    conn.sendall(b'{"ack":true}\n')
                elif "cmd" in row:
                    if row["cmd"] not in COMMANDS:
                        raise ValueError("unknown command")
                    with self.lock:
                        if len(self.commands) == self.commands.maxlen:
                            raise ValueError("command queue full")
                        self.commands.append(row["cmd"])
                else:
                    seq = row.get("seq")
                    if type(seq) is not int or seq <= last_seq:
                        raise ValueError("sequence must increase")
                    values = joint_values(row)
                    last_seq = seq
                    with self.lock:
                        self.latest = values
                        self.received_at = time.monotonic()
                        self.frames += 1
            if len(buf) > MAX_LINE:
                raise ValueError("unterminated oversized frame")
