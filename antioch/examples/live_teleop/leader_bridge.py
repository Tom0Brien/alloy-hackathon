"""Stream a calibrated physical leader (or a labelled synthetic probe) to Antioch."""

import argparse
import json
import math
import select
import socket
import sys
import time
from contextlib import ExitStack

from so101.recording import KEYS, UNITS, joint_values


def connect_tcp(host, port, header, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sock = socket.socket()
        try:
            sock.settimeout(2)
            sock.connect((host, port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(json.dumps(header).encode() + b"\n")
            reply = b""
            while b"\n" not in reply:
                chunk = sock.recv(256)
                if not chunk or len(reply) > 1024:
                    raise OSError("missing or oversized acknowledgement")
                reply += chunk
            if json.loads(reply.split(b"\n", 1)[0]).get("ack") is not True:
                raise OSError("invalid acknowledgement")
            return sock
        except (OSError, ValueError):
            sock.close()
            time.sleep(0.25)
    raise TimeoutError("No scenario acknowledgement; check session ID, tunnel, and scenario output")


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="physical LEADER USB serial port")
    parser.add_argument("--id", default="my_leader_arm", help="existing LeRobot calibration ID")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--tcp-port", type=int, default=56321)
    parser.add_argument("--hz", type=positive, default=30)
    parser.add_argument("--mock", action="store_true", help="synthetic probe; no serial hardware")
    parser.add_argument("--seconds", type=positive, default=10, help="duration of synthetic probe")
    args = parser.parse_args()
    if args.hz > 60 or not 1024 <= args.tcp_port <= 65535:
        parser.error("use at most 60 Hz and a TCP port from 1024 to 65535")
    if not args.mock and not args.port:
        parser.error("physical mode requires --port; use lerobot-find-port to identify the leader")
    header = {
        "protocol": "alloy-so101-v1",
        "units": UNITS,
        "keys": list(KEYS),
        "source": "synthetic" if args.mock else "physical-leader",
        "hz": args.hz,
    }
    with ExitStack() as stack:
        if not args.mock:
            from lerobot.teleoperators.so_leader import SO101Leader

            leader = SO101Leader(SO101Leader.config_class(port=args.port, id=args.id, use_degrees=True))
            stack.callback(lambda: leader.disconnect() if leader.is_connected else None)
            leader.connect(calibrate=False)
            if not leader.is_calibrated:
                raise RuntimeError("calibrate the leader first with lerobot-calibrate")
        sock = stack.enter_context(connect_tcp(args.host, args.tcp_port, header))

        def send(row):
            sock.sendall(json.dumps(row, allow_nan=False).encode() + b"\n")

        if sys.stdin.isatty():
            import termios
            import tty

            old = termios.tcgetattr(sys.stdin)
            stack.callback(termios.tcsetattr, sys.stdin, termios.TCSADRAIN, old)
            tty.setcbreak(sys.stdin.fileno())
        print("Connected. b begin, e save, d discard, r reset cube, q quit. Ctrl-C disconnects.", flush=True)
        hotkeys = {"b": "start", "e": "save", "d": "discard", "r": "reset", "q": "stop"}
        start = time.monotonic()
        seq = 0
        mock_started = False
        try:
            while True:
                tick = time.monotonic()
                elapsed = tick - start
                if args.mock and elapsed >= args.seconds:
                    send({"cmd": "save"})
                    time.sleep(0.2)  # let the simulation consume save before disconnect/stop
                    send({"cmd": "stop"})
                    time.sleep(0.2)
                    break
                if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                    cmd = hotkeys.get(sys.stdin.read(1).lower())
                    if cmd:
                        send({"cmd": cmd})
                        print(f"\r{cmd}", flush=True)
                        if cmd == "stop":
                            time.sleep(0.2)
                            break
                if args.mock:
                    values = {key: (30 if key == "gripper.pos" else 5 * math.sin(elapsed)) for key in KEYS}
                else:
                    values = joint_values(leader.get_action())
                send({"seq": seq, **values})
                if args.mock and not mock_started and elapsed > 0.5:
                    send({"cmd": "start"})
                    mock_started = True
                seq += 1
                time.sleep(max(0, 1 / args.hz - (time.monotonic() - tick)))
        except KeyboardInterrupt:
            print("\nDisconnected; unfinished episode is discarded by the simulator.")


if __name__ == "__main__":
    main()
