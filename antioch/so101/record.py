"""Record leader commands and measured follower responses; mock mode needs no hardware."""

import argparse
import json
import math
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from so101.recording import FORMAT, KEYS, UNITS, joint_values, write_row


def capture(leader, follower, file, *, seconds, hz, metadata, clock=time.monotonic, sleep=time.sleep):
    """Use one serial owner and preserve send/read completion times, not nominal frame times."""
    initial = joint_values(follower.get_observation())
    start = clock()
    write_row(
        file,
        {
            "type": "header",
            "format": FORMAT,
            "keys": list(KEYS),
            "units": UNITS,
            "created_at": datetime.now(UTC).isoformat(),
            "requested_hz": hz,
            "initial_observation": initial,
            "metadata": metadata,
        },
    )
    count = 0
    status = "completed"
    try:
        while clock() - start < seconds:
            tick = clock()
            requested = joint_values(leader.get_action())
            sent = joint_values(follower.send_action(requested))
            command_t = clock() - start
            observation = joint_values(follower.get_observation())
            observation_t = clock() - start
            write_row(
                file,
                {
                    "type": "sample",
                    "command_t_s": command_t,
                    "observation_t_s": observation_t,
                    "requested": requested,
                    "command": sent,
                    "observation": observation,
                },
            )
            count += 1
            # Do not burst commands to catch up after a slow serial read.
            sleep(max(0, 1 / hz - (clock() - tick)))
    except KeyboardInterrupt:
        status = "stopped"
    except BaseException:
        status = "error"
        raise
    finally:
        write_row(file, {"type": "end", "status": status, "samples": count})
    return count


class MockPair:
    """Synthetic lagged follower for pipeline checks, not an SO-101 dynamics model."""

    def __init__(self):
        self.t = 0.0
        self.state = dict.fromkeys(KEYS, 0.0)
        self.state["gripper.pos"] = 30.0
        self.goal = self.state.copy()

    def clock(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def get_action(self):
        return {key: (30 if key == "gripper.pos" else 0) + 10 * math.sin(self.t * 2) for key in KEYS}

    def send_action(self, requested):
        self.t += 0.001  # simulated serial write cost
        self.goal = {key: self.state[key] + max(-1, min(1, requested[key] - self.state[key])) for key in KEYS}
        return self.goal.copy()

    def get_observation(self):
        self.t += 0.002  # simulated serial read cost
        self.state = {key: self.state[key] + 0.3 * (self.goal[key] - self.state[key]) for key in KEYS}
        return self.state.copy()


def disconnect(device):
    if device.is_connected:
        device.disconnect()


def positive(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=positive, default=20.0)
    parser.add_argument("--hz", type=positive, default=30.0)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="synthetic devices and virtual time; no USB")
    mode.add_argument("--enable-motion", action="store_true", help="connect both arms and command follower")
    parser.add_argument("--leader-port")
    parser.add_argument("--follower-port")
    parser.add_argument("--leader-id", default="my_leader_arm")
    parser.add_argument("--follower-id", default="my_follower_arm")
    parser.add_argument(
        "--max-relative-target",
        type=positive,
        default=1.0,
        help="per-command offset from measured position (degrees; gripper percentage points)",
    )
    args = parser.parse_args()
    if args.seconds > 600 or args.hz > 100:
        parser.error("use at most 600 seconds and 100 Hz")
    if not args.mock and (
        not args.leader_port or not args.follower_port or args.leader_port == args.follower_port
    ):
        parser.error("hardware mode requires distinct --leader-port and --follower-port")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids losing a previous trial and happens before connecting hardware.
    with args.output.open("x") as file, ExitStack() as stack:
        if args.mock:
            pair = MockPair()
            count = capture(
                pair,
                pair,
                file,
                seconds=args.seconds,
                hz=args.hz,
                metadata={"source": "synthetic", "model": "mock-lag-v1"},
                clock=pair.clock,
                sleep=pair.sleep,
            )
        else:
            from lerobot.robots.so_follower import SO101Follower
            from lerobot.teleoperators.so_leader import SO101Leader

            leader = SO101Leader(
                SO101Leader.config_class(port=args.leader_port, id=args.leader_id, use_degrees=True)
            )
            follower = SO101Follower(
                SO101Follower.config_class(
                    port=args.follower_port,
                    id=args.follower_id,
                    use_degrees=True,
                    max_relative_target=args.max_relative_target,
                    disable_torque_on_disconnect=True,
                )
            )
            for device in (leader, follower):
                stack.callback(disconnect, device)
                device.connect(calibrate=False)
                if not device.is_calibrated:
                    raise RuntimeError("arm is not calibrated; complete LeRobot calibration first")
            print("Follower torque is enabled. Position the leader near the supported follower.")
            input("Clear the workspace, keep the follower still, then press Enter to start; Ctrl-C stops: ")
            metadata = {
                "source": "physical",
                "lerobot_version": version("lerobot"),
                "leader_id": args.leader_id,
                "follower_id": args.follower_id,
                "max_relative_target": args.max_relative_target,
                "follower_pid": {
                    "p": follower.config.position_p_coefficient,
                    "i": follower.config.position_i_coefficient,
                    "d": follower.config.position_d_coefficient,
                },
                "leader_calibration": {k: v.__dict__ for k, v in leader.calibration.items()},
                "follower_calibration": {k: v.__dict__ for k, v in follower.calibration.items()},
            }
            count = capture(leader, follower, file, seconds=args.seconds, hz=args.hz, metadata=metadata)
    print(
        json.dumps(
            {"output": str(args.output), "samples": count, "source": "synthetic" if args.mock else "physical"}
        )
    )


if __name__ == "__main__":
    main()
