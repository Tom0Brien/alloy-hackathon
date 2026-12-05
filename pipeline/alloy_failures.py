"""Upload failed evaluations and keep Alloy's agent reply next to the run artifacts."""
import asyncio
try:
    import fcntl  # POSIX only; Windows runs one web app at a time, so no lock is needed there
except ImportError:
    fcntl = None
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from alloy import sql

from pipeline.alloy_export import _load_alloy_env, export_run, upload_mission

MCP_CONFIG = 'mcp_servers.alloy.url="https://aus.usealloy.ai/mcp"'


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def ready_file(key):
    deadline = time.monotonic() + 180
    _load_alloy_env()
    with sql.connect() as db:
        while time.monotonic() < deadline:
            row = db.fetchrow(
                "SELECT file_id, ingestion_status FROM alloy.mesh.file_list WHERE r2_key=$key AND NOT deleted",
                params={"key": sql.param.utf8(key)},
            )
            if row and row["ingestion_status"] == "ready":
                return row["file_id"]
            if row and row["ingestion_status"] == "failed":
                raise RuntimeError(f"Alloy ingestion failed for {key}")
            time.sleep(3)
    raise TimeoutError(f"Waiting for Alloy ingestion: {key}")


@asynccontextmanager
async def agent_client():
    """Use Codex's stored OAuth grant. The ephemeral thread only hosts direct MCP tool calls."""
    proc = await asyncio.create_subprocess_exec(
        "codex", "app-server", "-c", MCP_CONFIG, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=8 * 1024 * 1024,
    )
    sequence = 0

    async def request(method, params):
        nonlocal sequence
        sequence += 1
        proc.stdin.write(json.dumps({"id": sequence, "method": method, "params": params}).encode() + b"\n")
        await proc.stdin.drain()
        async with asyncio.timeout(120):
            while line := await proc.stdout.readline():
                msg = json.loads(line)
                if msg.get("id") == sequence and "method" not in msg:
                    if "error" in msg:
                        raise RuntimeError(msg["error"]["message"])
                    return msg["result"]
            raise RuntimeError("Codex MCP connection closed")

    try:
        await request("initialize", {"clientInfo": {"name": "desk-eval", "version": "1"},
                                     "capabilities": {"experimentalApi": True}})
        thread = await request("thread/start", {"ephemeral": True, "sandbox": "read-only"})
        thread_id = thread["thread"]["id"]

        async def call(tool, arguments):
            reply = await request("mcpServer/tool/call", {"threadId": thread_id, "server": "alloy",
                                                          "tool": tool, "arguments": arguments})
            if reply.get("isError"):
                raise RuntimeError(str(reply["content"])[:1200])
            return reply.get("structuredContent") or json.loads(reply["content"][0]["text"])

        yield call
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


async def diagnose(state, receipt, output):
    async with agent_client() as call, asyncio.timeout(600):
        if not state.get("conversation_id"):
            reply = await call("ask_alloy", {"question": (
                f"Why did this Antioch desk evaluation fail? Use only /result data.result_json in Storage "
                f"file_id {state['file_id']}, key {state['key']}. Identify each failed check and target, "
                "compare measurements with successful targets if available, and separate measured evidence "
                "from controller or environment hypotheses. Report if evidence is unavailable."
            )})
            if reply.get("conversation_id"):
                state["conversation_id"] = reply["conversation_id"]
                save(receipt, state)
        else:
            reply = {"status": "working"}
        while reply.get("status") in ("queued", "working"):
            result = await call("ask_alloy_result", {"conversation_ids": [state["conversation_id"]],
                                                      "progress_cursors": reply.get("progress_cursors")})
            if result.get("answers"):
                reply = result["answers"][0]
            elif result.get("waiting_on"):
                reply = {"status": "working", "progress_cursors": result.get("progress_cursors")}
            else:
                raise RuntimeError(f"No agent answer for conversation {state['conversation_id']}")
        if reply.get("status") != "answered" or not reply.get("answer"):
            raise RuntimeError(f"Agent returned {reply.get('status')}: {reply.get('message') or reply.get('error')}")
        save(output, {"file_id": state["file_id"], "key": state["key"], **reply})


def process_failures(invocation_dir: Path, summary: dict) -> bool:
    ok = True
    for run in summary["runs"]:
        if run["outcome"].lower().split(".")[-1] != "failed":
            continue
        directory = invocation_dir / run["run_id"]
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "alloy-upload.json"
        output = directory / "alloy-agent.json"
        with (directory / ".alloy.lock").open("a") as lock:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            state = {}
            try:
                if receipt.exists():
                    state = json.loads(receipt.read_text())
                if output.exists() and state.get("file_id") == json.loads(output.read_text())["file_id"]:
                    continue
                if not state.get("key"):
                    mission = export_run(directory, run, summary, directory / "alloy")
                    uploaded = upload_mission(mission)
                    state["key"] = uploaded["prefix"].rstrip("/") + "/run.mcap"
                    save(receipt, state)
                if not state.get("file_id"):
                    state["file_id"] = ready_file(state["key"])
                    save(receipt, state)
                asyncio.run(diagnose(state, receipt, output))
                state.pop("error", None)
                save(receipt, state)
                print(f"alloy   {output}")
            except Exception as exc:  # noqa: BLE001 - preserve each Antioch outcome on integration errors
                ok = False
                state["error"] = str(exc) or type(exc).__name__
                save(receipt, state)
                print(f"warning: Alloy follow-up for {run['run_id']}: {exc}", file=sys.stderr)
    return ok
