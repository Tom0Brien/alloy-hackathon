"""The scene-fixing agent: Claude with render/compare/edit/validate tools, run until the scene passes.

Claude sees the reconstruction the way a person would (side-by-side renders against the real video,
close-ups of each object) plus the machine checks, and edits the scene spec. It can also read and
edit scene/scene.json directly with the file tools, which is handy for bulk edits. URDF/MJCF are
regenerated from the spec on every `validate`, so they are never hand-edited.
"""

from __future__ import annotations

import asyncio
import json
import time

from realsim.agent.tools import SceneTools, mcp_server
from realsim.project import Run, write_json

SYSTEM_PROMPT = """\
You are a simulation engineer turning a rough 3D reconstruction of a real room into a clean,
physically valid MuJoCo scene that a robot will manipulate. The scene was reconstructed from a phone
video. Your tools render the simulation from the exact camera poses of the video, so you can compare
the sim against reality frame by frame.

Goals, in priority order:
1. Physically valid: compiles; nothing interpenetrates; every dynamic object rests stably on its
   support (validate's settle test); masses and frictions are plausible for what the object is.
2. Faithful: every real object on the work surface exists once, at the right place, size and yaw;
   nothing exists that is not in the video (remove reconstruction artefacts, merge an object that was
   split in two, split two touching objects that were merged — use add/remove/update for that).
3. Useful for manipulation: each object has a short, specific `label` ("red soda can", "ceramic mug");
   `role` is dynamic for movable items and static for furniture and heavy things; `graspable` is true
   only if a parallel gripper with 8 cm max opening could pick it; collision is a primitive (box,
   cylinder) when that is a good fit, because primitives grasp more stably than meshes.

How to work:
- Start with scene_summary, then render_compare (a few views spread around the capture).
- For each object, view_object to identify it, then set label, mass (realistic: an empty soda can
  0.015 kg, full 0.37 kg; a cereal box ~0.4 kg; a mug ~0.3 kg; a hardback book ~0.8 kg) and friction.
- Use render_compare with show_collision=true to check collision shapes against the video.
- Batch related edits, then call validate. Read its issues; fix them; validate again.
- Do not chase small PSNR changes: photometric differences from lighting are expected. Silhouette IoU
  below ~0.7, settle-test motion, interpenetration and missing/extra objects are what matter.
- Never edit files under scene/urdf or scene/scene.xml: they are regenerated from scene/scene.json.
- When validate reports no issues and the renders match, call finish with a short summary of what you
  changed and anything a human should double-check (e.g. masses you could only guess).
"""


async def _run(run: Run, model: str, max_turns: int, budget_usd: float | None) -> dict:
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, TextBlock, ToolUseBlock, query

    tools = SceneTools(run)
    tools.validate(render=True)              # fresh report for the first summary
    server, tool_names = mcp_server(tools)
    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        model=model,
        mcp_servers={"scene": server},
        allowed_tools=tool_names + ["Read", "Edit", "Glob"],
        disallowed_tools=["Bash", "WebFetch", "WebSearch", "Write"],
        permission_mode="acceptEdits",
        cwd=str(run.root),
        max_turns=max_turns,
        max_budget_usd=budget_usd,
    )
    transcript = run.agent / f"transcript_{int(time.time())}.jsonl"
    prompt = ("Fix this scene. The spec is scene/scene.json, the reconstruction report is "
              "scene/report.json, and build notes are in scene/build_log.json. Start with scene_summary.")
    result = {}
    with open(transcript, "w") as log:
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        log.write(json.dumps({"type": "text", "text": block.text}) + "\n")
                    elif isinstance(block, ToolUseBlock):
                        log.write(json.dumps({"type": "tool", "name": block.name, "input": block.input}) + "\n")
                log.flush()
            elif isinstance(message, ResultMessage):
                result = {"turns": message.num_turns, "cost_usd": message.total_cost_usd,
                          "is_error": message.is_error}
    final = tools.validate(render=True)
    out = {"finished": tools.finished, "result": result, "final": final, "transcript": str(transcript)}
    write_json(run.agent / "result.json", out)
    return out


def run_agent(run: Run, model: str = "claude-opus-5-5", max_turns: int = 60,
              budget_usd: float | None = 5.0) -> dict:
    return asyncio.run(_run(run, model, max_turns, budget_usd))
