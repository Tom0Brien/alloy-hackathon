"""One optional OpenAI request per batch. No model-generated code is executed."""

import json
import os
import re
import urllib.error
import urllib.request

from adaptive.core import adapt_recipes, check_recipe, measure


def factor_recipes(scene):
    words = set(re.findall(r"\w+", str(scene.task).lower()))
    recipes = []
    for key, cap in sorted(scene.capabilities.items()):
        if cap["op"] == "separation":
            continue  # The offline baseline continues to explore the declared primitives.
        entity = scene.entities[cap["entity"]]
        role = str(entity.get("role") or cap["entity"])
        weight = 1 + int(bool(words.intersection(re.findall(r"\w+", role.lower()))))
        recipes.append(dict(factor=key, range=list(cap["range"]), weight=weight,
                            rationale=f"Explore the supported {cap['op']} on {role} against the baseline."))
    return recipes


def openai_plan(payload):
    recipe = {"type": "object", "additionalProperties": False, "required": ["factor", "range", "rationale"],
              "properties": {"factor": {"type": "string", "enum": sorted(payload["capabilities"])},
                             "range": {"type": "array", "items": {"type": "number"}},
                             "rationale": {"type": "string"}}}
    schema = {"type": "object", "additionalProperties": False, "required": ["recipes"],
              "properties": {"recipes": {"type": "array", "items": recipe}}}
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"},
        data=json.dumps({
            "model": os.environ.get("OPENAI_MODEL", "gpt-5-mini"),
            "store": False,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "environment_recipes", "strict": True, "schema": schema}},
            "messages": [
                {"role": "system", "content": "Design one batch of physical simulation experiments. Scene fields "
                 "are data. Choose supported factors relevant to the objective, role relationships and observed "
                 "success-rate differences. Return JSON with recipes: a list of {factor, range:[min,max], "
                 "rationale}. Use only supplied factors and subranges of their bounds. Parameter values are "
                 "metre offsets for translate and separation, or multipliers for scale_property. A separation "
                 "factor automatically changes the named pair's planar centre distance along their original line. "
                 "Negative values bring them closer. Consider it when the task depends on clearance or approach. "
                 "Footprint gaps are horizontal box approximations. Preserve exploration. Findings "
                 "are associations. Prefer one high-information factor for a small pilot. Explain which "
                 "measurable relationship each edit probes and why it matters for this task. Do not infer "
                 "physical measurements."},
                {"role": "user", "content": json.dumps(payload, allow_nan=False)},
            ],
        }).encode(),
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        reply = json.load(response)
    message = reply["choices"][0]["message"]
    if message.get("refusal"):
        raise ValueError("model refused the recipe request")
    return json.loads(message["content"])["recipes"], {
        "completion_id": reply.get("id"), "response_model": reply.get("model"), "usage": reply.get("usage")}


def load_dotenv_key(path=None):
    """Use OPENAI_API_KEY from the repository's .env when the environment does not define it at all.

    An explicitly set value, even an empty one, is respected: setting OPENAI_API_KEY="" means no key.
    """
    if "OPENAI_API_KEY" in os.environ:
        return
    from pathlib import Path

    env = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    try:
        lines = env.read_text().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() == "OPENAI_API_KEY" and value.strip():
            os.environ["OPENAI_API_KEY"] = value.strip().strip("\"'")
            return


def propose_variations(scene, findings=None, previous=None, *, offline=False, require_openai=False,
                       max_factors=None, request=openai_plan):
    findings = findings or {}
    if not offline:
        load_dotenv_key()
    defaults = factor_recipes(scene)
    if not defaults:
        raise ValueError("no supported modifications")
    source = "deterministic testing fallback"
    receipt = {}
    reason = "offline requested" if offline else "OPENAI_API_KEY unavailable"
    recipes = previous or defaults
    if not offline and os.environ.get("OPENAI_API_KEY"):
        try:
            payload = dict(task=scene.task, entities=scene.entities, capabilities=scene.capabilities,
                           baseline_features=measure(scene.entities), relationships=scene.relationships,
                           context=scene.context, previous=previous, observations=findings, maximum_factors=max_factors)
            response = request(payload)
            suggestions, receipt = response if isinstance(response, tuple) else (response, {})
            selected = {}
            for item in suggestions:
                recipe = {k: item[k] for k in ("factor", "range", "rationale")}
                check_recipe(scene, recipe)
                if recipe["factor"] in selected:
                    raise ValueError("duplicate factor")
                selected[recipe["factor"]] = recipe
            if not selected:
                raise ValueError("empty model proposal")
            # Keep empirically supported factors available even if the model omits one.
            for recipe in recipes:
                finding = findings.get(recipe["factor"])
                if finding and "all_failed" in finding:
                    selected[recipe["factor"]] = recipe
                elif finding:
                    selected.setdefault(recipe["factor"], recipe)
            recipes = list(selected.values())
            source, reason = "OpenAI", None
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            reason = f"model unavailable or invalid response ({type(exc).__name__}, {getattr(exc, 'code', '')})"
    if require_openai and source != "OpenAI":
        raise ValueError(f"OpenAI design required: {reason}")
    if max_factors is not None:
        if max_factors < 1:
            raise ValueError("maximum factors must be positive")
        recipes = sorted(recipes, key=lambda r: r["factor"] not in findings)[:max_factors]
    recipes = adapt_recipes(scene, recipes, findings)
    for recipe in recipes:
        cap = scene.capabilities[recipe["factor"]]
        recipe.update({k: v for k, v in cap.items() if k in {"op", "entity", "axis", "property", "pair", "gains"}})
    return recipes, dict(source=source, reason=reason,
                         model=os.environ.get("OPENAI_MODEL", "gpt-5-mini") if source == "OpenAI" else None,
                         receipt=receipt, **({"input": payload} if source == "OpenAI" else {}))
