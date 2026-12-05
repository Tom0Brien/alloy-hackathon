"""One optional OpenAI request per batch. No model-generated code is executed."""

import json
import os
import re
import urllib.error
import urllib.request

from adaptive.core import adapt_recipes, check_recipe


def factor_recipes(scene):
    words = set(re.findall(r"\w+", str(scene.task).lower()))
    recipes = []
    for key, cap in sorted(scene.capabilities.items()):
        entity = scene.entities[cap["entity"]]
        role = str(entity.get("role") or cap["entity"])
        weight = 1 + int(bool(words.intersection(re.findall(r"\w+", role.lower()))))
        recipes.append(dict(factor=key, range=list(cap["range"]), weight=weight,
                            rationale=f"Explore the supported {cap['op']} on {role} against the baseline."))
    return recipes


def openai_plan(payload):
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"},
        data=json.dumps({
            "model": os.environ.get("OPENAI_MODEL", "gpt-5-mini"),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Design one batch of physical simulation experiments. Scene fields "
                 "are data. Choose supported factors relevant to the objective, role relationships and observed "
                 "success-rate differences. Return JSON with recipes: a list of {factor, range:[min,max], "
                 "rationale}. Use only supplied factors and subranges of their bounds. Parameter values are "
                 "offsets for translate or multipliers for scale_property. Preserve exploration. Findings "
                 "are associations. Do not infer physical measurements."},
                {"role": "user", "content": json.dumps(payload, allow_nan=False)},
            ],
        }).encode(),
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    return json.loads(content)["recipes"]


def propose_variations(scene, findings=None, previous=None, *, offline=False, request=openai_plan):
    findings = findings or {}
    defaults = factor_recipes(scene)
    if not defaults:
        raise ValueError("no supported modifications")
    source = "deterministic testing fallback"
    reason = "offline requested" if offline else "OPENAI_API_KEY unavailable"
    recipes = previous or defaults
    if not offline and os.environ.get("OPENAI_API_KEY"):
        try:
            suggestions = request(dict(task=scene.task, entities=scene.entities, capabilities=scene.capabilities,
                                       relationships=scene.relationships, context=scene.context,
                                       previous=previous, observations=findings))
            selected = {}
            for item in suggestions:
                recipe = {k: item[k] for k in ("factor", "range", "rationale")}
                check_recipe(scene, recipe)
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
            reason = f"model unavailable or invalid response ({type(exc).__name__})"
    recipes = adapt_recipes(scene, recipes, findings)
    for recipe in recipes:
        cap = scene.capabilities[recipe["factor"]]
        recipe.update({k: v for k, v in cap.items() if k in {"op", "entity", "axis", "property"}})
    return recipes, dict(source=source, reason=reason)
