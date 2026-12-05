# Conceptual audit of small-budget discovery

## What the live cooling run established

The saved run records a live GPT-5-mini recipe for `processor.load`, with bounds 0.7–1.4 times an 18 W baseline and blower flow held at 4 L/s. The model provided a task-specific reason to isolate heat generation. Both editable properties and their admissible bounds had been declared in the input. The run demonstrated model selection and valid scene generation. No thermal response, shutdown time or reliability threshold was measured.

## Initial coverage

The previous sampler reserved one control and drew the other seven multipliers independently and uniformly. The realised range was 0.7178–1.3617. Four of eight scenes were within 1.5% of nominal, including the control. Independent continuous draws give essentially zero probability of hitting either exact endpoint.

Initial batches now retain the controls and distribute variation slots round-robin over the selected recipes. Within each recipe, two or more slots test its lower and upper bounds and reserve distinct equal-width strata for the remaining seeded draws. A single slot tests the endpoint farthest from nominal. Too many recipes for the budget will leave some untested; use one factor for an eight-trial sensitivity experiment. QA can reject an endpoint. The manifest records its requested value and rejection reason; the sampler then tries a valid replacement within its stratum before expanding the search. The reported extrema must always come from realised configurations.

Replaying the saved recipe and seed 1 produced multipliers 1.0000 (control), 0.7000, 0.8764, 0.9495, 1.0652, 1.1094, 1.2836 and 1.4000. The range now includes 12.6 W and 25.2 W. This comparison reuses the live recipe locally. Follow-ups and frozen randomisation comparisons continue to use procedural sampling. Boundary-enriched batches belong in stress evaluation.

## Semantic discovery and its limits

Previously, the model could select a declared edit such as one target's X displacement. The outcome analysis could subsequently detect a centre-distance association, but each sampled recipe still edited just one primitive dimension. Describing obstacle clearance in a rationale did not create an actuator for it.

The new generic relation is a signed change in planar centre separation. The generator enumerates pairs with known positions, determines which permitted translations can realise motion along the line joining them, and intersects their component bounds. When both entities can move along that line, they split the change equally and retain their midpoint. With one movable entity the other stays fixed. All affected primitives are validated together. Roles, class names, baseline distances, and horizontal bounding-box gaps where footprints exist are available to the model for choosing the relevant pair. Engineers declare the primitive edits and physical constraints once; the adapter does not list target–laptop or target–target recipes.

The captured prototype yields 15 separation candidates, including pairs with the laptop geometry and three pairs of targets. For the first two targets, baseline centre distance is 0.25 m. A change of −0.125 m becomes displacements of (+0.05, +0.0375) m and (−0.05, −0.0375) m. Both pass the teammate validator. This was a local execution of a derived factor; a live tabletop model selection remains a separate experiment.

The relation library currently covers radial XY movement. Footprint gap measures horizontal separation of axis-aligned bounds and is zero for touching or overlapping projections. Signed centre separation is the controlled variable; realised footprint gap is a measured feature. Gripper-to-screen clearance along a trajectory would require downstream trajectory geometry. Thermal interactions likewise need declared physical properties and measured outcomes. The live cooling run by itself establishes neither causal discovery nor arbitrary multi-property reasoning.
