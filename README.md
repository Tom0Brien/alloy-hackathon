# Testing robot motions on a scanned desk

A robot arm can move a cube into a tray on an empty simulated desk and still hit an open laptop at the workstation where it will be deployed. Our Alloy Robotics hackathon project uses a phone capture of that workstation to test the motion before deployment.

## Planned demo

1. Capture a desk with a phone. Include an open laptop, the cube, the tray, and a known length for scale.
2. Identify the laptop in the capture. Estimate its position, dimensions, and screen angle, then represent its base and screen as solid surfaces in the simulator.
3. Run the same SO-101 arm motion on an empty desk and on the reconstructed desk in Antioch. Record whether the cube reaches the tray, whether the arm touches the laptop, and where contact first occurs.
4. Move the laptop, capture the new layout, and repeat. Compare the predicted clearance or contact against the measured layout.

## What we want to learn

The first milestone is detecting a collision that the empty-desk simulation misses. Our proposed stack uses Polycam for capture and the [Antioch hackathon starter](https://github.com/antioch-robotics/alloy-hackathon) for the SO-101 arm and Isaac Sim examples.

A follow-up experiment will compare two copies of the same robot policy trained with equal budgets. One trains on an empty desk and the other sees varied placements of the captured laptop. Both are evaluated on the same held-out layouts. A trial succeeds when the cube reaches the tray and the arm clears the laptop.

## Status

Project design. The capture pipeline, simulation comparison, and training results are pending.
