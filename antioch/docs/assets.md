# Assets and robots

## Alloy's catalog

Open the [Antioch Console](https://console.antioch.com/assets?org_id=org_HnzN6KJUhcYpReO2),
select **Alloy Robotics Hackathon**, then **Assets → Organization**. Start at the
**Assets root** to see every folder; `hackathon/` contains only the workcell and cubes.

The starter's [22-asset index](../assets.json) lists exact names, versions,
digests, and physics limitations. Browse the console for current availability.

| Folder | Contents |
| --- | --- |
| `scenes/` | Warehouse, brake-caliper factory, woodland, home kitchen, hospital ward, and Pondicherry street scan |
| `robots/` | SO-101 follower and six-wheel sidewalk delivery robot |
| `hackathon/` | SO-101 workcell and three sizes of physics-ready cubes |
| `objects/` | Vial rack, 2 ml vial, and geometric blocks |
| `kits/warehouse/` | Pallet loads, racking, and safety props |
| `mechanisms/` | Drawer workbench, hinged bin, cabinet, linear stage, parallel gripper, and safety gate |

Follow [Manage assets in the console docs](https://console.antioch.com/docs/organization/manage-assets)
for loading, downloading, and publishing. The optional SO-101 examples use
`robots/so101-follower@v2`. Visual detail does not imply working physics: some
scenes and props need colliders, masses, or task setup. Check the index before use.

**Workcell update (4 December): use `hackathon/so101-workcell@1.0.1`.**
Version `1.0.0` incorrectly scaled the tabletop and leg placement offsets.
The corrected top surface is 0.42 m above ground. Update any explicit version
pin and reload the asset in a new scene. See the [workcell check](validation.md#workcell-check-4-december-2026).

## NVIDIA's stock library

Isaac's stock robots, scenes, and props remain on **NVIDIA's asset server**;
the full library is not copied into Alloy. Browse the version matching your runtime:

- [Isaac Sim 6.0.1 catalog](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/assets/usd_assets_overview.html)
- [Robots](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/assets/usd_assets_robots.html)
- [Environments](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/assets/usd_assets_environments.html)
- [Props](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/assets/usd_assets_props.html)

The console's [asset guide](https://console.antioch.com/docs/organization/manage-assets#use-isaacs-own-robots-and-environments)
explains how to reference NVIDIA assets. `antioch.load_asset` is for Antioch catalog
entries; NVIDIA library URLs use native Isaac/USD references.

## Bring an open-source digital twin

You can find robot models in manufacturers' open-source repositories and robot
description packages, such as [TheRobotStudio's SO-101 model](https://github.com/TheRobotStudio/SO-ARM100).
**A URDF plus its referenced mesh files is fine**—you do not need a prebuilt USD.
Check the model's license and retain its notices.

After [setting up your agent with Antioch](https://console.antioch.com/docs/quickstart/set-up-your-agent),
give it the model's source URL or local files. For example:

> Convert this open-source robot's URDF and meshes to a self-contained USD/USDZ
> for Isaac Sim on Antioch. Preserve source attribution and check scale, joint
> axes and limits, collisions, and inertial properties. Load it in a small test
> scene, exercise its joints, and show me the result before publishing it to Alloy.

Conversion is a starting point, not calibration to physical hardware. Keep model
downloads in the ignored `models/` directory. Only contribute models you have
permission to use; never upload customer-specific assets.

## Asset usage and attribution

Access to a catalog asset does not make it open source or grant redistribution
rights. Check its own terms before sharing files outside the hackathon. This repo
contains an index and examples, not the model binaries.

- SO-101: [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/7629d2ad9853d10fb903093a33ef6114099d97e5), Apache-2.0; [license copy](../third_party/SO-ARM100-LICENSE).
- Hospital ward: [AWS RoboMaker Hospital World](https://github.com/aws-robotics/aws-robomaker-hospital-world/tree/39969a9d250135835cf13b480865647d1a87b6f4); retain the package's upstream and component notices.
- Pondicherry: [Niantic Spatial real2sim samples](https://huggingface.co/datasets/NianticSpatial/real2sim-sample-usdz-scenes/tree/f7ca59406bf15cdaf28e9c95bb99a317ebd7c83c), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit Niantic Spatial and retain conversion notes.
