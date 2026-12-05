# Sources and asset usage

This repository contains hackathon examples that use Antioch's SDK and native
Isaac APIs. It does not include Antioch platform source, SDK or agent packages,
model binaries, training data, or model weights. Repository access does not
grant redistribution rights to Antioch platform software or hosted assets.

The optional SO-101 model comes from TheRobotStudio's
[SO-ARM100 repository](https://github.com/TheRobotStudio/SO-ARM100/tree/7629d2ad9853d10fb903093a33ef6114099d97e5),
under Apache-2.0. The catalog provides a USD conversion as
`robots/so101-follower@v2`; [assets.json](assets.json) records its digest and
[third_party/SO-ARM100-LICENSE](third_party/SO-ARM100-LICENSE) preserves the license.
That license applies to the upstream model, not to all Antioch software or assets.

See [asset attribution](docs/assets.md#asset-usage-and-attribution) for other
upstream sources. Each asset retains its own terms and component notices.

Keep credentials, downloaded models, generated agent files, recordings, datasets,
and run outputs out of commits. The `.gitignore` covers common locations and file
types; review `git diff --cached` before sharing changes. Never commit
customer-specific scenes or assets, even when they have generic names.
