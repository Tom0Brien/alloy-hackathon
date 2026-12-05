// Run the trusted capture checkout's browser exporter against its saved API response.
const fs = require("node:fs");
const vm = require("node:vm");
const [exporter, detector] = process.argv.slice(2);
const result = JSON.parse(fs.readFileSync(detector, "utf8").replace(/^\uFEFF/, ""));
const ui = {el: () => ({})};
vm.runInNewContext(fs.readFileSync(exporter, "utf8"), ui, {filename: exporter});
process.stdout.write(ui.objectScene(result.objects, result.desk_width_cm, result.desk_depth_cm,
                                   result.desktop_shape, result.attachments));
