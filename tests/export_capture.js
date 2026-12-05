// Run the capture tools' shared USD exporter (capture/usd_export.js, used by the capture page and the 3D
// editor) on a server result read from stdin. Used by tests/test_capture_integration.py.
const fs = require('fs');
const objectScene = new Function(fs.readFileSync(process.argv[2], 'utf8') + '; return objectScene;')();
const r = JSON.parse(fs.readFileSync(0, 'utf8'));
const meta = JSON.parse(process.argv[3] || '{}');
process.stdout.write(objectScene(r.objects, r.desk_width_cm, r.desk_depth_cm, r.desktop_shape, r.attachments, meta));
