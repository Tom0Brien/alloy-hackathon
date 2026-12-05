// Run capture/objects.js objectScene() (the browser's USD export) on a server result read from stdin.
// Used by tests/test_capture_integration.py so the capture tool and the pipeline stay compatible.
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const fn = src.slice(src.indexOf('// USD customData'), src.indexOf("\nel('detect')"));
const objectScene = new Function(fn + '; return objectScene;')();
const r = JSON.parse(fs.readFileSync(0, 'utf8'));
const meta = JSON.parse(process.argv[3] || '{}');
process.stdout.write(objectScene(r.objects, r.desk_width_cm, r.desk_depth_cm, r.desktop_shape, r.attachments, meta));
