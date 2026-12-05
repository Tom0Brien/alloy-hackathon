let captureVersion = 0;
let generatedScene = null;
let lastResult = null;   // the server's scene, kept so desk height / name edits re-export without new inference
let lastCaptureId = null;
function resetDetection(ready) {
  captureVersion++;
  generatedScene = null;
  el('review').hidden = true;
  el('detect').disabled = !ready;
  el('aiStatus').textContent = '';
}
// USD customData: "a:b" keys are nested dictionaries ({a: {b: value}}), as pxr writes them.
function customData(values, indent) {
  const groups = {};
  for (const [key, value] of Object.entries(values)) {
    if (value === undefined || value === null) continue;
    const [group, field] = key.split(':');
    (groups[group] ||= []).push([field, value]);
  }
  const pad = ' '.repeat(indent);
  const literal = v => typeof v === 'number' ? 'double' : typeof v === 'boolean' ? 'bool' : 'string';
  const render = v => typeof v === 'string' ? JSON.stringify(v) : typeof v === 'boolean' ? (v ? '1' : '0') : String(v);
  const body = Object.entries(groups).map(([group, fields]) =>
    pad+'    dictionary '+group+' = {\n'+fields.map(([f,v]) => pad+'        '+literal(v)+' '+f+' = '+render(v)).join('\n')+'\n'+pad+'    }').join('\n');
  return body ? 'customData = {\n'+body+'\n'+pad+'}' : '';
}

function objectScene(objects, width, depth, desktopShape = 'box', attachments = [], meta = {}) {
  if (!Array.isArray(objects) || ![width, depth].every(v => Number.isFinite(v) && v > 0))
    throw Error('Provide a list of objects and positive desk dimensions.');
  const desktop = {name:'Desktop',shape:desktopShape,width,depth,height:3,x:width/2,y:depth/2,z:-1.5,yaw:0,tilt:0};
  const parts = [desktop,...objects];
  const ids = new Map(parts.map((part,index) => [part.name,index]));
  if (ids.size !== parts.length) throw Error('Duplicate part names prevent reliable attachment matching.');
  const parents = new Map();
  for (const {child,parent,kind} of attachments) {
    if (!ids.has(child) || !ids.has(parent) || child === parent || parents.has(child) ||
        !['fixed','hinged'].includes(kind)) throw Error('Invalid attachment: '+child+' to '+parent);
    parents.set(child,{parent,kind});
  }
  function rootOf(name) {
    const visited = new Set();
    while (parents.has(name)) {
      if (visited.has(name)) throw Error('Cyclic attachment at '+name);
      visited.add(name);
      name = parents.get(name).parent;
    }
    return name;
  }
  const primName = (part,index) => index ? 'Object_'+index+'_'+part.name.replace(/[^A-Za-z0-9_]/g,'_') : 'Desktop';
  const groups = new Map();
  parts.forEach((o,index) => {
    if (!o || typeof o.name !== 'string' || !['box','cylinder'].includes(o.shape) ||
        !['width','depth','height','x','y','z','yaw','tilt'].every(key => Number.isFinite(o[key])) ||
        Math.min(o.width,o.depth,o.height) <= 0) throw Error('Invalid object at row '+index+'. Check its shape, dimensions and pose.');
    const name = primName(o,index);
    const link = parents.get(o.name);
    const root = rootOf(o.name);
    const group = 'Assembly_'+ids.get(root);
    const target = link ? primName(parts[ids.get(link.parent)],ids.get(link.parent)) : null;
    const relation = link ? 'custom rel capture:attachedTo = </Workspace/'+group+'/'+target+'>\n        custom token capture:joint = "'+link.kind+'"' : '';
    const position = o.hinge || [o.x,o.y,o.z];
    const cylinder = o.shape === 'cylinder';
    const geometry = cylinder ? 'double radius = 0.5\n        double height = 1\n        uniform token axis = "Z"' : 'double size = 1';
    const labels = index
      ? customData({'semantic:class': o.category || 'other', 'semantic:instance': o.name}, 4)
      : customData({'semantic:role': 'support', 'semantic:class': 'desk', 'semantic:instance': 'Desktop'}, 4);
    const primitive = `    def ${cylinder?'Cylinder':'Cube'} "${name}" (prepend apiSchemas = ["PhysicsCollisionAPI"]
        ${labels})
    {
        ${geometry}
        ${relation}
        double3 xformOp:translate = (${position.map(v=>v/100).join(', ')})
        double xformOp:rotateZ = ${o.yaw}
        double xformOp:rotateX = ${o.tilt}
        double3 xformOp:scale = (${o.width/100}, ${o.depth/100}, ${o.height/100})
        ${o.hinge ? "double3 xformOp:translate:fromHinge = (0, 0, 0.5)" : ""}
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateZ","xformOp:rotateX","xformOp:scale"${o.hinge ? ', "xformOp:translate:fromHinge"' : ''}]
    }`;
    if (!groups.has(root)) groups.set(root,[]);
    groups.get(root).push(primitive);
  });
  // An assembly (e.g. laptop base + lid) is one object to the evaluation: label the group itself.
  const assemblies = Array.from(groups, ([root, children]) => {
    if (children.length === 1) return children[0];
    const rootPart = parts[ids.get(root)];
    const labels = customData({'semantic:class': rootPart.category || 'other', 'semantic:instance': rootPart.name}, 4);
    return '    def Xform "Assembly_'+ids.get(root)+'" (\n        '+labels+'\n    )\n    {\n'+children.join('\n')+'\n    }';
  });
  const deskHeight = Number.isFinite(meta.deskHeightCm) && meta.deskHeightCm > 0 ? meta.deskHeightCm / 100 : null;
  const root = customData({
    'desk_eval:schema': 'desk-eval/scene@1',
    'desk_eval:floor_z': deskHeight === null ? null : -deskHeight,  // the desktop is at z = 0 in this export
    'capture:id': meta.captureId, 'capture:tool': meta.tool, 'capture:time': meta.time,
    'capture:review_accepted': meta.accepted, 'capture:review_revisions': meta.revisions,
  }, 0);
  return '#usda 1.0\n(\n    defaultPrim = "Workspace"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\ndef Xform "Workspace" (\n    '+
    root.replace(/\n/g, '\n    ')+'\n)\n{\n'+assemblies.join('\n')+'\n}\n';
}

el('detect').onclick = async () => {
  const version = captureVersion;
  const status = el('aiStatus');
  generatedScene = null;
  el('review').hidden = true;
  try {
    if (location.protocol === 'file:') throw Error('AI mode needs the local server. Run python3 capture/server.py from the repository and open http://127.0.0.1:8765.');
    el('detect').disabled = true;
    const reference = {};
    for (const [id,key] of [['refWidth','desk_width_cm'],['refDepth','desk_depth_cm']]) {
      const input = el(id);
      if (!input.reportValidity()) return;
      if (input.value !== '') reference[key] = input.valueAsNumber;
    }
    status.textContent = 'Building geometry and comparing rendered views with the capture…';
    const sampling = walkaround;
    let images;
    if (sampling) {
      status.textContent = 'Finding the most overhead desk view…';
      const views = await viewsWithLayout(sampling);
      if (version !== captureVersion) return;
      el('thumbnails').replaceChildren();
      for (const [i,item] of views.entries()) {
        const tile = document.createElement('figure'), img = document.createElement('img');
        img.src=item.image; img.width=120;
        const label = document.createElement('figcaption');
        label.textContent = (i ? 'Walkaround' : sampling.overhead ? 'Overhead · XY' : 'Best available · XY')+' '+item.time.toFixed(1)+'s';
        tile.style.margin='0'; tile.append(img,label); el('thumbnails').append(tile);
      }
      images = views.map(v=>v.image);
    } else {
      images = [frame.toDataURL('image/jpeg',0.85)];
    }
    status.textContent = 'Building and reviewing scene geometry…';
    const response = await fetch('/api/objects', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({reference,images,layout_first:Boolean(sampling)})});
    const result = await response.json();
    if (version !== captureVersion) return;
    if (!response.ok) throw Error(result.error || 'Detection failed.');
    lastResult = result;
    lastCaptureId = 'capture-' + new Date().toISOString().replace(/[-:]/g, '').replace(/\..*/, '').replace('T', '-');
    if (!el('sceneName').value) el('sceneName').value = lastCaptureId;
    generatedScene = exportScene();
    el('rendered').src = result.preview;
    el('connections').textContent = result.attachments.length
      ? 'Attachments: '+result.attachments.map(a => a.child+' → '+a.parent+' ('+a.kind+')').join(', ')
      : 'No visible attachments identified.';
    el('assessment').textContent = (result.accepted ? 'Visual review complete' : 'Review limit reached; inspect remaining differences')+
      ' · '+result.revisions+' correction(s). '+result.review.join(' ');
    el('review').hidden = false;
    status.textContent = 'Generated '+result.objects.length+' estimated parts. Exported desktop: '+result.desk_width_cm+' × '+result.desk_depth_cm+' cm.';
    if (images.length === 1) downloadScene();
    else status.textContent += ' Review the parts before downloading: '+result.objects.map(o => o.name).join(', ');
  } catch(error) {
    if (version === captureVersion) status.textContent = error.message;
  } finally {
    if (version === captureVersion) el('detect').disabled = false;
  }
};
function exportScene() {
  const r = lastResult;
  const height = el('refHeight').value === '' ? NaN : el('refHeight').valueAsNumber;
  return objectScene(r.objects, r.desk_width_cm, r.desk_depth_cm, r.desktop_shape, r.attachments, {
    deskHeightCm: height, captureId: lastCaptureId, time: new Date().toISOString(),
    tool: 'capture/server.py (vision model, '+(r.revisions ?? 0)+' review correction(s))',
    accepted: r.accepted, revisions: r.revisions,
  });
}
function downloadScene() {
  if (!lastResult) return;
  generatedScene = exportScene();
  const url = URL.createObjectURL(new Blob([generatedScene],{type:'text/plain'}));
  const link = document.createElement('a');
  link.href=url; link.download='detected-workspace.usda'; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
}
el('aiSave').onclick = downloadScene;

// Hand the scene to the evaluation pipeline (captures/<name>/scene.usda) and optionally run it on Antioch.
const pipeOut = text => { el('pipeOut').hidden = false; el('pipeOut').textContent = text; };
el('pipeSave').onclick = async () => {
  if (!lastResult) return;
  if (!el('refHeight').reportValidity() || el('refHeight').value === '') {
    pipeOut('Enter the desk height above the floor: the robot needs to know where the floor is.'); return;
  }
  el('pipeSave').disabled = true; pipeOut('Saving and validating…');
  try {
    const response = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({name: el('sceneName').value, usda: exportScene(), robot: el('robot').value})});
    const result = await response.json();
    if (!response.ok) throw Error(result.error);
    pipeOut((result.ok ? 'Saved and accepted: ' : 'Saved, but the pipeline REJECTED it: ') + result.saved + '\n\n' + result.output +
      (result.ok ? '\n\nRun it on Antioch below, or from a terminal:\n' + result.command : ''));
    el('pipeRun').disabled = !result.ok;
  } catch (error) { pipeOut(error.message); }
  finally { el('pipeSave').disabled = false; }
};
el('pipeRun').onclick = async () => {
  el('pipeRun').disabled = true;
  const post = await fetch('/api/run', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({name: el('sceneName').value, robot: el('robot').value, seeds: el('seeds').valueAsNumber})});
  let status = await post.json();
  if (!post.ok) { pipeOut(status.error); el('pipeRun').disabled = false; return; }
  while (status.running) {
    pipeOut('Running on Antioch (' + status.elapsed_s + ' s; a cold session takes ~3 min to start)…\n\n' + status.log);
    await new Promise(resolve => setTimeout(resolve, 5000));
    const poll = await fetch('/api/run?name=' + encodeURIComponent(el('sceneName').value));
    status = await poll.json();
    if (!poll.ok) { pipeOut(status.error); break; }
  }
  if (status.log !== undefined) pipeOut((status.exit_code === 0 ? 'Done.' : 'Finished with problems (exit ' + status.exit_code + ').') + '\n\n' + status.log);
  if (status.videos && status.videos.length) { el('pipeVideo').src = '/' + status.videos[0]; el('pipeVideo').hidden = false; }
  el('pipeRun').disabled = false;
};
