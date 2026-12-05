let captureVersion = 0;
let generatedScene = null;
let editableScene = null;
function resetDetection(ready) {
  captureVersion++;
  generatedScene = null;
  editableScene = null;
  el('review').hidden = true;
  el('detect').disabled = !ready;
  el('aiStatus').textContent = '';
}
function objectScene(objects, width, depth, desktopShape = 'box', attachments = []) {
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
    const primitive = `    def ${cylinder?'Cylinder':'Cube'} "${name}" (prepend apiSchemas = ["PhysicsCollisionAPI"])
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
  const assemblies = Array.from(groups, ([root, children]) => children.length === 1 ? children[0] :
    '    def Xform "Assembly_'+ids.get(root)+'"\n    {\n'+children.join('\n')+'\n    }');
  return '#usda 1.0\n(\n    defaultPrim = "Workspace"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\ndef Xform "Workspace"\n{\n'+assemblies.join('\n')+'\n}\n';
}

el('detect').onclick = async () => {
  const version = captureVersion;
  const status = el('aiStatus');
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
    const images = selectedViews.length ? selectedViews.map(v => v.image) : [frame.toDataURL('image/jpeg',0.85)];
    const response = await fetch('/api/objects', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({reference,images})});
    const result = await response.json();
    if (version !== captureVersion) return;
    if (!response.ok) throw Error(result.error || 'Detection failed.');
    generatedScene = objectScene(result.objects,result.desk_width_cm,result.desk_depth_cm,result.desktop_shape,result.attachments);
    editableScene = result;
    initPositions(result);
    el('rendered').src = result.preview;
    el('rendered').hidden = false;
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
function downloadScene() {
  if (!generatedScene) return;
  const url = URL.createObjectURL(new Blob([generatedScene],{type:'text/plain'}));
  const link = document.createElement('a');
  link.href=url; link.download='detected-workspace.usda'; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
}
el('aiSave').onclick = downloadScene;

function initPositions(scene) {
  const children = new Set(scene.attachments.map(link => link.child));
  const select = el('moveObject');
  select.replaceChildren();
  for (const part of scene.objects.filter(part => !children.has(part.name))) {
    select.add(new Option(part.name,part.name));
  }
  el('positions').hidden = !select.options.length;
  el('moveStatus').textContent = 'Positions are object centres relative to the near-left desk corner; Z is height above the tabletop.';
  loadPosition();
}

function loadPosition() {
  const part = editableScene?.objects.find(p => p.name === el('moveObject').value);
  if (!part) return;
  for (const axis of ['x','y','z']) el('move'+axis.toUpperCase()).value = part[axis];
}
el('moveObject').onchange = loadPosition;

function translateAssembly(scene, root, delta) {
  const names = new Set([root]);
  for (const name of names) {
    for (const link of scene.attachments) if (link.parent === name) names.add(link.child);
  }
  for (const part of scene.objects.filter(p => names.has(p.name))) {
    for (const [i,axis] of ['x','y','z'].entries()) {
      part[axis] += delta[i];
      if (part.hinge) part.hinge[i] += delta[i];
    }
  }
}
el('applyPosition').onclick = async () => {
  const scene = editableScene;
  if (!scene) return;
  const part = scene.objects.find(p => p.name === el('moveObject').value);
  const axes = ['x','y','z'];
  const delta = axes.map(axis => el('move'+axis.toUpperCase()).valueAsNumber - part[axis]);
  if (!delta.every(Number.isFinite)) {
    el('moveStatus').textContent = 'Enter a number for each coordinate.';
    return;
  }
  translateAssembly(scene,part.name,delta);
  generatedScene = objectScene(scene.objects,scene.desk_width_cm,scene.desk_depth_cm,scene.desktop_shape,scene.attachments);
  const revision = generatedScene;
  el('rendered').hidden = true;
  el('moveStatus').textContent = 'Position updated in the download. Rendering your edit…';
  try {
    const response = await fetch('/api/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      desk_width_cm:scene.desk_width_cm,desk_depth_cm:scene.desk_depth_cm,desktop_shape:scene.desktop_shape,objects:scene.objects
    })});
    if (!response.ok) throw Error('Preview unavailable.');
    const result = await response.json();
    if (revision !== generatedScene) return;
    el('rendered').src = result.preview;
    el('rendered').hidden = false;
    el('moveStatus').textContent = 'Preview and download include your edit.';
  } catch {
    if (revision === generatedScene) el('moveStatus').textContent = 'Position saved in the download. Preview unavailable.';
  }
};
