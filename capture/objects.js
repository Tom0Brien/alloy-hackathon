let captureVersion = 0;
let generatedScene = null;
function resetDetection(ready) {
  captureVersion++;
  generatedScene = null;
  el('review').hidden = true;
  el('detect').disabled = !ready;
  el('aiStatus').textContent = '';
}
function objectScene(objects, width, depth, desktopShape = 'box') {
  if (!Array.isArray(objects) || ![width, depth].every(v => Number.isFinite(v) && v > 0))
    throw Error('Provide a list of objects and positive desk dimensions.');
  const desktop = {name:'Desktop',shape:desktopShape,width,depth,height:3,x:width/2,y:depth/2,z:-1.5,yaw:0,tilt:0};
  const prims = [desktop,...objects].map((o,index) => {
    if (!o || typeof o.name !== 'string' || !['box','cylinder'].includes(o.shape) ||
        !['width','depth','height','x','y','z','yaw','tilt'].every(key => Number.isFinite(o[key])) ||
        Math.min(o.width,o.depth,o.height) <= 0) throw Error('Invalid object at row '+index+'. Check its shape, dimensions and pose.');
    const name = index ? 'Object_'+index+'_'+o.name.replace(/[^A-Za-z0-9_]/g,'_') : 'Desktop';
    const cylinder = o.shape === 'cylinder';
    const geometry = cylinder ? 'double radius = 0.5\n        double height = 1\n        uniform token axis = "Z"' : 'double size = 1';
    return `    def ${cylinder?'Cylinder':'Cube'} "${name}" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        ${geometry}
        double3 xformOp:translate = (${o.x/100}, ${o.y/100}, ${o.z/100})
        double xformOp:rotateZ = ${o.yaw}
        double xformOp:rotateX = ${o.tilt}
        double3 xformOp:scale = (${o.width/100}, ${o.depth/100}, ${o.height/100})
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateZ","xformOp:rotateX","xformOp:scale"]
    }`;
  });
  return '#usda 1.0\n(\n    defaultPrim = "Workspace"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\ndef Xform "Workspace"\n{\n'+prims.join('\n')+'\n}\n';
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
    status.textContent = 'Identifying objects and estimating geometry…';
    const images = selectedViews.length ? selectedViews.map(v => v.image) : [frame.toDataURL('image/jpeg',0.85)];
    const response = await fetch('/api/objects', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({reference,images})});
    const result = await response.json();
    if (version !== captureVersion) return;
    if (!response.ok) throw Error(result.error || 'Detection failed.');
    generatedScene = objectScene(result.objects,result.desk_width_cm,result.desk_depth_cm,result.desktop_shape);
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
