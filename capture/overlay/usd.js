// USD writer copied from the original capture page.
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
