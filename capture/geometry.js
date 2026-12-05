// Find the projective transform between the photo and the rectangular desktop.
function tabletopMap(corners, width, depth) {
  const targets = [[0,0], [width,0], [width,depth], [0,depth]];
  const turns = corners.map(([x,y], i) => {
    const [u,v] = corners[(i+1)%4], [a,b] = corners[(i+2)%4];
    return (u-x)*(b-v)-(v-y)*(a-u);
  });
  if (!(turns.every(t => t > 1e-8) || turns.every(t => t < -1e-8)))
    throw Error('Mark four distinct desk corners in perimeter order.');
  const rows = [];
  corners.forEach(([x,y], i) => {
    const [u,v] = targets[i];
    rows.push([x,y,1,0,0,0,-u*x,-u*y,u], [0,0,0,x,y,1,-v*x,-v*y,v]);
  });
  for (let i=0; i<8; i++) {
    let pivot=i;
    for (let j=i+1; j<8; j++) if (Math.abs(rows[j][i]) > Math.abs(rows[pivot][i])) pivot=j;
    [rows[i], rows[pivot]] = [rows[pivot], rows[i]];
    const divisor=rows[i][i];
    if (Math.abs(divisor)<1e-10) throw Error('Desk corners are too close together.');
    rows[i]=rows[i].map(v => v/divisor);
    for (let j=0; j<8; j++) {
      if (j===i) continue;
      const k=rows[j][i];
      rows[j]=rows[j].map((v,n) => v-k*rows[i][n]);
    }
  }
  const [a,b,c,d,e,f,g,h]=rows.map(row => row[8]);
  return ([x,y]) => [(a*x+b*y+c)/(g*x+h*y+1),(d*x+e*y+f)/(g*x+h*y+1)];
}

function buildScene(points, {width,depth,screen,angle}) {
  if (points.length!==7 || ![width,depth,screen,angle].every(Number.isFinite) ||
      Math.min(width,depth,screen)<=0 || angle<=0 || angle>=180) throw Error('Check measurements and mark all seven points.');
  const map=tabletopMap(points.slice(0,4),width,depth);
  const [left,right,front]=points.slice(4).map(map);
  const dx=right[0]-left[0], dy=right[1]-left[1], span=Math.hypot(dx,dy);
  if (!(span>0.01)) throw Error('Hinge endpoints are too close.');
  const along=[dx/span,dy/span,0];
  const normal=[-along[1],along[0],0];
  const signedDepth=(front[0]-left[0])*normal[0]+(front[1]-left[1])*normal[1];
  if (!(Math.abs(signedDepth)>0.01)) throw Error('Mark the keyboard front edge away from the hinge.');
  const forward=normal.map(n=>n*Math.sign(signedDepth));
  const hinge=[(left[0]+right[0])/2,(left[1]+right[1])/2,0.018];
  const radians=angle*Math.PI/180;
  const lidUp=[forward[0]*Math.cos(radians),forward[1]*Math.cos(radians),Math.sin(radians)];
  const up=[0,0,1];
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  function box(name,axes,sizes,center,color) {
    if (name !== 'Desktop') {
      for (const [coordinate, limit] of [width, depth].entries()) {
        const radius = axes.reduce((sum, axis, i) => sum + Math.abs(axis[coordinate]) * sizes[i] / 2, 0);
        if (center[coordinate] - radius < -0.0001 || center[coordinate] + radius > limit + 0.0001)
          throw Error(name+' extends outside the tabletop boundary. Check the marked points and measurements.');
      }
    }
    const matrix=axes.map((axis,i)=>[...axis.map(v=>v*sizes[i]),0]).concat([[...center,1]]);
    const tuple=v=>'('+v.join(', ')+')';
    return '    def Cube "'+name+'" (\n        prepend apiSchemas = ["PhysicsCollisionAPI"]\n    )\n    {\n        double size = 1\n        matrix4d xformOp:transform = '+tuple(matrix.map(tuple))+'\n        uniform token[] xformOpOrder = ["xformOp:transform"]\n        color3f[] primvars:displayColor = ['+tuple(color)+']\n    }\n';
  }
  const baseCenter=[hinge[0]+forward[0]*Math.abs(signedDepth)/2,hinge[1]+forward[1]*Math.abs(signedDepth)/2,0.009];
  const screenCenter=hinge.map((v,i)=>v+lidUp[i]*screen/2);
  return '#usda 1.0\n(\n    defaultPrim = "Workspace"\n    upAxis = "Z"\n    metersPerUnit = 1\n)\ndef Xform "Workspace"\n{\n'+
    box('Desktop',[[1,0,0],[0,1,0],up],[width,depth,0.03],[width/2,depth/2,-0.015],[0.55,0.41,0.28])+
    box('LaptopBase',[along,normal,up],[span,Math.abs(signedDepth),0.018],baseCenter,[0.35,0.37,0.4])+
    box('LaptopScreen',[along,cross(lidUp,along),lidUp],[span,0.007,screen],screenCenter,[0.10,0.13,0.16])+'}\n';
}
