// Orthographic 3D viewport. The depth and picking buffers share the same triangles.
class SceneView {
  constructor(canvas) {
    this.canvas=canvas;
    this.ctx=canvas.getContext('2d',{alpha:false});
    this.home();
    this.observer=new ResizeObserver(()=>this.draw());
    this.observer.observe(canvas);
  }
  home() {
    this.azimuth=-0.42; this.elevation=0.72; this.zoom=1;
  }
  bind(scene,meshes) {
    this.scene=scene; this.meshes=meshes;
    this.home(); this.draw();
  }
  basis() {
    const a=this.azimuth,e=this.elevation;
    return {ca:Math.cos(a),sa:Math.sin(a),ce:Math.cos(e),se:Math.sin(e)};
  }
  groundDelta(dx,dy) {
    const {ca,sa,se}=this.basis();
    const right=dx/this.scale, forward=-dy/(this.scale*se);
    return [right*ca-forward*sa,right*sa+forward*ca];
  }
  hit(x,y) {
    return this.pick?.[Math.floor(y)*this.canvas.width+Math.floor(x)] || 0;
  }
  draw(selected=new Set()) {
    const canvas=this.canvas;
    const w=Math.max(1,Math.round(canvas.clientWidth)),h=Math.max(1,Math.round(canvas.clientHeight));
    if(!this.image || w!==canvas.width || h!==canvas.height){
      canvas.width=w;canvas.height=h;
      this.image=this.ctx.createImageData(w,h);this.pixels=new Uint32Array(this.image.data.buffer);
      this.depth=new Float32Array(w*h);this.pick=new Int32Array(w*h);
    }
    this.pixels.fill(0xffe5ebe6);this.depth.fill(-Infinity);this.pick.fill(0);
    if (!this.scene){this.ctx.putImageData(this.image,0,0);return;}
    const s=this.scene, width=s.desk_width_cm,depth=s.desk_depth_cm;
    const {ca,sa,ce,se}=this.basis();
    const cx=width/2,cy=depth/2;
    const maxZ=Math.max(0,...s.objects.map(o=>o.z+(Math.abs(Math.cos(o.tilt*Math.PI/180))*o.height+
      Math.abs(Math.sin(o.tilt*Math.PI/180))*o.depth)/2));
    const span=Math.hypot(width,depth);
    this.scale=this.zoom*Math.min(w*.92/span,h*.86/(span*se+(maxZ+3)*ce));
    const desktop={name:'Desktop',x:cx,y:cy,z:-1.5,yaw:0,tilt:0};
    const palette=[[173,143,95],[62,141,162],[225,157,60],[113,126,180],[99,155,111],[193,112,125]];
    [desktop,...s.objects].forEach((part,id)=>{
      const yaw=part.yaw*Math.PI/180,tilt=part.tilt*Math.PI/180;
      const co=Math.cos(yaw),si=Math.sin(yaw),ct=Math.cos(tilt),st=Math.sin(tilt);
      const color=palette[id ? 1+(id-1)%(palette.length-1) : 0];
      for(const face of this.meshes[id]){
        const pts=face.map(([x,y,z])=>{
          const vy=y*ct-z*st, wz=part.z+y*st+z*ct;
          const wx=part.x+x*co-vy*si-cx,wy=part.y+x*si+vy*co-cy;
          const f=-wx*sa+wy*ca;
          return [w/2+(wx*ca+wy*sa)*this.scale,
            h/2-(f*se+(wz-(maxZ-3)/2)*ce)*this.scale,-f*ce+wz*se];
        });
        const [a,b,c]=pts, ux=b[0]-a[0],uy=b[1]-a[1],uz=(b[2]-a[2])*this.scale,
          vx=c[0]-a[0],vy=c[1]-a[1],vz=(c[2]-a[2])*this.scale;
        const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
        const mag=Math.hypot(nx,ny,nz);
        if(!mag || Math.abs(nz)<1e-7)continue;
        const light=.68+.32*Math.abs((-.4*nx-.6*ny+.69*nz)/mag);
        const tint=selected.has(part.name)?18:0;
        const [r,g,bl]=color.map(v=>Math.min(255,Math.round(v*light+tint)));
        const rgba=(255<<24)|(bl<<16)|(g<<8)|r;
        for(let i=1;i<pts.length-1;i++)this.triangle(a,pts[i],pts[i+1],id,rgba);
      }
    });
    this.ctx.putImageData(this.image,0,0);
  }
  triangle(a,b,c,id,color) {
    const w=this.canvas.width,h=this.canvas.height;
    const ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],det=ux*vy-uy*vx;
    if(Math.abs(det)<1e-7)return;
    const left=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),right=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0])));
    const top=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),bottom=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])));
    const dz1=b[2]-a[2],dz2=c[2]-a[2];
    for(let y=top;y<=bottom;y++){
      const dy=y+.5-a[1];let index=y*w+left;
      let u=((left+.5-a[0])*vy-dy*vx)/det, v=(ux*dy-uy*(left+.5-a[0]))/det;
      for(let x=left;x<=right;x++,index++,u+=vy/det,v-=uy/det){
        if(u<0 || v<0 || u+v>1)continue;
        const z=a[2]+u*dz1+v*dz2;
        if(z>=this.depth[index]){
          this.depth[index]=z;this.pick[index]=id;this.pixels[index]=color;
        }
      }
    }
  }
}
