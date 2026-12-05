const el=id=>document.getElementById(id);
const view=el('view'), ctx=view.getContext('2d'), video=el('video');
const frame=document.createElement('canvas');
const steps=['near-left desk corner','near-right desk corner','far-right desk corner','far-left desk corner','left hinge endpoint','right hinge endpoint','middle of the keyboard front edge'];
let points=[], mediaUrl='';
function draw() {
  ctx.drawImage(frame,0,0);
  points.forEach(([x,y],i)=>{
    const radius=Math.max(7,view.width/90);
    ctx.fillStyle='#cb361d';ctx.beginPath();ctx.arc(x*view.width,y*view.height,radius,0,2*Math.PI);ctx.fill();
    ctx.fillStyle='white';ctx.font='bold '+radius*1.4+'px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(i+1,x*view.width,y*view.height);
  });
  el('status').textContent=points.length<7?'Click '+steps[points.length]+'.':'Check the measurements, then download the scene.';
  el('undo').disabled=!points.length;el('save').disabled=points.length!==7;
}
function selectFrame(source,w,h) {
  if (!w || !h) return;
  const scale=Math.min(1,1600/w);
  view.width=frame.width=Math.round(w*scale);view.height=frame.height=Math.round(h*scale);
  frame.getContext('2d').drawImage(source,0,0,frame.width,frame.height);
  points=[];view.hidden=false;draw();resetDetection(true);
}
el('file').onchange=()=>{
  const file=el('file').files[0]; if (!file) return;
  clearVideoViews();
  video.pause();video.removeAttribute('src');video.load();URL.revokeObjectURL(mediaUrl);
  const url=mediaUrl=URL.createObjectURL(file);
  resetDetection(false);points=[];view.hidden=true;el('save').disabled=el('undo').disabled=true;
  const isVideo=file.type.startsWith('video/');
  el('clip').hidden=!isVideo;
  el('status').textContent=isVideo?'Choose a video frame.':'Loading photo…';
  if(isVideo){video.src=url;useVideoViews(url);return;}
  const image=new Image();
  image.onload=()=>{if(url===mediaUrl)selectFrame(image,image.naturalWidth,image.naturalHeight);};
  image.onerror=()=>{if(url===mediaUrl)el('status').textContent='Could not decode that image. Try a JPEG or PNG.';};
  image.src=url;
};
el('freeze').onclick=()=>{video.pause();if(video.readyState>=2){clearVideoViews();selectFrame(video,video.videoWidth,video.videoHeight);el('aiStatus').textContent='One paused frame selected.';}};
el('multi').onclick=()=>useVideoViews(mediaUrl);
view.onclick=e=>{
  if(points.length>=7)return;
  const r=view.getBoundingClientRect();points.push([(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]);draw();
};
el('undo').onclick=()=>{points.pop();draw();};
el('save').onclick=()=>{
  try{
    const scene=buildScene(points,{width:Number(el('width').value)/100,depth:Number(el('depth').value)/100,screen:Number(el('screen').value)/100,angle:Number(el('angle').value)});
    const url=URL.createObjectURL(new Blob([scene],{type:'text/plain'})), a=document.createElement('a');
    a.href=url;a.download='workspace.usda';a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
  }catch(error){el('status').textContent=error.message;}
};
