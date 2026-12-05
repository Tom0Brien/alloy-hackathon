'use strict';
const el=id=>document.getElementById(id);
const canvas=el('view'), viewport=new SceneView(canvas);
let capture=0, editVersion=0, mediaUrl, controller, images=[], scene, groups, active, usd, drag, checkTimer;
const redraw=()=>viewport.draw(new Set((groups?.get(active) || []).map(o=>o.name)));
async function post(path,data,signal){
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),signal});
  const result=await response.json();
  if(!response.ok)throw Error(result.error || 'Request failed.');
  return result;
}
function clearScene(){
  clearTimeout(checkTimer);++editVersion;scene=usd=groups=active=drag=null;
  viewport.bind(null,null);
  el('edit').hidden=el('tools').hidden=true;el('empty').hidden=false;el('save').disabled=true;
}
el('source').onchange=async()=>{
  const version=++capture;
  controller?.abort(); controller=new AbortController();
  const signal=controller.signal;
  clearScene();images=[];el('frames').replaceChildren();el('generate').disabled=true;
  if(mediaUrl)URL.revokeObjectURL(mediaUrl);
  const file=el('source').files[0];if(!file)return;
  mediaUrl=URL.createObjectURL(file);
  try {
    let views;
    if(file.type.startsWith('video/') || /\.(mov|mp4|webm)$/i.test(file.name)){
      el('status').textContent='Sampling the walkaround…';
      const sample=await extractViews(mediaUrl,signal);
      if(version!==capture)return;
      el('status').textContent='Looking for the ArUco board in the sampled frames…';
      const ranked=[];
      for(let i=0;i<sample.candidates.length;i+=5){
        const batch=sample.candidates.slice(i,i+5);
        const {scores}=await post('/marker-frames',{images:batch.map(v=>v.image)},signal);
        scores.forEach((score,j)=>{if(score>0)ranked.push({...batch[j],score});});
      }
      ranked.sort((a,b)=>b.score-a.score);
      // Keep a second marked viewpoint separated in time when available.
      const first=ranked[0], span=sample.candidates.at(-1).time-sample.candidates[0].time;
      const second=first && ranked.find(v=>Math.abs(v.time-first.time)>span*.15);
      const third=second && ranked.find(v=>Math.min(Math.abs(v.time-first.time),
        Math.abs(v.time-second.time))>span*.15);
      const priority=[first,second,third,...sample.chosen,sample.candidates.at(-1)].filter(Boolean);
      views=priority.filter((v,i)=>priority.findIndex(other=>other.time===v.time)===i)
                    .slice(0,6).sort((a,b)=>a.time-b.time);
    }else{
      const img=new Image(); img.src=mediaUrl; await img.decode();
      const thumb=document.createElement('canvas'),scale=Math.min(1,1280/Math.max(img.width,img.height));
      thumb.width=Math.round(img.width*scale);thumb.height=Math.round(img.height*scale);
      thumb.getContext('2d').drawImage(img,0,0,thumb.width,thumb.height);
      views=[{image:thumb.toDataURL('image/jpeg',.85)}];
    }
    if(version!==capture)return;
    images=views.map(v=>v.image);
    for(const v of views){
      const fig=document.createElement('figure'),img=document.createElement('img'),cap=document.createElement('figcaption');
      img.src=v.image;cap.textContent=v.time===undefined?'Photo':v.time.toFixed(1)+' s';
      fig.append(img,cap);el('frames').append(fig);
    }
    el('generate').disabled=false;el('status').textContent=images.length+' view(s) ready.';
  }catch(e){if(version===capture)el('status').textContent=e.message;}
};
function groupParts(s){
  const parents=new Map(s.attachments.map(a=>[a.child,a.parent])), grouped=new Map();
  for(const part of s.objects){
    let root=part.name;const seen=new Set();
    while(parents.has(root)){
      if(seen.has(root))throw Error('Cyclic attachment at '+root);
      seen.add(root);root=parents.get(root);
    }
    if(!grouped.has(root))grouped.set(root,[]);
    grouped.get(root).push(part);
  }
  return grouped;
}
function choose(name){
  active=name;el('selected').value=name || '';
  const parts=groups?.get(active);
  for(const id of ['x','y','angle'])el(id).disabled=!parts || active==='Desktop';
  if(parts){const root=parts.find(p=>p.name===name) || parts[0];
    el('x').value=root.x.toFixed(2);el('y').value=root.y.toFixed(2);el('angle').value=root.yaw.toFixed(2);}
  redraw();
}
function finishCheck({errors,warnings=[]}){
  const messages = [];
  if(errors.length) messages.push('Export blocked: '+errors.join('. ')+'.');
  if(warnings.length) messages.push('Allowed overhang: '+warnings.join('. ')+'.');
  el('issues').textContent=messages.join(' ') || 'Geometry checks passed.';
  usd=errors.length?null:objectScene(scene.objects,scene.desk_width_cm,scene.desk_depth_cm,scene.desktop_shape,scene.attachments);
  el('save').disabled=!usd;
}
el('generate').onclick=async()=>{
  const reference={};
  for(const [id,key] of [['width','desk_width_cm'],['depth','desk_depth_cm']]){
    if(!el(id).reportValidity())return;if(el(id).value!=='')reference[key]=el(id).valueAsNumber;
  }
  if(!el('pitch').reportValidity())return;
  const version=capture;
  el('generate').disabled=true;el('status').textContent='Reconstructing the scene from '+images.length+' view(s)…';
  try{
    const result=await post('/generate',{images,reference,pitch_mm:el('pitch').valueAsNumber},controller.signal);
    if(version!==capture)return;
    clearScene();scene=result.scene;groups=groupParts(scene);viewport.bind(scene,result.meshes);
    el('selected').replaceChildren(...Array.from(groups.keys(),n=>new Option(n,n)));
    el('edit').hidden=el('tools').hidden=false;el('empty').hidden=true;
    choose(groups.keys().next().value);finishCheck(result);
    el('status').textContent='Generated a '+scene.desk_width_cm+' × '+scene.desk_depth_cm+' cm tabletop from '+images.length+' view(s).';
    const cal=result.calibration;
    el('status').textContent+=' '+(cal.frames.length
      ? 'ArUco detected in '+cal.frames.length+' view(s).'
      : cal.detected ? 'Markers seen, but no reliable tabletop plane. Lay the sheet flat and show more of the grid.'
                     : 'No ArUco markers detected.');
    if(cal.rim_measured)el('status').textContent+=' Circular rim measured across views.';
    if(cal.silhouettes?.length)el('status').textContent+=' Silhouettes matched: '+cal.silhouettes.join(', ')+'.';
    if(cal.positioned.length)el('status').textContent+=' Board-based placement: '+cal.positioned.join(', ')+'.';
    if(cal.estimated.length)el('status').textContent+=' Vision-only placement: '+cal.estimated.join(', ')+'.';
  }catch(e){if(version===capture)el('status').textContent=e.message;}
  finally{if(version===capture)el('generate').disabled=false;}
};
function validate(){
  const version=++editVersion; clearTimeout(checkTimer);usd=null;el('save').disabled=true;
  el('issues').textContent='Checking placement…';
  checkTimer=setTimeout(async()=>{
    try{const result=await post('/check',scene);if(version===editVersion)finishCheck(result);}
    catch(e){if(version===editVersion)el('issues').textContent=e.message;}
  },120);
}
function transform(dx,dy,degrees){
  if(!scene || !active || active==='Desktop')return;
  const parts=groups.get(active),root=parts.find(p=>p.name===active) || parts[0];
  const x=root.x,y=root.y,angle=degrees*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);
  const move=(px,py)=>[x+dx+(px-x)*c-(py-y)*s,y+dy+(px-x)*s+(py-y)*c];
  for(const part of parts){
    [part.x,part.y]=move(part.x,part.y);
    if(part.hinge)[part.hinge[0],part.hinge[1]]=move(part.hinge[0],part.hinge[1]);
    part.yaw+=degrees;
  }
  choose(active);validate();
}
el('selected').onchange=()=>choose(el('selected').value);
for(const [id,key] of [['x','x'],['y','y'],['angle','yaw']]){
  el(id).onchange=()=>{
    if(!Number.isFinite(el(id).valueAsNumber)){choose(active);return;}
    const parts=groups.get(active),root=parts.find(p=>p.name===active) || parts[0];
    const delta=el(id).valueAsNumber-root[key];
    transform(key==='x'?delta:0,key==='y'?delta:0,key==='yaw'?delta:0);
  };
}
canvas.onpointerdown=e=>{
  if(!scene || drag)return;
  const r=canvas.getBoundingClientRect(),id=viewport.hit(e.clientX-r.left,e.clientY-r.top);
  let moving=false;
  if(id>0 && e.button===0){
    const part=scene.objects[id-1];
    const entry=[...groups].find(([,items])=>items.includes(part));
    if(entry){choose(entry[0]);moving=active!=='Desktop';}
  }
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,moving};
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove=e=>{
  if(!drag || drag.id!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
  if(drag.moving){transform(...viewport.groundDelta(dx,dy),0);}
  else {viewport.azimuth-=dx*.01;viewport.elevation=Math.max(.22,Math.min(Math.PI/2,viewport.elevation+dy*.01));redraw();}
};
canvas.onpointerup=canvas.onpointercancel=e=>{if(drag?.id===e.pointerId)drag=null;};
canvas.oncontextmenu=e=>e.preventDefault();
canvas.addEventListener('wheel',e=>{if(scene){e.preventDefault();viewport.zoom=Math.max(.35,Math.min(4,viewport.zoom*Math.exp(-e.deltaY*.0015)));redraw();}},{passive:false});
el('top').onclick=()=>{viewport.azimuth=0;viewport.elevation=Math.PI/2;redraw();};
el('orbit').onclick=()=>{viewport.home();redraw();};
el('save').onclick=()=>{
  if(!usd)return;
  const url=URL.createObjectURL(new Blob([usd],{type:'text/plain'})),a=document.createElement('a');
  a.href=url;a.download='tabletop-edited.usda';a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
};
