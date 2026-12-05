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

attachPipelinePanel(() => (lastResult ? exportScene() : null));
