// Sample chronological windows so one sharp but stationary view cannot dominate.
async function extractViews(url, signal) {
  const decoder = document.createElement('video');
  decoder.preload = 'auto';
  decoder.muted = true;
  decoder.playsInline = true;
  const thumb = document.createElement('canvas');
  thumb.width = 40;
  thumb.height = 30;
  const pixels = thumb.getContext('2d', {willReadFrequently:true});
  const canvas = document.createElement('canvas');
  const chosen = [];
  const candidates = [];
  const sheet = document.createElement('canvas');
  sheet.width = 1100; sheet.height = 880;
  const grid = sheet.getContext('2d');
  grid.fillStyle = '#202020';
  grid.fillRect(0,0,sheet.width,sheet.height);

  function waitFor(event, start) {
    return new Promise((resolve, reject) => {
      signal.throwIfAborted();
      function finish(error) {
        clearTimeout(timer);
        decoder.removeEventListener(event, ready);
        decoder.removeEventListener('error', failed);
        signal.removeEventListener('abort', cancelled);
        if (error) reject(error); else resolve();
      }
      const ready = () => finish();
      const failed = () => finish(Error('Could not decode this video. Try an MP4 or choose a photo.'));
      const cancelled = () => finish(signal.reason);
      const timer = setTimeout(failed, 20000);
      decoder.addEventListener(event, ready);
      decoder.addEventListener('error', failed);
      signal.addEventListener('abort', cancelled, {once:true});
      start();
    });
  }

  try {
    await waitFor('loadeddata', () => { decoder.src = url; });
    if (!(decoder.duration > 0 && Number.isFinite(decoder.duration))) throw Error('This clip has no readable duration.');
    const scale = Math.min(1, 1280 / Math.max(decoder.videoWidth,decoder.videoHeight));
    canvas.width = Math.max(1,Math.round(decoder.videoWidth*scale));
    canvas.height = Math.max(1,Math.round(decoder.videoHeight*scale));
    for (let windowIndex = 0; windowIndex < 5; windowIndex++) {
      let best = null;
      for (let offset = 0; offset < 4; offset++) {
        const time = decoder.duration * (0.01 + 0.98*(windowIndex*4 + offset)/19);
        await waitFor('seeked', () => { decoder.currentTime = time; });
        pixels.drawImage(decoder,0,0,thumb.width,thumb.height);
        const rgba = pixels.getImageData(0,0,thumb.width,thumb.height).data;
        const gray = new Uint8Array(thumb.width*thumb.height);
        let edges = 0;
        for (let i=0; i<gray.length; i++) {
          gray[i] = (rgba[4*i]*0.299 + rgba[4*i+1]*0.587 + rgba[4*i+2]*0.114);
          if (i%thumb.width) edges += Math.abs(gray[i]-gray[i-1]);
          if (i>=thumb.width) edges += Math.abs(gray[i]-gray[i-thumb.width]);
        }
        const distance = previous => gray.reduce((sum,v,i)=>sum+Math.abs(v-previous.gray[i]),0)/gray.length;
        const novelty = chosen.length ? Math.min(...chosen.map(distance)) : 32;
        canvas.getContext('2d').drawImage(decoder,0,0,canvas.width,canvas.height);
        const item = {time,image:canvas.toDataURL('image/jpeg',0.8)};
        const index = candidates.length;
        candidates.push(item);
        const ratio = Math.min(220/canvas.width,196/canvas.height);
        const w = canvas.width*ratio, h = canvas.height*ratio;
        const x = (index%5)*220, y = Math.floor(index/5)*220;
        grid.drawImage(canvas,x+(220-w)/2,y,w,h);
        grid.fillStyle = 'white';
        grid.font = 'bold 18px sans-serif';
        grid.fillText(String(index+1),x+100,y+216);
        if (novelty < 3) continue;
        const score = edges/gray.length + Math.min(novelty,32)/2;
        if (!best || score > best.score) {
          best = {...item,score,gray};
        }
      }
      if (best) chosen.push(best);
    }
    return {chosen,candidates,sheet:sheet.toDataURL('image/jpeg',0.85)};
  } finally {
    decoder.removeAttribute('src');
    decoder.load();
  }
}

let extraction = null;
let walkaround = null;
function clearVideoViews() {
  extraction?.abort();
  extraction = null;
  walkaround = null;
  el('thumbnails').replaceChildren();
}

async function useVideoViews(url) {
  clearVideoViews();
  const controller = new AbortController();
  extraction = controller;
  resetDetection(false);
  el('aiStatus').textContent = 'Selecting views from the clip…';
  try {
    const sampling = await extractViews(url, controller.signal);
    if (controller.signal.aborted) return;
    walkaround = sampling;
    const views = sampling.chosen;
    for (const [index, item] of views.entries()) {
      const img = document.createElement('img');
      img.src = item.image;
      img.alt = 'View '+(index+1)+' at '+item.time.toFixed(1)+' seconds';
      img.width = 120;
      el('thumbnails').append(img);
    }
    el('detect').disabled = !views.length;
    el('aiStatus').textContent = views.length+' distinct view(s) selected for analysis.';
  } catch(error) {
    if (!controller.signal.aborted) el('aiStatus').textContent = error.message;
  }
}

async function viewsWithLayout(sampling) {
  if (!sampling.layout) {
    const response = await fetch('/api/layout-view',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({image:sampling.sheet})});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || 'Could not select a layout view.');
    sampling.layout = sampling.candidates[result.frame_number-1];
    if (!sampling.layout) throw Error('Invalid layout view selection.');
    sampling.overhead = result.overhead;
  }
  // The first image sets the XY frame; retain the other views for height and occlusions.
  const views = [sampling.layout, ...sampling.chosen].filter(Boolean);
  return views.filter((view, i) => views.findIndex(other => other.time === view.time) === i).slice(0, 6);
}
