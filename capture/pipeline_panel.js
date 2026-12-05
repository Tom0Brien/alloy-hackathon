// 'Save to pipeline' and 'Run on Antioch' for both capture pages. getUsd() returns the current USD
// text, or null when there is nothing exportable. Needs elements: refHeight, sceneName, robot, seeds,
// pipeSave, pipeRun, pipeOut, pipeVideo; and the server's /api/save and /api/run endpoints.
function attachPipelinePanel(getUsd) {
  const pipeOut = text => { el('pipeOut').hidden = false; el('pipeOut').textContent = text; };
  el('pipeSave').onclick = async () => {
    const usda = getUsd();
    if (!usda) { pipeOut('Generate a scene (and fix any blocking geometry issues) first.'); return; }
    if (!el('refHeight').reportValidity() || el('refHeight').value === '') {
      pipeOut('Enter the desk height above the floor: the robot needs to know where the floor is.'); return;
    }
    el('pipeSave').disabled = true; pipeOut('Saving and validating…');
    try {
      const response = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({name: el('sceneName').value, usda, robot: el('robot').value})});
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
}
