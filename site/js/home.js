// Home: "Run it" loads Python only when pressed, then sends one frame through the real receiver.
import { call, showLoader } from './engine.js';
import { $, count, sci, sentence } from './shell.js';
import { stagePlots } from './view-qpsk.js';

let draw = null, seed = 1;
$('run').addEventListener('click', async () => {
  const button = $('run');
  button.disabled = true;
  if ($('live').hidden) {
    $('live').hidden = false;
    showLoader($('loader'));
  }
  try {
    const { settings } = await (await fetch('examples/qpsk.json')).json();
    const r = await call('run_lab', { ...settings, seed });
    if (!draw) { $('live-result').hidden = false; draw = stagePlots($('stages')); }
    draw(r);
    const bound = r.interval ? `95% interval ${sci(r.interval[0], 1)} to ${sci(r.interval[1], 1)}` : 'no valid interval: the errors come in bursts';
    $('result').textContent = `${count(r.errors)} errors in ${count(r.bits)} bits at ${settings.ebn0_db} dB, seed ${r.seed} (${bound}). The receiver found the frequency offset: ${(r.frequency * 100).toFixed(2)}%, true value ${settings.frequency * 100}%.`;
    seed += 1;
    button.textContent = 'Run it again with a new seed';
  } catch (e) {
    $('result').textContent = `The run failed. ${sentence(e.message)}`;
  }
  button.disabled = false;
});
