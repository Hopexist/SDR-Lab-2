// Home: a saved frame plays at once. "Run it" loads Python only when pressed, then sends a new frame.
import { call, showLoader } from './engine.js';
import { $, count, sci, sentence } from './shell.js';
import { stagePlayer, stagePlots } from './view-qpsk.js';

const player = stagePlayer($('player'));
const four = stagePlots($('stages'));           // always the saved frame, which the captions describe
let seed = 1, settings = null, asked = false;

function report(r, saved) {
  const bound = r.interval ? `95% interval ${sci(r.interval[0], 1)} to ${sci(r.interval[1], 1)}` : 'no valid interval: the errors come in bursts';
  $('result').textContent = `${saved ? 'Saved example, not a live run: ' : ''}${count(r.errors)} errors in ${count(r.bits)} bits at ${settings.ebn0_db} dB, seed ${r.seed} (${bound}).`;
}

async function example() {
  const response = await fetch('examples/qpsk.json');
  if (!response.ok) throw new Error('could not load the saved example');
  return response.json();
}

$('run').addEventListener('click', async () => {
  const button = $('run');
  button.disabled = true;
  if (!asked) { asked = true; $('loader').hidden = false; showLoader($('loader')); }
  try {
    settings ||= (await example()).settings;
    const r = await call('run_lab', { ...settings, seed });
    player.set(r);
    report(r, false);
    seed += 1;
    button.textContent = 'Run it again with a new seed';
  } catch (e) {
    $('result').textContent = `The run failed. ${sentence(e.message)}`;
  }
  button.disabled = false;
});

try {
  const saved = await example();
  settings = saved.settings;
  four(saved.result);
  if (!asked) { player.set(saved.result); report(saved.result, true); }
} catch (e) {
  if (!asked) $('result').textContent = sentence(e.message);
}
