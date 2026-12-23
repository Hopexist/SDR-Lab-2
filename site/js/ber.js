// The BER page: one Eb/N0 at a time through sdrsim's Monte Carlo harness, against theory.
import { copyLink, fold, group, readHash, seed, select, slider, writeHash } from './controls.js';
import { Stopped, call, restart, showLoader, start } from './engine.js';
import { createPlot } from './plot.js';
import { createScale } from './scale.js';
import { $, count, el, sci, sentence, shortcut } from './shell.js';

const CASES = {
  awgn: { name: 'Noise only', theory: 'Theory' },
  phase: { name: 'Fixed phase error', theory: 'Theory', value: { label: 'Phase error', min: 0, max: 40, step: 1, unit: '°', start: 10 } },
  rician: { name: 'Fading', theory: 'Theory', value: { label: 'Direct over scattered power (K); 0 is Rayleigh', min: 0, max: 20, step: 0.5, start: 0 } },
  echo: { name: 'Echo one symbol late, no equalizer', theory: 'Theory', value: { label: 'Echo strength', min: 0, max: 0.9, step: 0.05, start: 0.4 } },
  adc: { name: 'ADC with few bits', theory: 'Theory, rounding as noise', value: { label: 'Bits', min: 1, max: 8, step: 1, unit: 'bit', start: 3 } },
  modem: { name: 'Full receiver, finds everything itself', theory: 'Theory, ideal receiver' }
};
const NOTES = {
  adc: 'This theory treats rounding as extra noise. It is close from 3 bits up and too pessimistic at 1 and 2.',
  modem: 'Each frame of 20,000 bits has a random delay, phase and frequency offset. The gap to theory is the cost of finding them. Below 3 dB no interval is given: the carrier loop can slip, and then errors come in bursts.',
  rician: 'Every symbol fades independently, and the receiver knows each fade.'
};

const plot = createPlot($('plot'), {
  name: 'Bit error rate', height: 420, yScale: 'log', xLabel: 'Eb/N0 (dB)', yLabel: 'Bit error rate', xUnit: 'dB'
});
let theory = null, points = [], shown = null, running = false, stopping = false, valueControl = null, plan = 0;

// ---------- controls ----------
const kase = select({ key: 'case', label: 'What to measure', options: Object.entries(CASES).map(([k, c]) => [k, c.name]) }, () => { showValue(); changed(); });
const from = slider({ key: 'start', label: 'From', min: 0, max: 30, step: 1, unit: 'dB' }, changed);
const to = slider({ key: 'stop', label: 'To', min: 0, max: 30, step: 1, unit: 'dB' }, changed);
const step = select({ key: 'step', label: 'Step', options: [[0.5, '0.5 dB'], [1, '1 dB'], [2, '2 dB']] }, changed);
const target = select({
  key: 'target_errors', label: 'Errors per point', options: [[30, '30, rough'], [100, '100, about ±20%'], [400, '400, about ±10%']],
  help: 'Each point stops at this many errors or at the bit limit, whichever comes first.'
}, changed);
const limit = select({ key: 'max_bits', label: 'Bit limit per point', options: [[200000, '200,000'], [1000000, '1 million'], [5000000, '5 million']] }, changed);
const seeds = seed(changed);
const fixed = [kase, from, to, step, target, limit, seeds];
const valueBox = el('div');
$('link-controls').append(group('Link', [kase.el, valueBox]));
$('more-controls').append(group('Eb/N0 range', [from.el, to.el, step.el]), group('Accuracy', [target.el, limit.el, seeds.el]));

function showValue(v) {
  const spec = CASES[kase.get()].value;
  valueControl = spec ? slider({ key: 'value', ...spec }, changed) : null;
  if (valueControl) valueControl.set(v ?? spec.start);
  valueBox.replaceChildren(...(valueControl ? [valueControl.el] : []));
}
function read() {
  const s = { value: valueControl ? valueControl.get() : 0 };
  for (const c of fixed) s[c.key] = c.get();
  return s;
}
function changed() {
  writeHash(read());
  $('stale').hidden = running || !points.length || Object.entries(read()).every(([k, v]) => shown[k] === v);
}

// ---------- drawing ----------
function draw(saved) {
  const pick = (f) => points.filter(f);
  const xy = (list, y) => ({ x: list.map((p) => p.ebn0_db), y: list.map(y) });
  const measured = pick((p) => p.errors && p.interval), bursts = pick((p) => p.errors && !p.interval), none = pick((p) => !p.errors);
  const series = [];
  if (theory) series.push({ type: 'line', label: CASES[shown.case].theory, color: '--theory', ...theory });
  if (measured.length) {
    series.push({
      type: 'errorbar', label: 'Measured, 95% interval', color: '--measured', ...xy(measured, (p) => p.ber), radius: 4,
      yLow: measured.map((p) => p.interval[0]), yHigh: measured.map((p) => p.interval[1]), info: measured.map((p) => `${p.errors} errors`)
    });
  }
  if (bursts.length) series.push({ type: 'scatter', label: 'Measured, no valid interval', color: '--bursts', cross: true, radius: 4, ...xy(bursts, (p) => p.ber) });
  if (none.length) series.push({ type: 'upper', label: 'No errors: upper bound', color: '--measured', ...xy(none, (p) => (p.interval ? p.interval[1] : 1)) });
  const lowest = Math.min(...points.map((p) => (p.errors ? (p.interval ? p.interval[0] : p.ber) : p.interval ? p.interval[1] / 10 : 1)), 0.1);
  // Theory can fall far below anything a short run can see, so the axis follows the measurements.
  const least = theory ? Math.min(...theory.y) : 1;
  const floor = 10 ** Math.floor(Math.log10(Math.max(Math.min(lowest, least), points.length ? lowest / 10 : 1e-6)));
  plot.setOptions({ yLim: [floor, 1], xLim: [shown.start - 0.3, shown.stop + 0.3] }).setData(series);

  $('rows').replaceChildren(...points.map((p) => {
    const tr = el('tr');
    const cells = [p.ebn0_db.toFixed(1), count(p.errors), count(p.bits), p.errors ? sci(p.ber) : `below ${sci(p.interval ? p.interval[1] : 1, 1)}`,
      p.interval ? `${sci(p.interval[0], 1)} to ${sci(p.interval[1], 1)}` : 'not valid', sci(p.theory), p.seed];
    for (const c of cells) tr.append(el('td', 'num', c));
    return tr;
  }));
  strip();
  $('case').textContent = CASES[shown.case].name + (CASES[shown.case].value ? `, ${CASES[shown.case].value.label.split(' (')[0].toLowerCase()} ${shown.value}${CASES[shown.case].value.unit || ''}` : '');
  $('note').textContent = NOTES[shown.case] || '';
  $('note').hidden = !NOTES[shown.case];
  $('prov').textContent = `${saved ? 'Saved example, not a live run · ' : ''}Seed ${shown.seed} · ${count(points.reduce((a, p) => a + p.errors, 0))} errors in ${count(points.reduce((a, p) => a + p.bits, 0))} bits`;
}

function verdict(how) {
  const valid = points.filter((p) => p.interval);
  const inside = valid.filter((p) => p.theory >= p.interval[0] && p.theory <= p.interval[1]).length;
  let text = `${how} ${points.length} of ${plan} points measured.`;
  if (valid.length) text += ` Theory is inside ${inside} of ${valid.length} intervals.`;
  if (valid.length && !['modem', 'adc'].includes(shown.case)) text += ' About 1 in 20 should miss by chance.';
  $('verdict').textContent = text;
}

// ---------- the strip on top: totals, and the newest point on a scale ----------
const setScale = createScale($('scale'));
function strip() {
  const total = (k) => points.reduce((a, p) => a + p[k], 0), p = points[points.length - 1];
  const items = [['Errors counted', count(total('errors')), `in ${count(total('bits'))} bits`], ['Points', String(points.length), `of ${plan}`]];
  if (p) items.push([`BER at ${p.ebn0_db} dB`, p.errors ? sci(p.ber) : `below ${sci(p.interval[1], 1)}`]);
  $('readings').replaceChildren(...items.map(([name, value, rest]) => {
    const div = el('div'), dd = el('dd', '', value);
    if (rest) dd.append(el('small', '', ' ' + rest));
    div.append(el('dt', '', name), dd);
    return div;
  }));
  $('scale').hidden = !p;
  if (!p) return;
  setScale({
    log: true, measured: p.ber, interval: p.interval, theory: p.theory,
    measuredText: p.interval ? `Measured at ${p.ebn0_db} dB, 95% interval ${p.errors ? sci(p.interval[0], 1) : '0'} to ${sci(p.interval[1], 1)}` : `Measured at ${p.ebn0_db} dB, no valid interval`,
    theoryText: `${CASES[shown.case].theory} ${sci(p.theory)}`
  });
}

// ---------- running ----------
function buttons() {
  $('run').disabled = running;
  $('stop').disabled = !running || stopping;
  $('stop').textContent = stopping ? 'Stopping…' : 'Stop';
  $('bar').hidden = !running;
}

async function run() {
  if (running) return;
  const s = read();
  if (s.stop < s.start) { $('verdict').textContent = '“To” must not be below “From”.'; return; }
  const dbs = [];
  for (let i = 0; s.start + i * s.step <= s.stop + 1e-9; i++) dbs.push(s.start + i * s.step);
  running = true; stopping = false;
  shown = s; theory = null; points = []; plan = dbs.length;
  $('bar').max = plan; $('bar').value = 0;
  $('stale').hidden = $('problem').hidden = true;
  buttons();
  draw();
  let how = 'Finished.';
  try {
    $('verdict').textContent = 'Waiting for Python…';
    theory = await call('ber_theory', s);
    draw();
    plot.animate(700);
    for (const db of dbs) {
      if (stopping) break;
      $('verdict').textContent = `Measuring ${db} dB, point ${points.length + 1} of ${plan}…`;
      plot.setOptions({ marker: db });
      points.push(await call('ber_point', { ...s, ebn0_db: db }));
      $('bar').value = points.length;
      draw();
    }
    if (stopping && points.length < plan) how = 'Stopped.';
  } catch (e) {
    how = 'Stopped.';
    if (!(e instanceof Stopped)) {
      $('problem').textContent = `The simulation failed. ${sentence(e.message)} Finished points are kept.`;
      $('problem').hidden = false;
    }
  }
  running = stopping = false;
  plot.setOptions({ marker: null });
  buttons();
  verdict(how);
  changed();
}

// Let the current point finish if it is quick. Otherwise end Python, and drop that point: a partial count isn't shown.
function stop() {
  if (!running || stopping) return;
  stopping = true;
  buttons();
  const n = points.length;
  setTimeout(() => { if (stopping && points.length === n) restart(); }, 700);
}

// ---------- page ----------
$('run').addEventListener('click', () => { run(); $('stop').focus(); });
$('stop').addEventListener('click', () => { stop(); $('run').disabled = false; $('run').focus(); });
copyLink($('link'));
shortcut('r', 'Run', run);
shortcut('s', 'Stop', stop);
showLoader($('loader'));
buttons();
fold($('more'));

const example = await (await fetch('examples/ber.json')).json();
const wanted = readHash(), linked = Object.hasOwn(CASES, wanted.case);
const initial = linked ? { ...example.settings, ...wanted } : example.settings;
for (const c of fixed) c.set(initial[c.key]);
showValue(linked ? initial.value : undefined);
shown = example.settings; theory = example.theory; points = example.points; plan = points.length;
draw(true);
plot.animate(700);
verdict('Saved example:');
if (linked) changed();
if (!navigator.connection?.saveData) start();
