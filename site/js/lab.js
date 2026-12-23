// The live lab: controls on the left, one run of the real sdrsim package drawn on the right.
import { copyLink, fold, group, readHash, section, seed, select, slider, writeHash } from './controls.js';
import { Stopped, call, onState, showLoader, start } from './engine.js';
import { createPlot } from './plot.js';
import { createScale } from './scale.js';
import { $, count, el, sci, sentence, shortcut } from './shell.js';
import { errorStrip, stagePlots } from './view-qpsk.js';

// ---------- what each tab offers ----------
const TONE = { key: 'tone', label: 'Message tone', min: 300, max: 4500, step: 100, unit: 'Hz' };
const PHASE = ['Phase offset', [{ key: 'phase_deg', bare: true, label: 'Phase', min: -180, max: 180, step: 5, unit: '°', start: 40 }]];
const IQ = ['IQ imbalance', [
  { key: 'iq_gain_db', label: 'Gain error', min: -3, max: 3, step: 0.1, unit: 'dB', start: 1 },
  { key: 'iq_phase_deg', label: 'Phase error', min: -20, max: 20, step: 1, unit: '°', start: 5 }]];
const DC = ['DC offset', [{ key: 'dc', bare: true, label: 'Offset', min: 0, max: 0.5, step: 0.01, start: 0.05 }]];
const ADC = ['ADC bits', [{ key: 'adc_bits', bare: true, label: 'Bits', min: 1, max: 12, step: 1, unit: 'bit', start: 4 }]];

const MODES = {
  qpsk: {
    signal: [[slider, { key: 'ebn0_db', label: 'Eb/N0', min: 0, max: 14, step: 0.5, unit: 'dB' }]],
    channel: [
      ['Frequency offset', [{ key: 'frequency', label: 'Offset, % of the symbol rate', min: -8, max: 8, step: 0.1, unit: '%', scale: 0.01, start: 2 }]],
      PHASE,
      ['Timing delay', [{ key: 'delay', bare: true, label: 'Delay', min: 0, max: 1, step: 0.05, unit: 'sym', start: 0.3 }]],
      ['Phase noise', [{ key: 'linewidth', label: 'Linewidth, 10⁻⁵ of the symbol rate', min: 0, max: 50, step: 1, scale: 1e-5, start: 1 }]],
      ['Echo', [{ key: 'echo', label: 'Echo strength, one symbol late', min: 0, max: 0.9, step: 0.05, start: 0.3 }]],
      ['Clock error', [{ key: 'clock_ppm', bare: true, label: 'Error', min: -200, max: 200, step: 10, unit: 'ppm', start: 50 }]],
      IQ, DC, ADC]
  },
  am: {
    signal: [
      [select, { key: 'kind', label: 'Modulation and detector', options: [['envelope', 'With carrier, envelope detector'], ['coherent', 'With carrier, coherent detector'], ['sc', 'No carrier, coherent detector']] }],
      [slider, { key: 'gamma_db', label: 'Input SNR (γ), in the 5 kHz message band', min: -10, max: 40, step: 1, unit: 'dB' }],
      [slider, { key: 'mu', label: 'Modulation index (μ)', min: 0.1, max: 1.5, step: 0.05, help: 'Above 1 the envelope folds over. Has no effect without a carrier.' }],
      [slider, TONE]],
    channel: [
      ['Frequency offset', [{ key: 'frequency', bare: true, label: 'Offset', min: -2000, max: 2000, step: 5, unit: 'Hz', start: 50 }]],
      PHASE,
      ['Phase noise', [{ key: 'linewidth', bare: true, label: 'Linewidth', min: 0, max: 100, step: 1, unit: 'Hz', start: 5 }]],
      IQ, DC, ADC]
  },
  fm: {
    signal: [
      [slider, { key: 'cnr_db', label: 'Carrier-to-noise ratio, in the Carson bandwidth', min: 0, max: 30, step: 0.5, unit: 'dB' }],
      [slider, { key: 'beta', label: 'Modulation index (β)', min: 1, max: 10, step: 0.5 }],
      [slider, TONE]],
    channel: [
      ['Frequency offset', [{ key: 'frequency', bare: true, label: 'Offset', min: -20, max: 20, step: 0.5, unit: 'kHz', scale: 1000, start: 5 }]],
      ['Phase noise', [{ key: 'linewidth', bare: true, label: 'Linewidth', min: 0, max: 1000, step: 10, unit: 'Hz', start: 100 }]],
      ['Echo', [
        { key: 'echo', label: 'Echo strength', min: 0, max: 0.9, step: 0.05, start: 0.3 },
        { key: 'echo_delay', label: 'Echo delay, in samples of 1.04 µs', min: 1, max: 40, step: 1, start: 10 }]],
      IQ, DC, ADC]
  }
};

// ---------- plots ----------
const drawStages = stagePlots($('stages')), drawStrip = errorStrip($('strip'));
const spectrum = createPlot($('spectrum'), { name: 'Spectrum', height: 260, yLabel: 'Power density (dB)' });
const signal = createPlot($('signal'), { name: 'Signal', height: 260, yLabel: 'In-phase amplitude' });
const plane = createPlot($('plane'), { name: 'I/Q plane', height: 340, equalAspect: true, xLabel: 'In phase', yLabel: 'Quadrature' });
const message = createPlot($('message'), { name: 'Recovered message', height: 260, xLabel: 'Time (ms)', yLabel: 'Amplitude' });
const BLUE = '--theory', ORANGE = '--measured', RED = '--wrong';

// With `move`, lines draw in and dots move. Not while a slider is dragged: only for a new tab, or when Run is pressed.
function draw(r, move) {
  const qpsk = r.mode === 'qpsk';
  for (const e of document.querySelectorAll('[data-for]')) e.hidden = (e.dataset.for === 'qpsk') !== qpsk;
  const hz = qpsk ? 1 : 1e3;
  const top = Math.max(...r.spectrum.sent, ...r.spectrum.received);
  spectrum.setOptions({ xLabel: qpsk ? 'Frequency (symbol rates)' : 'Frequency (kHz)', yLim: [top - 60, top + 5] }).setData([
    { type: 'line', label: 'Received', color: BLUE, x: r.spectrum.f.map((f) => f / hz), y: r.spectrum.received },
    { type: 'line', label: 'Sent', color: ORANGE, x: r.spectrum.f.map((f) => f / hz), y: r.spectrum.sent }]);
  signal.setOptions({ xLabel: qpsk ? 'Time (symbols)' : 'Time (ms)' }).setData([
    { type: 'line', label: 'Received', color: BLUE, lineWidth: 1, x: r.signal.t, y: r.signal.received },
    { type: 'line', label: 'Sent', color: ORANGE, x: r.signal.t, y: r.signal.sent }]);
  if (move) for (const p of [spectrum, signal]) p.animate(500);
  if (qpsk) { drawStages(r, move); drawStrip(r); return; }
  plane.setData([
    { type: 'scatter', label: 'Received', color: BLUE, radius: 1.3, alpha: 0.5, ...r.iq },
    { type: 'scatter', label: 'Sent', color: ORANGE, radius: 1.6, ...r.iq_sent }]);
  message.setData([
    { type: 'line', label: 'Recovered', color: BLUE, lineWidth: 1.2, x: r.message.t, y: r.message.recovered },
    { type: 'line', label: 'Sent', color: ORANGE, x: r.message.t, y: r.message.sent },
    { type: 'line', label: 'Error', color: RED, lineWidth: 1, dash: [4, 3], x: r.message.t, y: r.message.error }]);
  if (move) message.animate(500);
}

// ---------- readouts ----------
const setScale = createScale($('scale'));
function readouts(items) {
  $('readings').replaceChildren(...items.map(([name, value, rest]) => {
    const div = el('div'), dd = el('dd', '', value);
    if (rest) dd.append(el('small', '', ' ' + rest));
    div.append(el('dt', '', name), dd);
    return div;
  }));
}

function describe(s, r, saved) {
  const from = saved ? 'Saved example, not a live run · ' : '';
  if (r.mode === 'qpsk') {
    readouts([
      ['Bit errors', count(r.errors), `of ${count(r.bits)}`],
      ['Measured BER', r.errors ? sci(r.ber) : `below ${sci(r.interval[1], 1)}`]]);
    setScale({
      log: true, measured: r.ber, interval: r.interval, theory: r.theory,
      measuredText: r.interval ? `Measured, 95% interval ${r.errors ? sci(r.interval[0], 1) : '0'} to ${sci(r.interval[1], 1)}` : 'Measured, no valid interval',
      theoryText: `Theory, noise only ${sci(r.theory)}`
    });
    const found = s.frequency == null ? '' : ` The receiver measured a frequency offset of ${(r.frequency * 100).toFixed(2)}% (true value ${(s.frequency * 100).toFixed(1)}%).`;
    let text;
    if (r.missing) text = `The receiver lost the frame: ${count(r.missing)} bits never came out, and they count as errors.`;
    else if (r.slipped) text = 'The errors come in long blocks, so the carrier loop slipped a quarter turn or never locked. No interval is given, because intervals assume that errors are independent.';
    else if (!r.errors) text = `No errors in this frame. That shows only that the BER is probably below ${sci(r.interval[1], 1)}.`;
    else {
      const inside = r.theory >= r.interval[0] && r.theory <= r.interval[1];
      text = `Noise-only theory is ${inside ? 'inside' : 'outside'} the interval.` + (r.errors < 100 ? ` With only ${r.errors} error${r.errors > 1 ? 's' : ''} this is a rough BER; the BER page measures it properly.` : '');
    }
    $('explain').textContent = text + (r.missing ? '' : found);
    $('prov').textContent = `${from}Seed ${r.seed} · one frame · ${count(r.bits)} bits · ${count(r.errors)} errors`;
    return;
  }
  const am = r.mode === 'am';
  readouts([['Output SNR', r.snr_db.toFixed(1), 'dB'], [am ? 'Input SNR (γ)' : 'Carrier-to-noise', String(am ? s.gamma_db : s.cnr_db), 'dB']]);
  setScale({
    min: am ? -10 : 0, max: am ? 40 : 70, measured: r.snr_db, interval: null, theory: r.theory_db,
    measuredText: `Measured ${r.snr_db.toFixed(1)} dB`, theoryText: r.theory_db === null ? 'Theory: no formula' : `Theory ${r.theory_db.toFixed(1)} dB`
  });
  let text = 'AM and FM carry no bits, so the result is the SNR of the recovered tone. Distortion counts as noise.';
  if (r.theory_db !== null && r.mode === 'fm') text += ' Theory is Rice’s click model, an approximation near the threshold.';
  if (r.theory_db === null) text += ' There is no simple formula for these settings, so none is shown.';
  $('explain').textContent = text;
  $('prov').textContent = `${from}Seed ${r.seed} · one run · ${(r.seconds * 1000).toFixed(0)} ms of signal`;
}

// ---------- running ----------
const defaults = {};           // per mode, from the saved examples
let mode = 'qpsk', controls = [], sections = [], live = false, running = false, queued = false, timer = 0;

function read() {
  const s = { mode };
  for (const c of controls) s[c.key] = c.get();
  for (const c of sections) c.read(s);
  if (mode === 'qpsk' && s.echo !== null) s.echo_delay = 4;     // samples, so one symbol
  return s;
}

async function run(move) {
  if (running) { queued = true; return; }
  running = true;
  live = true;
  start();
  $('run').textContent = 'Running…';
  const s = read();
  try {
    const r = await call('run_lab', s);
    if (s.mode === mode) { draw(r, move === true); describe(s, r, false); }
    $('problem').hidden = true;
  } catch (e) {
    if (!(e instanceof Stopped)) {
      $('problem').textContent = `This run failed. ${sentence(e.message)} The plots show the previous run.`;
      $('problem').hidden = false;
    }
  }
  running = false;
  $('run').textContent = 'Run';
  if (queued) { queued = false; run(); }
}

function summary() {
  const on = sections.filter((c) => c.isOn()).length;
  $('channel-summary').textContent = `Channel settings (${on} on)`;
}
function changed() {
  summary();
  writeHash(read());
  clearTimeout(timer);
  timer = setTimeout(() => run(), 200);
}

function apply(settings) {
  for (const c of controls) c.set(settings[c.key]);
  for (const c of sections) c.write(settings);
  summary();
}

async function show(next, settings) {
  mode = next;
  for (const t of document.querySelectorAll('[role=tab]')) {
    const on = t.dataset.mode === mode;
    t.setAttribute('aria-selected', on);
    t.tabIndex = on ? 0 : -1;
  }
  $('lab').setAttribute('aria-labelledby', `tab-${mode}`);
  const def = MODES[mode];
  controls = [...def.signal.map(([make, o]) => make(o, changed)), seed(changed)];
  sections = def.channel.map(([title, sliders]) => section(title, sliders, changed));
  $('signal-controls').replaceChildren(group('Signal', controls.map((c) => c.el)));
  $('channel-controls').replaceChildren(group('Channel', sections.map((c) => c.el)));

  const response = await fetch(`examples/${mode}.json`);
  if (!response.ok) throw new Error('could not load the saved example');
  const example = await response.json();
  if (mode !== next) return;                       // another tab was chosen meanwhile
  defaults[mode] = example.settings;
  apply(settings ? { ...example.settings, ...blank(), ...settings } : example.settings);
  draw(example.result, true);
  describe(example.settings, example.result, true);
  if (settings || live) run();
}
// A link lists only what is on, so everything it leaves out is off.
const blank = () => Object.fromEntries(MODES[mode].channel.flatMap(([, s]) => s.map((o) => [o.key, null])));

// ---------- page ----------
const tabs = [...document.querySelectorAll('[role=tab]')];
tabs.forEach((t, i) => {
  t.addEventListener('click', () => { if (t.dataset.mode !== mode) show(t.dataset.mode).then(() => writeHash(read())); });
  t.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    next.click();
  });
});
$('run').addEventListener('click', () => run(true));
$('reset').addEventListener('click', () => { apply(defaults[mode]); changed(); });
copyLink($('link'));
shortcut('r', 'Run', () => run(true));
fold($('channel'));

showLoader($('loader'));
onState((s) => { $('run').disabled = s.phase === 'failed'; });
const wanted = readHash();
const linked = Object.hasOwn(MODES, wanted.mode);
// The example comes first, so a slow connection shows it before the much larger download starts.
try { await show(linked ? wanted.mode : 'qpsk', linked ? wanted : null); }
catch (e) { $('problem').textContent = sentence(e.message); $('problem').hidden = false; }
// Load Python now, unless the visitor asked their browser to save data: then wait for Run or a changed setting.
if (!navigator.connection?.saveData) start();
