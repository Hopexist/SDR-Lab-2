// Draws one QPSK frame. Used by the lab and by the home page.
import { createPlot, still } from './plot.js';
import { el } from './shell.js';

const DOTS = '#2f9fc4', WRONG = '#d63a3a';
const VIEW = { equalAspect: true, xLim: [-1.7, 1.7], yLim: [-1.7, 1.7], legend: false, compact: true };

// One stage of a frame. With `from`, the dots start at their place in that earlier stage.
function dots(r, i, from) {
  const at = r.stages[i], before = from === undefined ? undefined : r.stages[from];
  const s = [{ type: 'scatter', x: at.x, y: at.y, from: before, radius: 1.4, alpha: 0.7, color: DOTS, label: 'received' }];
  if (i === 3) s.push({ type: 'scatter', x: r.wrong_symbols.x, y: r.wrong_symbols.y, late: true, radius: 4, cross: true, color: WRONG, label: 'wrong' });
  return s;
}

// All four stages side by side. With `move`, each one starts from the stage before it.
export function stagePlots(box) {
  const plots = ['Matched filter', 'Frequency fixed', 'Timing fixed', 'Phase fixed'].map((name, i) => {
    const cell = el('div'), canvas = el('canvas');
    cell.append(el('h3', '', `${i + 1}. ${name}`), canvas);
    box.append(cell);
    return createPlot(canvas, { ...VIEW, name: `Constellation ${i + 1}, ${name.toLowerCase()}`, height: innerWidth < 560 ? 165 : 215 });
  });
  return (r, move) => plots.forEach((p, i) => {
    p.setData(dots(r, i, i ? i - 1 : undefined));
    if (move) p.animate(600);
  });
}

const STEPS = [
  ['Filter', 'The matched filter gathers each symbol’s energy, but the frequency is off, so the dots smear into a disc.'],
  ['Frequency', 'The receiver measures the frequency offset and removes it. The dots stop spinning, but are taken at the wrong moment.'],
  ['Timing', 'The timing loop finds the best moment to sample each symbol. Four groups appear, still turned.'],
  ['Phase', 'The carrier loop removes the turn. Red crosses are symbols that noise pushed into the wrong corner.']
];

// One large constellation with a button for each stage. play() steps through them once.
export function stagePlayer(box) {
  const canvas = el('canvas'), steps = el('div', 'seg'), words = el('p', 'step-text');
  steps.setAttribute('role', 'group');
  steps.setAttribute('aria-label', 'Receiver stage');
  const buttons = STEPS.map(([name], i) => {
    const b = el('button', '', name);
    b.type = 'button';
    b.addEventListener('click', () => { clearTimeout(timer); show(i); });
    steps.append(b);
    return b;
  });
  box.append(canvas, steps, words);
  const plot = createPlot(canvas, { ...VIEW, name: 'Constellation', height: innerWidth < 560 ? 300 : 380 });
  let frame = null, stage = 3, timer = 0;
  function show(i) {
    if (!frame) return;
    plot.setOptions({ name: `Constellation, stage ${i + 1} of 4, ${STEPS[i][0].toLowerCase()}` }).setData(dots(frame, i, stage));
    if (i !== stage) plot.animate(600);
    stage = i;
    buttons.forEach((b, n) => b.setAttribute('aria-pressed', n === i));
    words.textContent = STEPS[i][1];
  }
  function play() {
    clearTimeout(timer);
    if (still()) { show(3); return; }                 // reduced motion: go straight to the result
    stage = 0;
    show(0);
    const next = () => { show(stage + 1); if (stage < 3) timer = setTimeout(next, 1300); };
    timer = setTimeout(next, 900);
  }
  return { set(r) { frame = r; play(); }, play };
}

export function errorStrip(canvas) {
  let last = null;
  const draw = () => {
    if (!last) return;
    const w = canvas.clientWidth, h = canvas.clientHeight, d = devicePixelRatio || 1;
    canvas.width = w * d; canvas.height = h * d;
    const c = canvas.getContext('2d');
    c.scale(d, d);
    c.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--err');
    for (const b of last.wrong_bits) c.fillRect((b / last.bits) * (w - 2), 4, 2, h - 8);
    canvas.setAttribute('aria-label', `${last.errors} bit errors along a frame of ${last.bits} bits`);
  };
  new ResizeObserver(draw).observe(canvas);
  addEventListener('sdr-themechange', draw);
  return (r) => { last = r; draw(); };
}
