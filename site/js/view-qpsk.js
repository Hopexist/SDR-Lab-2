// Draws one QPSK frame. Used by the lab and by the home page.
import { createPlot } from './plot.js';
import { el } from './shell.js';

const DOTS = '#2f9fc4', WRONG = '#d63a3a';

export function stagePlots(box) {
  const plots = ['Matched filter', 'Frequency fixed', 'Timing fixed', 'Phase fixed'].map((name, i) => {
    const cell = el('div'), canvas = el('canvas');
    cell.append(el('h3', '', `${i + 1}. ${name}`), canvas);
    box.append(cell);
    return createPlot(canvas, {
      name: `Constellation ${i + 1}, ${name.toLowerCase()}`, equalAspect: true, height: innerWidth < 560 ? 165 : 215,
      xLim: [-1.7, 1.7], yLim: [-1.7, 1.7], legend: false
    });
  });
  return (r) => plots.forEach((p, i) => {
    const s = [{ type: 'scatter', x: r.stages[i].x, y: r.stages[i].y, radius: 1.4, alpha: 0.6, color: DOTS, label: 'received' }];
    if (i === 3) s.push({ type: 'scatter', x: r.wrong_symbols.x, y: r.wrong_symbols.y, radius: 4, cross: true, color: WRONG, label: 'wrong' });
    p.setData(s);
  });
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
