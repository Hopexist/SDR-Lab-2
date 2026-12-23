// An instrument scale: one measurement, its 95% interval, and theory on the same axis.
import { el } from './shell.js';

const MEASURED = '#c76b00', THEORY = '#2f6fe0';      // the same colors as in the plots
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const power10 = (e) => '10' + [...String(e)].map((c) => SUP[c]).join('');

function svg(tag, attributes) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  return e;
}

// Range and ticks. The log scale covers whole decades, the linear one steps of 10 dB beyond `min` and `max`.
function axis(spec) {
  const values = [spec.measured, spec.theory, ...(spec.interval || [])].filter((v) => Number.isFinite(v) && (!spec.log || v > 0));
  const at = spec.log ? Math.log10 : (v) => v / 10;
  let lo = Math.floor(Math.min(...values.map(at)) + 1e-9), hi = Math.ceil(Math.max(...values.map(at)) - 1e-9);
  if (spec.log) { hi = Math.min(0, hi); lo = Math.min(lo, hi - 2); } else { lo = Math.min(lo, spec.min / 10); hi = Math.max(hi, spec.max / 10); }
  const minor = [];
  for (let d = lo; d < hi; d++) for (let k = 1; k < (spec.log ? 9 : 5); k++) minor.push(spec.log ? d + Math.log10(k + 1) : d + k / 5);
  return { lo, hi, at, minor };
}

// set({ log, min, max, measured, interval, theory, measuredText, theoryText })
export function createScale(box) {
  const legend = el('p', 'scale-key'), holder = el('div', 'scale');
  holder.setAttribute('aria-hidden', 'true');          // the legend states every value in words
  box.append(legend, holder);
  let spec = null;

  function draw() {
    const W = holder.clientWidth;
    if (!spec || !W) return;
    const { lo, hi, at, minor } = axis(spec), pad = 14, y = 30;
    const x = (v) => pad + ((at(v) - lo) / (hi - lo)) * (W - 2 * pad), px = (t) => pad + ((t - lo) / (hi - lo)) * (W - 2 * pad);
    const out = svg('svg', { width: W, height: 54 });
    const line = (x1, y1, x2, y2, extra) => out.append(svg('line', { x1, y1, x2, y2, class: 'tick', ...extra }));
    line(pad, y, W - pad, y);
    if ((W - 2 * pad) / (hi - lo) > 45) for (const t of minor) line(px(t), y - 5, px(t), y);
    const every = Math.ceil(((hi - lo) * 38) / (W - 2 * pad));
    for (let d = lo; d <= hi; d++) {
      line(px(d), y - 10, px(d), y);
      if ((d - lo) % every) continue;
      const text = svg('text', { x: px(d), y: 48, 'text-anchor': 'middle' });
      text.textContent = spec.log ? power10(d) : d * 10;
      out.append(text);
    }
    const zero = spec.log && spec.measured === 0;
    if (spec.interval) {
      const from = zero ? pad : x(Math.max(spec.interval[0], 10 ** lo)), to = x(spec.interval[1]);
      out.append(svg('line', { x1: from, x2: to, y1: y - 5, y2: y - 5, stroke: MEASURED, 'stroke-width': 6 }));
    }
    if (!zero) out.append(svg('circle', { cx: x(spec.measured), cy: y - 5, r: 5.5, fill: MEASURED, class: 'dot' }));
    if (spec.theory !== null) out.append(svg('path', { d: `M${x(spec.theory) - 6} 3h12l-6 11z`, fill: THEORY }));
    holder.replaceChildren(out);
  }
  new ResizeObserver(draw).observe(holder);
  return (next) => {
    spec = next;
    const key = (cls, text) => { const s = el('span', 'key ' + cls); s.append(el('i'), text); return s; };
    legend.replaceChildren(key(spec.interval ? 'measured' : 'point', spec.measuredText), key(spec.theory === null ? 'none' : 'theory', spec.theoryText));
    draw();
  };
}
