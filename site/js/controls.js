// Form controls with the look of sdr-web. Each one is { el, key, get(), set(value) } and calls `changed` on input.
import { el } from './shell.js';

let uid = 0;
const id = () => 'c' + ++uid;
const clean = (v) => Number(v.toPrecision(12));    // 7 * 0.01 is 0.07, not 0.07000000000000001

// `bare` hides a label that only repeats its heading. `scale` turns the number shown into the value sent to Python: 2 (%) -> 0.02.
export function slider({ key, label, min, max, step, unit = '', scale = 1, help, bare }, changed) {
  const box = el('div', 'ctl'), lab = el('label', bare ? 'sr-only' : '', label), row = el('div', 'ctl-row');
  const range = el('input'), number = el('input', 'num');
  range.type = 'range';
  number.type = 'number';
  lab.htmlFor = range.id = id();
  for (const i of [range, number]) { i.min = min; i.max = max; i.step = step; }
  number.setAttribute('aria-label', label + (unit ? `, in ${unit}` : ''));
  if (unit) range.setAttribute('aria-describedby', (number.id = id()));
  let shown = min;
  const put = (v) => { shown = Math.min(max, Math.max(min, v)); range.value = shown; number.value = shown; };
  range.addEventListener('input', () => { put(+range.value); changed(); });
  number.addEventListener('change', () => { put(number.value === '' ? shown : +number.value); changed(); });
  row.append(range, number, el('span', 'unit', unit));
  box.append(lab, row);
  if (help) box.append(el('p', 'help', help));
  return { el: box, key, get: () => clean(shown * scale), set: (v) => { if (Number.isFinite(+v)) put(clean(v / scale)); } };
}

export function select({ key, label, options, help }, changed) {
  const box = el('div', 'ctl'), lab = el('label', '', label), sel = el('select');
  lab.htmlFor = sel.id = id();
  for (const [value, text] of options) { const o = el('option', '', text); o.value = value; sel.append(o); }
  sel.addEventListener('change', () => changed());
  box.append(lab, sel);
  if (help) box.append(el('p', 'help', help));
  const numeric = typeof options[0][0] === 'number';
  return {
    el: box, key, get: () => (numeric ? +sel.value : sel.value),
    set: (v) => { if (options.some(([o]) => String(o) === String(v))) sel.value = v; }
  };
}

export function seed(changed) {
  const box = el('div', 'ctl ctl-number'), lab = el('label', '', 'Seed'), input = el('input');
  const next = el('button', 'btn', 'New seed');
  input.type = 'number'; input.min = 0; input.max = 999999; input.step = 1;
  lab.htmlFor = input.id = id();
  next.type = 'button';
  let value = 1;
  const put = (v) => { value = Math.min(999999, Math.max(0, Math.round(v))); input.value = value; };
  input.addEventListener('change', () => { put(input.value === '' ? value : +input.value); changed(); });
  next.addEventListener('click', () => { put((value + 1) % 1000000); changed(); });
  box.append(lab, input, next);
  return { el: box, key: 'seed', get: () => value, set: (v) => { if (Number.isFinite(+v)) put(+v); } };
}

export function group(legend, items) {
  const f = el('fieldset', 'ctl-group');
  f.append(el('legend', '', legend), ...items);
  return f;
}

// An impairment: a switch, and sliders that show while it is on. Off means its settings are null.
export function section(title, sliders, changed) {
  const box = el('div', 'ctl-section'), head = el('div', 'ctl-section-head'), body = el('div');
  const lab = el('label', 'ctl-toggle'), input = el('input');
  input.type = 'checkbox';
  input.setAttribute('role', 'switch');
  input.setAttribute('aria-label', title);
  const name = el('span', 'ctl-section-title', title);
  lab.append(input, el('span', 'switch'));
  const items = sliders.map((s) => slider(s, changed));
  body.append(...items.map((i) => i.el));
  const show = () => { body.hidden = !input.checked; };
  input.addEventListener('change', () => { show(); changed(); });
  name.addEventListener('click', () => input.click());
  head.append(name, lab);
  box.append(head, body);
  return {
    el: box, isOn: () => input.checked,
    read(out) { for (const i of items) out[i.key] = input.checked ? i.get() : null; },
    write(settings) {
      input.checked = settings[items[0].key] !== null && settings[items[0].key] !== undefined;
      items.forEach((i, n) => i.set(settings[i.key] ?? sliders[n].start));
      show();
    }
  };
}

// On narrow screens some settings start folded, so the results are close. Wide screens always show them.
export function fold(details) {
  const wide = matchMedia('(min-width: 861px)');
  details.open = wide.matches;
  wide.addEventListener('change', () => { if (wide.matches) details.open = true; });
}

// ---------- settings in the address, so a setup can be shared ----------
export function readHash() {
  const out = {};
  for (const [k, v] of new URLSearchParams(location.hash.slice(1))) out[k] = v !== '' && Number.isFinite(+v) ? +v : v;
  return out;
}
export function writeHash(settings) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(settings)) if (v !== null && v !== undefined) p.set(k, v);
  history.replaceState(null, '', '#' + p);
}
export function copyLink(button) {
  button.addEventListener('click', async () => {
    const before = button.textContent;
    try { await navigator.clipboard.writeText(location.href); button.textContent = 'Copied'; }
    catch { button.textContent = 'Copy the address instead'; }
    setTimeout(() => { button.textContent = before; }, 2000);
  });
}
