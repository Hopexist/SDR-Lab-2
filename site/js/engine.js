// The page's side of the Python worker: start it, call it, stop it, and show how loading is going.
import { el } from './shell.js';

let worker = null, nextId = 0;
const waiting = new Map(), listeners = new Set();
export let state = { phase: 'idle' };            // idle | loading | ready | failed

function change(next) { state = next; for (const f of listeners) f(state); }
export function onState(f) { listeners.add(f); f(state); }

export class Stopped extends Error {}

function fail(message, detail) {
  if (worker) worker.terminate();
  worker = null;
  change({ phase: 'failed', message: explain(message), detail: detail || message });
  for (const w of waiting.values()) w.reject(new Error('Python could not start'));
  waiting.clear();
}

function explain(message) {
  if (/fetch|download|import|network|load/i.test(message)) return 'Python could not be downloaded. Check your connection, then try again.';
  if (/WebAssembly|wasm/i.test(message)) return 'This browser could not run Python. A current version of Chrome, Edge, Firefox or Safari should work.';
  return 'Python could not start.';
}

export function start() {
  if (worker) return;
  if (typeof WebAssembly === 'undefined') { fail('WebAssembly is missing'); return; }
  change({ phase: 'loading', fraction: 0 });
  worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
  const mine = worker;
  worker.onerror = (e) => { if (mine === worker && state.phase === 'loading') { e.preventDefault(); fail(e.message || 'could not load the worker script'); } };
  worker.onmessage = ({ data }) => {
    if (mine !== worker) return;
    if (data.type === 'progress') change({ phase: 'loading', fraction: data.fraction });
    else if (data.type === 'ready') change({ phase: 'ready', info: data.info });
    else if (data.type === 'failed') fail(data.message, data.detail);
    else {
      const w = waiting.get(data.id);
      waiting.delete(data.id);
      if (!w) return;
      if (data.type === 'result') w.resolve(data.result);
      else { const e = new Error(data.message); e.detail = data.detail; w.reject(e); }
    }
  };
}

// Run a function of site/py/bridge.py. Starts Python if needed.
export function call(name, settings) {
  start();
  return new Promise((resolve, reject) => {
    if (!worker) { reject(new Error('Python could not start')); return; }
    const id = ++nextId;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, name, settings });
  });
}

// Python can't be interrupted here, because that needs headers GitHub Pages doesn't send. So end it and start again.
export function restart() {
  if (worker) worker.terminate();
  worker = null;
  for (const w of waiting.values()) w.reject(new Stopped('stopped'));
  waiting.clear();
  start();
}

// Status line, progress bar, and a retry button with details if something fails.
export function showLoader(box) {
  const chip = el('div', 'status'), bar = el('progress'), retry = el('button', 'btn', 'Try again');
  const more = el('details'), detail = el('pre');
  chip.setAttribute('role', 'status');
  bar.max = 1;
  bar.setAttribute('aria-label', 'Loading Python');
  retry.type = 'button';
  retry.addEventListener('click', start);
  more.append(el('summary', '', 'Details'), detail);
  box.classList.add('loader');
  box.append(chip, bar, retry, more);
  let slow = 0, text = '';
  const say = (t, cls = '') => { chip.className = 'status ' + cls; if (t !== text) { text = t; chip.textContent = t; } };
  onState((s) => {
    clearTimeout(slow);
    bar.hidden = s.phase !== 'loading';
    retry.hidden = more.hidden = s.phase !== 'failed';
    if (s.phase === 'idle') say('Python is not loaded yet');
    if (s.phase === 'loading') {
      bar.value = s.fraction;
      say(s.fraction < 1 ? 'Loading Python (about 9 MB, once)…' : 'Starting Python…');
      slow = setTimeout(() => say('Still loading. Your connection may be slow; the page works meanwhile.', 'warn'), 15000);
    }
    if (s.phase === 'ready') say(`Python ready: sdrsim ${s.info.sdrsim}, NumPy ${s.info.numpy}`, 'ok');
    if (s.phase === 'failed') { say(s.message, 'err'); detail.textContent = s.detail; }
  });
}
