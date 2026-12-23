// Shared by every page: theme button, keyboard shortcuts and small DOM helpers.

export function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
export const $ = (id) => document.getElementById(id);

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage blocked: keep going */ } }
};

// ---------- numbers ----------
export const count = (n) => n.toLocaleString('en-US');
export const sci = (v, digits = 2) => (v === 0 ? '0' : v.toExponential(digits));

export const sentence = (s) => (/[.!?]$/.test(s) ? s : s + '.');

// ---------- theme ----------
function isDark() {
  const t = document.documentElement.getAttribute('data-theme');
  return t ? t === 'dark' : !matchMedia('(prefers-color-scheme: light)').matches;
}
function toggleTheme() {
  const t = isDark() ? 'light' : 'dark';
  store.set('sdr-web.theme', t);
  document.documentElement.setAttribute('data-theme', t);
  window.dispatchEvent(new Event('sdr-themechange'));
}

// ---------- shortcuts ----------
const shortcuts = new Map();
export function shortcut(key, label, run) { shortcuts.set(key, { label, run }); }
const enabled = () => store.get('sdrsim.shortcuts') !== 'off';

function showShortcuts() {
  const box = el('dialog');
  box.setAttribute('aria-labelledby', 'keys-title');
  const title = el('h2', '', 'Keyboard shortcuts');
  title.id = 'keys-title';
  const table = el('table', 'data wrap');
  for (const [key, s] of shortcuts) {
    const row = table.insertRow();
    row.insertCell().append(el('kbd', '', key.toUpperCase()));
    row.insertCell().textContent = s.label;
  }
  const plots = table.insertRow();
  plots.insertCell().textContent = 'In a plot';
  plots.insertCell().textContent = '+ and − zoom, arrow keys move, 0 resets';
  const label = el('label', 'ctl-toggle');
  label.style.justifyContent = 'flex-start';
  const input = el('input');
  input.type = 'checkbox';
  input.setAttribute('role', 'switch');
  input.checked = enabled();
  input.addEventListener('change', () => store.set('sdrsim.shortcuts', input.checked ? 'on' : 'off'));
  label.append(input, el('span', 'switch'), 'Single-key shortcuts');
  const close = el('button', 'btn primary', 'Close');
  close.type = 'button';
  close.addEventListener('click', () => box.close());
  box.addEventListener('close', () => box.remove());
  box.append(title, table, label, close);
  document.body.append(box);
  box.showModal();
}

shortcut('t', 'Switch between light and dark', toggleTheme);
shortcut('?', 'Show this list', showShortcuts);
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || !enabled() || document.querySelector('dialog[open]')) return;
  if (e.target.closest('input:not([type=range]):not([type=checkbox]), select, textarea')) return;
  const s = shortcuts.get(e.key.toLowerCase());
  if (s) { e.preventDefault(); s.run(); }
});
$('theme').addEventListener('click', toggleTheme);
$('shortcuts').addEventListener('click', showShortcuts);
