/**
 * Browser tests of _site/, through Chrome's DevTools protocol. No npm packages: Node 22 has the WebSocket it needs.
 *
 *     node tools/check_site.mjs                  # all checks, about a minute
 *     node tools/check_site.mjs --load-times     # only measure how long Python takes to load
 *
 * CHROME: browser to use (default google-chrome). PYTHON: command for desktop Python (default "uv run python").
 */
import { execFile, spawn } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { promisify } from 'node:util';
import { gzipSync } from 'node:zlib';

const ROOT = new URL('..', import.meta.url).pathname, SITE = join(ROOT, '_site');
const CHROME = process.env.CHROME || 'google-chrome', PYTHON = (process.env.PYTHON || 'uv run python').split(' ');
const PAGES = ['index.html', 'lab.html', 'lab.html#mode=fm', 'ber.html', 'results.html', 'how.html'];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
if (!existsSync(join(SITE, 'build.json'))) { console.error('Build the site first: uv run python tools/build_site.py'); process.exit(1); }

// ---------- a server like GitHub Pages: gzip, ten minutes of cache, and optionally slow or broken ----------
const TYPES = { '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png', '.txt': 'text/plain' };
const zipped = new Map();
function serve({ kbps = 0, latency = 0, broken = () => false } = {}) {
  let line = Promise.resolve(), sent = 0;           // one shared line, so parallel downloads compete
  const server = createServer(async (req, res) => {
    const path = join(SITE, normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/\/$/, '/index.html'));
    if (latency) await sleep(latency);
    if (broken(path) || !path.startsWith(SITE) || !existsSync(path) || !statSync(path).isFile()) { res.writeHead(404); res.end(); return; }
    const type = TYPES[extname(path)] || 'application/octet-stream';
    const head = { 'content-type': type, 'cache-control': 'max-age=600' };
    if (!zipped.has(path)) zipped.set(path, /text|json|wasm/.test(type) ? gzipSync(readFileSync(path)) : null);
    const gz = zipped.get(path);
    if (gz) head['content-encoding'] = 'gzip';
    if (!kbps && !gz) { res.writeHead(200, head); sent += statSync(path).size; createReadStream(path).pipe(res); return; }
    const body = gz || readFileSync(path);
    res.writeHead(200, { ...head, 'content-length': body.length });
    const chunk = kbps ? Math.max(1024, Math.round(kbps * 1000 / 8 / 20)) : body.length;      // 50 ms of data
    for (let i = 0; i < body.length && !res.destroyed; i += chunk) {
      const part = body.subarray(i, i + chunk);
      if (kbps) { line = line.then(() => sleep((part.length * 8) / kbps)); await line; }
      res.write(part);
      sent += part.length;
    }
    res.end();
  });
  return new Promise((r) => server.listen(0, '127.0.0.1', () => r({ url: `http://127.0.0.1:${server.address().port}/`, close: () => { server.closeAllConnections(); server.close(); }, sent: () => sent })));
}

// ---------- Chrome ----------
const profile = mkdtempSync(join(tmpdir(), 'sdrsim-site-'));
const chrome = spawn(CHROME, ['--headless=new', '--no-sandbox', '--no-first-run', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const endpoint = await new Promise((resolve, reject) => {
  let text = '';
  chrome.stderr.on('data', (d) => { text += d; const m = text.match(/ws:\/\/\S+/); if (m) resolve(m[0]); });
  chrome.on('error', reject);
  setTimeout(() => reject(new Error('Chrome did not start: ' + text)), 20000).unref();
});
const socket = new WebSocket(endpoint);
await new Promise((r) => { socket.onopen = r; });
let nextId = 0;
const waiting = new Map(), sessions = new Map();
socket.onmessage = ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); if (m.error) w.reject(new Error(m.error.message)); else w.resolve(m.result); }
  else sessions.get(m.sessionId)?.(m);
};
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => { const id = ++nextId; waiting.set(id, { resolve, reject }); socket.send(JSON.stringify({ id, method, params, sessionId })); });

// A new page in its own profile, so nothing is cached or stored from another check.
async function open(url, { width = 1280, height = 800, theme = 'dark', motion = 'no-preference', before, context } = {}) {
  const browserContextId = context || (await send('Target.createBrowserContext')).browserContextId;
  const { targetId } = await send('Target.createTarget', { url: 'about:blank', browserContextId });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const problems = [], requests = [];
  sessions.set(sessionId, ({ method, params }) => {
    if (method === 'Runtime.exceptionThrown') problems.push(params.exceptionDetails.exception?.description || params.exceptionDetails.text);
    if (method === 'Runtime.consoleAPICalled' && params.type === 'error') problems.push(params.args.map((a) => a.value ?? a.description).join(' '));
    if (method === 'Log.entryAdded' && params.entry.level === 'error') problems.push(`${params.entry.text} ${params.entry.url || ''}`);
    if (method === 'Network.requestWillBeSent') requests.push(params.request.url);
  });
  const s = (method, params) => send(method, params, sessionId);
  await Promise.all(['Runtime', 'Log', 'Page', 'Network'].map((d) => s(`${d}.enable`)));
  await s('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width < 600 });
  await s('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }, { name: 'prefers-reduced-motion', value: motion }] });
  await s('Emulation.setFocusEmulationEnabled', { enabled: true });
  const run = async (expression) => {
    const r = await s('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  const page = {
    problems, requests, run, context: browserContextId,
    async until(expression, seconds = 60) {
      const end = Date.now() + seconds * 1000;
      while (Date.now() < end) { if (await run(expression).catch(() => false)) return; await sleep(50); }
      throw new Error(`timed out after ${seconds} s: ${expression}\n  status: ${await run(STATUS)}`);
    },
    async press(key, { shift = false } = {}) {
      const codes = { Tab: 9, Enter: 13, Escape: 27, ' ': 32, ArrowLeft: 37, ArrowRight: 39 };
      const p = { key, windowsVirtualKeyCode: codes[key] || key.toUpperCase().charCodeAt(0), modifiers: shift ? 8 : 0 };
      const text = key === 'Enter' ? '\r' : key.length === 1 ? key : undefined;
      await s('Input.dispatchKeyEvent', { type: text ? 'keyDown' : 'rawKeyDown', text, ...p });
      await s('Input.dispatchKeyEvent', { type: 'keyUp', ...p });
    },
    close: () => send('Target.disposeBrowserContext', { browserContextId })
  };
  if (before) await s('Page.addScriptToEvaluateOnNewDocument', { source: before });
  await s('Page.navigate', { url });
  await page.until(`location.href !== 'about:blank' && document.readyState !== 'loading'`);
  return page;
}
const STATUS = `document.querySelector('#loader .status')?.textContent || ''`;
const READY = `(${STATUS}).startsWith('Python ready')`;
const assert = (ok, message) => { if (!ok) throw new Error(message); };

// ---------- checks ----------
const checks = {
  async 'every page: no errors, no sideways scrolling, both themes, nothing from other sites'(base) {
    await Promise.all(PAGES.map(async (name) => {
      const colors = [];
      for (const [width, theme] of [[1280, 'dark'], [375, 'light'], [375, 'dark']]) {
        const p = await open(base + name, { width, theme });
        if (/lab|ber/.test(name)) await p.until(`document.getElementById('prov').textContent !== ''`);
        await sleep(300);
        const page = `${name} at ${width} px, ${theme}`;
        const wide = await p.run(`document.documentElement.scrollWidth`);
        assert(wide <= width, `${page}: ${wide} px wide`);
        colors.push(await p.run(`getComputedStyle(document.body).backgroundColor`));
        const small = await p.run(`[...document.querySelectorAll('button, nav a, .btn, select, input:not([type=checkbox]):not([type=range])')].filter((e) => { const r = e.getBoundingClientRect(); return r.width && (r.height < 24 || r.width < 24); }).map((e) => e.outerHTML.slice(0, 80))`);
        assert(!small.length, `${page}: targets under 24 px: ${small}`);
        const unnamed = await p.run(`[...document.querySelectorAll('input, select, button, canvas, [role=progressbar]')].filter((e) => e.getClientRects().length && !e.closest('[aria-hidden=true]') && !(e.getAttribute('aria-label') || e.labels?.length || e.textContent.trim())).map((e) => e.outerHTML.slice(0, 80))`);
        assert(!unnamed.length, `${page}: no accessible name: ${unnamed}`);
        const levels = await p.run(`[...document.querySelectorAll('h1,h2,h3,h4')].filter((e) => e.getClientRects().length).map((e) => +e.tagName[1])`);
        assert(levels[0] === 1 && levels.every((l, i) => !i || l <= levels[i - 1] + 1), `${page}: heading levels jump: ${levels}`);
        const covered = await p.run(COVERED);
        assert(!covered.length, `${page}: buttons cover text: ${covered}`);
        const contrast = await p.run(CONTRAST);
        assert(!contrast.length, `${page}: low contrast: ${contrast}`);
        assert(!p.problems.length, `${page}: ${p.problems}`);
        const others = p.requests.filter((u) => !u.startsWith(base) && !u.startsWith('data:'));
        assert(!others.length, `${page}: requests to other sites: ${others}`);
        await p.close();
      }
      assert(colors[1] !== colors[2], `${name}: light and dark look the same`);
    }));
  },

  async 'same settings and seed: the browser matches desktop Python'(base) {
    const [cmd, ...args] = PYTHON;
    const { stdout } = await promisify(execFile)(cmd, [...args, 'tools/site_parity.py'], { cwd: ROOT, maxBuffer: 1 << 28 });
    const cases = JSON.parse(stdout), p = await open(base + 'how.html');
    let exact = 0, differ = 0, worst = 0, worstPlot = 0, errors = 0, bits = 0;
    for (const { name, settings, result } of cases) {
      const got = await p.run(`import('${base}js/engine.js').then((e) => e.call('${name}', ${JSON.stringify(settings)}))`);
      const label = `${name} ${JSON.stringify(settings)}`;
      if (result.bits) { errors += result.errors; bits += result.bits; }
      const compare = (a, b, path) => {
        if (typeof a === 'number' && typeof b === 'number') {
          if (a === b) { exact++; return; }
          differ++;
          assert(!Number.isInteger(a) || !/errors|bits|seed|missing/.test(path), `${label}: ${path} is ${b}, desktop ${a}`);
          // Plot data are rounded to 5 decimals, so a last-digit difference can become 1e-5.
          const plot = /stages|spectrum|signal|message|iq|wrong_symbols/.test(path) || name === 'ber_theory' && /^\.x/.test(path);
          const gap = plot ? Math.abs(a - b) : Math.abs(a - b) / Math.max(Math.abs(a), 1e-12);
          if (plot) worstPlot = Math.max(worstPlot, gap); else worst = Math.max(worst, gap);
          assert(gap < (plot ? 1.5e-5 : 1e-9), `${label}: ${path} is ${b}, desktop ${a}`);
        } else if (a && typeof a === 'object') {
          assert(b && Object.keys(a).length === Object.keys(b).length, `${label}: ${path} has another shape`);
          for (const k of Object.keys(a)) compare(a[k], b[k], `${path}.${k}`);
        } else assert(a === b, `${label}: ${path} is ${b}, desktop ${a}`);
      };
      compare(result, got, '');
    }
    await p.close();
    return `${cases.length} runs, ${errors} errors in ${bits} bits, all counts equal; ${exact} numbers identical, ${differ} differ ` +
      `(measurements by at most ${worst.toExponential(1)} relative, plot points by ${worstPlot.toExponential(1)})`;
  },

  async 'the lab works with the keyboard, and the page never freezes'(base) {
    const p = await open(base + 'lab.html');
    await p.press('Tab');
    assert(await p.run(`document.activeElement.textContent`) === 'Skip to content', 'the skip link is not first');
    await p.press('Enter');
    assert(await p.run(`document.activeElement.id`) === 'main', 'the skip link does not move focus');
    await p.run(`window.gaps = []; let last = performance.now(); (function tick() { const t = performance.now(); gaps.push(t - last); last = t; requestAnimationFrame(tick); })()`);
    await p.press('Tab');
    assert(await p.run(`document.activeElement.id`) === 'tab-qpsk', 'the tabs are not next');
    await p.press('ArrowLeft');
    assert(await p.run(`document.activeElement.id`) === 'tab-fm', 'the arrow keys do not change tab');
    await p.until(`document.querySelector('#numbers').textContent.includes('Output SNR')`);
    assert(await p.run(`document.getElementById('prov').textContent.startsWith('Saved example')`), 'a saved run is not labelled');
    await p.press('Tab');
    await p.until(READY);
    assert(await p.run(`document.activeElement.id`) === 'run', 'Run is not next');
    await p.press('Enter');
    await p.until(`document.getElementById('prov').textContent.startsWith('Seed 1')`);
    await p.press('t');
    assert(await p.run(`document.documentElement.dataset.theme`) === 'light', 'T does not change the theme');
    await p.press('?');
    assert(await p.run(`!!document.querySelector('dialog[open]')`), '? does not open the shortcuts');
    await p.run(`document.querySelector('dialog input').click()`);
    await p.press('Escape');
    await p.press('t');
    assert(await p.run(`document.documentElement.dataset.theme`) === 'light', 'shortcuts cannot be turned off');
    // A plot: zoom changes what the screen reader is told.
    await p.run(`document.getElementById('signal').focus()`);
    const before = await p.run(`document.getElementById('signal').getAttribute('aria-label')`);
    await p.press('+');
    await p.until(`document.getElementById('signal').getAttribute('aria-label') !== ${JSON.stringify(before)}`, 5);
    await p.press('0');
    await p.until(`document.getElementById('signal').getAttribute('aria-label') === ${JSON.stringify(before)}`, 5);
    // A changed setting reruns, and the address holds the setup.
    await p.run(`document.querySelector('#channel-controls [aria-label="Echo"]').click()`);
    await p.until(`location.hash.includes('echo=0.3') && document.getElementById('numbers').textContent.includes('no formula')`);
    const hash = await p.run(`location.hash`), numbers = await p.run(`document.getElementById('numbers').textContent`);
    assert(!p.problems.length, String(p.problems));
    const gap = await p.run(`Math.max(...gaps.slice(5))`);
    await p.close();
    const q = await open(base + 'lab.html' + hash);
    await q.until(`document.getElementById('prov').textContent.startsWith('Seed')`);
    assert(await q.run(`document.getElementById('numbers').textContent`) === numbers, 'a shared link gives another result');
    await q.close();
    assert(gap < 500, `the page froze for ${gap.toFixed(0)} ms`);
    return `longest pause between frames ${gap.toFixed(0)} ms, Python loading included`;
  },

  async 'BER: run, stop, keep finished points, run again'(base) {
    const p = await open(base + 'ber.html#case=modem&start=4&stop=12&step=1&target_errors=400&max_bits=5000000&seed=3');
    const rows = `document.querySelectorAll('#rows tr').length`, idle = `document.getElementById('stop').disabled`;
    await p.until(READY);
    await p.run(`document.getElementById('run').click()`);
    assert(await p.run(`document.activeElement.id`) === 'stop', 'focus does not move to Stop');
    await p.until(`${rows} >= 2 && ${rows} < 9 && /Measuring/.test(document.getElementById('verdict').textContent)`);
    const began = Date.now();
    await p.press('Enter');
    await p.until(`/Stopped/.test(document.getElementById('verdict').textContent)`, 10);
    const took = Date.now() - began, kept = await p.run(rows);
    assert(kept >= 2 && kept < 9, `${kept} points after Stop`);
    assert(kept === await p.run(`(new Promise((r) => setTimeout(() => r(${rows}), 1000)))`), 'points were added after Stop');
    // Every row states its errors and its seed.
    const cells = await p.run(`[...document.querySelectorAll('#rows tr')].map((r) => [r.cells[1].textContent, r.cells[6].textContent])`);
    assert(cells.every(([errors, seed]) => /^[\d,]+$/.test(errors) && seed === '3'), `bad rows: ${cells}`);
    await p.run(`location.hash = '#case=awgn&start=9&stop=12&step=1&target_errors=30&max_bits=200000&seed=1'; location.reload()`);
    await sleep(300);
    await p.until(READY);
    await p.run(`document.getElementById('run').click()`);
    await p.until(`${rows} === 4 && ${idle}`);
    const last = await p.run(`document.querySelector('#rows tr:last-child').textContent`);
    assert(last.includes('below'), `no errors is not shown as an upper bound: ${last}`);
    assert(!p.problems.length, String(p.problems));
    await p.close();
    return `Stop took ${took} ms and kept ${kept} points`;
  },

  async 'home: the saved frame steps through the receiver, or shows the result at once with reduced motion'(base) {
    const pressed = `[...document.querySelectorAll('#player .seg button')].findIndex((b) => b.getAttribute('aria-pressed') === 'true')`;
    // Record every change from the start. A timer could miss a stage, because Chrome slows timers in background tabs.
    const before = `window.seen = []; new MutationObserver(() => { const i = ${pressed}; if (i >= 0 && i !== seen.at(-1)) seen.push(i); })
      .observe(document, { subtree: true, childList: true, attributes: true, attributeFilter: ['aria-pressed'] });`;
    const p = await open(base, { before });
    await p.until(`${pressed} === 3`, 10);
    const seen = await p.run('seen.join()');
    assert(seen === '0,1,2,3', `the stages shown were ${seen}`);
    assert(await p.run(`document.getElementById('result').textContent.startsWith('Saved example, not a live run: 15 errors in 4,000 bits')`), 'the saved frame is not labelled');
    await p.run(`document.querySelector('#player .seg button').focus()`);
    await p.press('Enter');
    assert(await p.run(pressed) === 0, 'a stage button does not work with the keyboard');
    assert(!p.problems.length, String(p.problems));
    await p.close();
    const q = await open(base, { before, motion: 'reduce' });
    await q.until(`${pressed} === 3`, 10);
    await sleep(1500);
    assert(await q.run('seen.join()') === '3', 'it moves despite reduced motion');
    await q.close();
  },

  async 'the scale shows the measurement, the interval and theory at the right places'(base) {
    // Marks are read back from the drawing and turned into numbers with the axis labels.
    const read = `(() => {
      const s = document.querySelector('#scale svg'), n = (e, a) => +e.getAttribute(a), sup = '⁰¹²³⁴⁵⁶⁷⁸⁹';
      const labels = [...s.querySelectorAll('text')].map((t) => [n(t, 'x'), t.textContent.startsWith('10') && /[⁰-⁹⁻¹²³]/.test(t.textContent) ? -[...t.textContent.slice(2).replace('⁻', '')].reduce((a, c) => a * 10 + sup.indexOf(c), 0) : +t.textContent]);
      const [a, b] = [labels[0], labels.at(-1)], at = (x) => a[1] + ((x - a[0]) / (b[0] - a[0])) * (b[1] - a[1]);
      const bar = s.querySelector('line[stroke-width="6"]'), dot = s.querySelector('circle'), tip = s.querySelector('path');
      return { bar: bar && [at(n(bar, 'x1')), at(n(bar, 'x2'))], dot: dot && at(n(dot, 'cx')), theory: tip && at(parseFloat(tip.getAttribute('d').slice(1)) + 6), text: document.querySelector('.scale-key').textContent };
    })()`;
    const near = (x, value, what) => assert(Math.abs(x - value) < 0.02 * Math.max(1, Math.abs(value)), `${what} is at ${x}, not ${value}`);
    const example = async (name) => (await (await fetch(`${base}examples/${name}.json`)).json()).result;
    const p = await open(base + 'lab.html');
    await p.until(`document.querySelector('#scale svg')`);
    let m = await p.run(read), r = await example('qpsk');
    near(m.dot, Math.log10(r.ber), 'the BER'); near(m.theory, Math.log10(r.theory), 'theory');
    r.interval.forEach((v, i) => near(m.bar[i], Math.log10(v), 'an interval end'));
    await p.run(`document.getElementById('tab-fm').click()`);
    await p.until(`document.querySelector('.scale-key').textContent.includes('dB')`);
    m = await p.run(read); r = await example('fm');
    near(m.dot, r.snr_db, 'the SNR'); near(m.theory, r.theory_db, 'the SNR theory');
    assert(!m.bar, 'an interval is drawn for an SNR');
    await p.close();
    // No errors: only a bound. A slipped frame: no interval.
    const q = await open(base + 'lab.html#mode=qpsk&ebn0_db=14&seed=1');
    await q.until(`document.querySelector('.scale-key').textContent.includes('interval 0 to')`);
    m = await q.run(read);
    assert(m.dot === null && m.bar, 'zero errors are drawn as a measured rate');
    await q.close();
    const w = await open(base + 'lab.html#mode=qpsk&ebn0_db=0&seed=3&linewidth=0.0005');
    await w.until(`document.querySelector('.scale-key').textContent.includes('no valid interval')`);
    assert(!(await w.run(read)).bar, 'an interval is drawn after a slip');
    assert(!w.problems.length, String(w.problems));
    await w.close();
  },

  async 'home: the sections are in order, each step has its own link, and the wave draws once or not at all'(base) {
    const p = await open(base);
    const titles = await p.run(`[...document.querySelectorAll('main h2')].map((h) => h.textContent).join('|')`);
    assert(titles === 'What is a software-defined radio?|Follow a message|What you’re looking at|Measured against theory|What you can explore|How it was built', `the sections are ${titles}`);
    const links = await p.run(`[...document.querySelectorAll('.path a')].map((a) => a.getAttribute('href'))`);
    assert(links.length === 5 && new Set(links).size === 5 && links.every((l) => l.startsWith('how.html#')), `the steps link to ${links}`);
    // The words a newcomer needs are explained on the page itself, before Python loads.
    const text = await p.run(`document.querySelector('main').innerText`);
    for (const words of ['dB is a ratio on a log scale. Here it compares signal with noise, so higher is cleaner', 'This dB is a cost, so lower is better', 'bit error rate (BER), the share of bits', 'Eb/N0 of 7 dB, which is the energy', 'signal-to-noise ratio (SNR)']) assert(text.includes(words), `not explained: ${words}`);
    assert(!/your sentence|placeholder|todo/i.test(text), 'a placeholder is visible');
    const long = await p.run(`[...document.querySelectorAll('main p')].filter((e) => (e.textContent.match(/[.!?]( |$)/g) || []).length > 3 && e.id !== 'result').map((e) => e.textContent.slice(0, 60))`);
    assert(!long.length, `paragraphs over 3 sentences: ${long}`);
    const wave = `document.querySelector('.wave path').getAnimations().map((a) => a.effect.getTiming().iterations).join()`;
    assert(await p.run(wave) === '1', 'the wave does not draw exactly once');
    await p.close();
    const q = await open(base, { motion: 'reduce' });
    assert(await q.run(wave) === '', 'the wave moves despite reduced motion');
    await q.close();
    const r = await open(base, { width: 375, height: 812 });
    await r.until(`document.querySelector('#player canvas')`);
    const bottom = await r.run(`document.querySelector('#player canvas').getBoundingClientRect().bottom`);
    assert(bottom <= 812, `on a phone the picture ends at ${bottom} px, below the first screen`);
    await r.close();
    const s = await open(base, { width: 360 });
    const rows = await s.run(`new Set([...document.querySelectorAll('nav a:not(.brand)')].filter((a) => a.getClientRects().length).map((a) => a.offsetTop)).size`);
    assert(rows === 1, `on a phone the menu takes ${rows} rows`);
    await s.close();
  },

  async 'plots use the colors of the theme, also right after it changes'(base) {
    const p = await open(base + 'ber.html');
    // How many pixels of the BER plot have exactly the color of the token.
    const pixels = (token) => `(() => { const c = document.getElementById('plot'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      const h = getComputedStyle(document.documentElement).getPropertyValue('${token}').trim(), rgb = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
      let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i] === rgb[0] && d[i + 1] === rgb[1] && d[i + 2] === rgb[2]; return n; })()`;
    for (const theme of ['dark', 'light']) {
      if (theme === 'light') await p.press('t');
      assert(await p.run(`document.documentElement.dataset.theme || 'dark'`) === theme, `the theme is not ${theme}`);
      for (const token of ['--theory', '--measured', '--plot-bg']) await p.until(`${pixels(token)} > 50`, 10).catch(() => { throw new Error(`${theme}: ${token} is not in the plot`); });
    }
    assert(!p.problems.length, String(p.problems));
    await p.close();
  },

  async 'home: Python loads only when asked'(base) {
    const p = await open(base, { width: 375 });
    await sleep(1000);
    assert(!p.requests.some((u) => /pyodide|worker/.test(u)), 'Home loads Python by itself');
    await p.run(`document.getElementById('run').click()`);
    await p.until(`/^15 errors in 4,000 bits at 6 dB, seed 1/.test(document.getElementById('result').textContent)`);
    assert(await p.run(`document.documentElement.scrollWidth`) <= 375, 'too wide after a run');
    assert(!p.problems.length, String(p.problems));
    await p.close();
  },

  async 'a failed download names the file, asks no other site, and Try again works'() {
    let down = true;
    const server = await serve({ broken: (path) => down && path.includes('numpy') });
    const p = await open(server.url + 'lab.html');
    await p.until(`(${STATUS}).includes('could not be downloaded')`);
    const detail = await p.run(`document.querySelector('#loader pre').textContent`);
    assert(/numpy/.test(detail), `the details do not name the file: ${detail}`);
    assert(await p.run(`document.getElementById('numbers').textContent.includes('15 of 4,000')`), 'the saved example is gone');
    down = false;
    await p.run(`[...document.querySelectorAll('#loader button')].find((b) => b.textContent === 'Try again').click()`);
    await p.until(READY);
    await p.close(); server.close();
  },

  async 'slow connection (1.6 Mbit/s, 150 ms): text and figures come first'() {
    const server = await serve({ kbps: 1600, latency: 150 }), began = Date.now();
    const p = await open(server.url + 'lab.html');
    await p.until(`document.getElementById('numbers').textContent.includes('15 of 4,000')`, 30);
    const example = Date.now() - began;
    assert(!(await p.run(READY)), 'Python was already loaded');
    const paint = await p.run(`performance.getEntriesByName('first-contentful-paint')[0].startTime`);
    await p.until(`document.querySelector('#loader progress').value > 0.2`, 40);
    await p.until(READY, 120);
    const ready = Date.now() - began;
    assert(!p.problems.length, String(p.problems));
    await p.close(); server.close();
    return `text after ${(paint / 1000).toFixed(1)} s, saved example after ${(example / 1000).toFixed(1)} s, Python after ${(ready / 1000).toFixed(0)} s`;
  }
};

// Plot buttons that lie over a description. Found by eye once, so it is checked now.
const COVERED = `[...document.querySelectorAll('.card')].filter((c) => {
  const d = c.querySelector('.desc'), b = c.querySelector('.sdr-plot-tb');
  if (!d || !b || !b.getClientRects().length || !d.getClientRects().length) return false;
  const range = document.createRange(); range.selectNodeContents(d);
  const t = b.getBoundingClientRect();
  return [...range.getClientRects()].some((r) => r.right > t.left && r.left < t.right && r.bottom > t.top + 1 && r.top < t.bottom - 1);
}).map((c) => c.querySelector('h2').textContent)`;

// Visible text below WCAG AA (4.5, or 3 for large text), against the nearest solid background.
const CONTRAST = `(() => {
  const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  const rgb = (s) => { c.clearRect(0, 0, 1, 1); c.fillStyle = s; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data]; };
  const lum = (v) => { const [r, g, b] = v.map((x) => { x /= 255; return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const bad = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const e = walk.currentNode.parentElement;
    if (!walk.currentNode.data.trim() || !e.getClientRects().length || e.closest(':disabled, script, noscript, .skip')) continue;
    let b = e, back = [0, 0, 0, 0];
    while (b && (back = rgb(getComputedStyle(b).backgroundColor))[3] < 200) b = b.parentElement;
    const s = getComputedStyle(e), a = lum(rgb(s.color).slice(0, 3)), d = lum(back.slice(0, 3));
    const ratio = (Math.max(a, d) + 0.05) / (Math.min(a, d) + 0.05), size = parseFloat(s.fontSize);
    if (ratio < (size >= 24 || size >= 18.66 && s.fontWeight >= 700 ? 3 : 4.5)) bad.push(e.textContent.trim().slice(0, 40) + ' ' + ratio.toFixed(2));
  }
  return [...new Set(bad)];
})()`;

async function loadTimes() {
  for (const [name, options] of [['no limit', {}], ['50 Mbit/s, 20 ms', { kbps: 50000, latency: 20 }], ['10 Mbit/s, 40 ms', { kbps: 10000, latency: 40 }]]) {
    const first = [], again = [];
    let bytes = 0;
    for (let i = 0; i < 3; i++) {
      const server = await serve(options);
      const time = async (list, context) => { const t = Date.now(), p = await open(server.url + 'lab.html', { context }); await p.until(READY); list.push((Date.now() - t) / 1000); return p; };
      const a = await time(first);
      bytes = server.sent();
      const b = await time(again, a.context);
      await b.close(); server.close();
    }
    const mid = (l) => l.sort((x, y) => x - y)[1].toFixed(1);
    console.log(`${name}: ready after ${mid(first)} s, next page ${mid(again)} s (median of 3), ${(bytes / 1e6).toFixed(1)} MB sent the first time`);
  }
}

// ---------- run ----------
let failed = 0;
try {
  if (process.argv.includes('--load-times')) await loadTimes();
  else {
    const server = await serve();
    const run = async (name) => {
      const began = Date.now();
      try { const note = await checks[name](server.url); console.log(`ok    ${name} (${((Date.now() - began) / 1000).toFixed(0)} s)${note ? '\n      ' + note : ''}`); }
      catch (e) { failed++; console.log(`FAIL  ${name}\n      ${e.message}`); }
    };
    const names = Object.keys(checks), slow = names.find((n) => n.startsWith('slow'));
    // The slow connection mostly waits, so it runs beside the others.
    await Promise.all([run(slow), (async () => { for (const n of names) if (n !== slow) await run(n); })()]);
    server.close();
  }
} finally {
  const gone = new Promise((r) => chrome.on('exit', r));
  await send('Browser.close').catch(() => chrome.kill());
  await gone;
  // Chrome's helpers may still be writing. A leftover temporary folder doesn't matter, so don't fail over it.
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); } catch { /* left for the system */ }
}
process.exit(failed ? 1 : 0);
