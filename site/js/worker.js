// Runs Python away from the page, so the page never freezes. A module worker, because Pyodide needs one.
// In: { id, name, settings }. Out: progress, ready, result and error messages.

const base = new URL('../', import.meta.url);
const post = (type, data) => self.postMessage({ type, ...data });

// Count bytes as Pyodide fetches its files, instead of downloading them twice to show progress.
const realFetch = self.fetch.bind(self);
let sizes = {}, total = 0, loaded = 0;
self.fetch = async (input, init) => {
  const url = new URL(input.url || input, base), name = url.pathname.split('/').pop();
  if (url.origin !== base.origin) throw new Error(`refused to load ${url.href} from another site`);
  let response;
  // This also throws if a file doesn't match the checksum in Pyodide's lock file.
  try { response = await realFetch(input, init); } catch (e) { throw new Error(`could not download ${name}: ${e.message}`); }
  if (!response.ok) throw new Error(`could not download ${name} (HTTP ${response.status})`);
  if (!sizes[name] || !response.body) return response;
  const counter = new TransformStream({
    transform(chunk, out) { loaded += chunk.byteLength; post('progress', { fraction: Math.min(1, loaded / total) }); out.enqueue(chunk); }
  });
  // Keep the headers: WebAssembly compiles while downloading only if the type says application/wasm.
  return new Response(response.body.pipeThrough(counter), { status: response.status, headers: response.headers });
};

async function load() {
  const build = await (await fetch(new URL('build.json', base))).json();
  sizes = { ...build.bytes };
  const runtime = new URL(`pyodide/${build.pyodide}/`, base).href;
  delete sizes['pyodide.mjs'];          // these two are imported, not fetched, so they can't be counted
  delete sizes['pyodide.asm.mjs'];
  total = Object.values(sizes).reduce((a, b) => a + b, 0);
  const wheel = realOrThrow(fetch(new URL(`py/${build.wheel}`, base)));
  const bridge = realOrThrow(fetch(new URL('py/bridge.py', base)));
  const { loadPyodide } = await import(`${runtime}pyodide.mjs`);
  // Without packageBaseUrl, Pyodide would look on a public CDN for any file it can't find here.
  const python = await loadPyodide({ indexURL: runtime, packageBaseUrl: runtime });
  // loadPackage reports a failed download on the console only, so check by importing below.
  await python.loadPackage('numpy', { messageCallback() {}, errorCallback(m) { packageError = m; } });
  if (packageError) throw new Error(packageError);
  // Unpacked rather than installed with micropip, which would also fetch matplotlib. The site doesn't need it.
  python.unpackArchive(await (await wheel).arrayBuffer(), 'whl');
  python.FS.writeFile('/home/pyodide/bridge.py', await (await bridge).text());
  const call = python.runPython('import sys\nsys.path.insert(0, "/home/pyodide")\nimport bridge\nbridge.call');
  post('ready', { info: { pyodide: build.pyodide, ...JSON.parse(call('info', '{}')) } });
  return call;
}
let packageError = '';
// Mark a promise as handled: it is awaited later, and an early failure must not go unreported or be reported twice.
function realOrThrow(promise) { promise.catch(() => {}); return promise; }

const ready = load();
ready.catch((e) => post('failed', describe(e)));

function describe(e) {
  const detail = String((e && e.message) || e);
  const lines = detail.trim().split('\n');
  return { message: lines[lines.length - 1], detail };
}

self.onmessage = async ({ data }) => {
  let call;
  try { call = await ready; } catch { return; }   // already reported as failed
  try { post('result', { id: data.id, result: JSON.parse(call(data.name, JSON.stringify(data.settings))) }); }
  catch (e) { post('error', { id: data.id, ...describe(e) }); }
};
