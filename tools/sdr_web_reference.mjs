// Runs the DSP of sdr-web (https://github.com/Hopexist/sdr-web), unmodified, and saves its results
// for tests/test_sdr_web.py. Needs Node 18 or later and a clone of sdr-web; takes under a minute.
//
//   node tools/sdr_web_reference.mjs ../sdr-web > tests/data/sdr_web.json
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import vm from 'node:vm';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const root = isMainThread ? process.argv[2] : workerData.root;
if (!root) {
  console.error('usage: node tools/sdr_web_reference.mjs path/to/sdr-web');
  process.exit(1);
}

// The same files as js/ber-worker.js, plus the analog ones. They attach themselves to window.SDR.
globalThis.window = globalThis.self = globalThis;
const FILES = ['core/rng', 'core/complex', 'core/mathx', 'core/fft', 'core/dsp', 'core/filters',
  'channel', 'theory', 'digital/mapping', 'digital/sequences', 'digital/sync',
  'digital/equalizer', 'digital/coding', 'digital/fixed', 'digital/ofdm', 'digital/qpsk',
  'analog/am', 'analog/fm', 'ber'];
for (const f of FILES) vm.runInThisContext(readFileSync(join(root, 'js', f + '.js'), 'utf8'), f);
const SDR = globalThis.SDR;

const SEED = 1;
const IDEAL = { cfo: 'ideal', timing: 'ideal', carrier: 'ideal', frame: 'ideal' };
const base = { sps: 4, span: 10, rolloff: 0.35, rx: IDEAL };
const REAL = { cfo: 'real', timing: 'real', carrier: 'real', frame: 'real', timingBnT: 0.01, carrierBnT: 0.01 };
// ADC range of 3 rms, written as a backoff from a full-scale sine.
const backoffDb = 20 * Math.log10(3 / Math.SQRT2);

// name -> [Eb/N0 in dB, bits, link settings]. Each has a twin in tests/test_sdr_web.py.
const BER = {
  awgn: [7, 8e6, {}],
  phase_error: [7, 4e6, { channel: { phaseDeg: 20 }, rx: { ...IDEAL, carrier: 'off' } }],
  rayleigh: [15, 4e6, { channel: { fading: { model: 'rayleigh', mode: 'block', blockSymbols: 1 } } }],
  rician: [9, 4e6, { channel: { fading: { model: 'rician', kDb: 10, mode: 'block', blockSymbols: 1 } } }],
  multipath: [9, 4e6, { channel: { multipath: { taps: [{ delay: 0, gain: 1 }, { delay: 1, gain: 0.4 }] } } }],
  adc_2_bits: [7, 4e6, { channel: { adc: { bits: 2, backoffDb } } }],
  adc_4_bits: [7, 8e6, { channel: { adc: { bits: 4, backoffDb } } }],
  receiver: [7, 8e6, { leadSymbols: 1024, channel: { phaseDeg: 30, cfoRs: 0.01, timingSym: 0.3 }, rx: REAL }],
  receiver_phase_noise: [7, 8e6, { leadSymbols: 1024,
    channel: { phaseDeg: 30, cfoRs: 0.01, timingSym: 0.3, phaseNoise: 5e-5 }, rx: REAL }],
};
const ANALOG = { am_coherent: ['am-coh', 20], am_envelope: ['am-env', 20], fm_beta_5: ['fm', 25, 5] };
const ANALOG_RUNS = 40;

function run(name) {
  if (name in BER) {
    const [ebn0Db, bits, cfg] = BER[name];
    const r = SDR.ber.runPointSync({ ...base, ...cfg, ebn0Db }, SEED,
      { minErrors: Infinity, maxBits: bits, maxSecondsPerPoint: Infinity });
    return { ebn0_db: ebn0Db, errors: r.errors, bits: r.bits };
  }
  const [kind, gammaDb, beta] = ANALOG[name];
  const snr = Array.from({ length: ANALOG_RUNS }, (_, i) =>
    SDR.ber.analogPoint(kind, gammaDb, SDR.ber.deriveSeed(SEED, i), beta));
  return { gamma_db: gammaDb, snr_db: snr };
}

// Exact results: these need no random numbers, or save the samples themselves.
function deterministic() {
  const db = [0, 3, 6, 9, 12, 20];
  const T = SDR.theory;
  const theory = {
    ebn0_db: db,
    awgn: db.map((x) => T.qpskAwgn(x)),
    phase_error_20_deg: db.map((x) => T.qpskPhaseError(x, (20 * Math.PI) / 180)),
    rayleigh: db.map((x) => T.qpskRayleigh(x)),
    rician_10_db: db.map((x) => T.qpskRician(x, 10)),
  };
  const rrc = [[0.35, 4, 10], [0.25, 4, 8], [0.5, 8, 6]].map(([beta, sps, span]) => {
    const { taps } = SDR.filters.rrcTaps(beta, sps, span);
    return { beta, sps, span, taps: Array.from(taps) };
  });
  // One complete transmission with impairments, for the Python receiver to decode.
  const cfg = { ...base, nBits: 2000, leadSymbols: 1024, ebn0Db: 12, rx: REAL,
    channel: { phaseDeg: 70, cfoRs: 0.02, timingSym: 0.3 } };
  const rng = SDR.rng.createRng(SEED);
  const tx = SDR.qpsk.transmit(cfg, rng);
  const C = SDR.channel;
  const rx = C.apply(tx.x, [{ type: 'timing', sym: 0.3, sps: 4 }, { type: 'cfo', fRs: 0.02, sps: 4 },
    { type: 'phase', deg: 70 }, { type: 'awgn', ebn0Db: 12, bitsPerSymbol: 2, sps: 4 }], rng);
  const x = rx.x || rx;
  const iq = new Float32Array(2 * x.re.length);
  x.re.forEach((v, i) => { iq[2 * i] = v; iq[2 * i + 1] = x.im[i]; });
  const pre = SDR.seq.preamble(64);
  const frame = { frequency: 0.02, preamble_re: Array.from(pre.re), preamble_im: Array.from(pre.im),
    bits: Array.from(tx.bits).join(''), iq_float32_base64: Buffer.from(iq.buffer).toString('base64') };
  return { theory, rrc, frame };
}

if (!isMainThread) {
  parentPort.on('message', (name) => parentPort.postMessage([name, run(name)]));
} else {
  const names = [...Object.keys(BER), ...Object.keys(ANALOG)];
  const queue = ['receiver', 'receiver_phase_noise', ...names.filter((n) => !n.startsWith('receiver'))];
  const found = {};
  await Promise.all(Array.from({ length: 4 }, () => new Promise((resolve, reject) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { root } });
    const next = () => (queue.length ? w.postMessage(queue.shift()) : w.terminate().then(resolve));
    w.on('message', ([name, result]) => { found[name] = result; next(); });
    w.on('error', reject);
    next();
  })));
  const commit = execFileSync('git', ['-C', root, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
  const pick = (keys) => Object.fromEntries(keys.map((k) => [k, found[k]]));
  console.log(JSON.stringify({ source: 'https://github.com/Hopexist/sdr-web', commit, seed: SEED,
    ber: pick(Object.keys(BER)), analog: pick(Object.keys(ANALOG)), ...deterministic() }, null, 1));
}
