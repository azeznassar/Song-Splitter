// SCNet stem separation pipeline: STFT / iSTFT and chunked overlap-add around an ONNX graph
// mix_spec [1,4,2049,476] -> stems_spec [1,16,2049,476] (drums, bass, other, vocals; L/R; re/im).
// Mirrors SCNet.forward's STFT and ZFTurbo's demix(), as @audio/neural-separate's reference does.
(function (G) {
  const SEG = 485100, NFFT = 4096, HOP = 1024, BINS = 2049, T = 476, PADLEN = 486400, SRC = 4;
  const SOURCES = ['drums', 'bass', 'other', 'vocals'];

  function makeFFT(n) {
    const lev = Math.round(Math.log2(n)), rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) { let r = 0, x = i; for (let j = 0; j < lev; j++) { r = (r << 1) | (x & 1); x >>= 1 } rev[i] = r }
    const cs = new Float64Array(n / 2), sn = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cs[i] = Math.cos(2 * Math.PI * i / n); sn[i] = Math.sin(2 * Math.PI * i / n) }
    return function (re, im, inv) {
      for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t } }
      const s = inv ? 1 : -1;
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let i = 0; i < n; i += size) for (let j = 0, k = 0; j < half; j++, k += step) {
          const a = i + j, b = a + half, wr = cs[k], wi = s * sn[k];
          const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
      }
    };
  }
  const fft = makeFFT(NFFT), re = new Float64Array(NFFT), im = new Float64Array(NFFT), norm = 1 / Math.sqrt(NFFT);
  const refl = (i, n) => { if (n === 1) return 0; const p = 2 * (n - 1); i = ((i % p) + p) % p; return i < n ? i : p - i };

  // (2 x SEG) segment -> Float32Array [4, BINS, T]
  function stft(seg, out) {
    const x = new Float64Array(PADLEN);
    for (let c = 0; c < 2; c++) {
      x.fill(0); x.set(seg[c]);                       // SCNet.forward pads with zeros to PADLEN
      for (let t = 0; t < T; t++) {
        const s0 = t * HOP - NFFT / 2;               // centered, reflect padded
        for (let i = 0; i < NFFT; i++) { const p = s0 + i; re[i] = x[p >= 0 && p < PADLEN ? p : refl(p, PADLEN)]; im[i] = 0 }
        fft(re, im, false);
        const oR = (2 * c) * BINS * T, oI = (2 * c + 1) * BINS * T;
        for (let k = 0; k < BINS; k++) { out[oR + k * T + t] = re[k] * norm; out[oI + k * T + t] = im[k] * norm }
      }
    }
    return out;
  }

  // Float32Array [16, BINS, T] -> callback(source, channel, Float64Array(SEG))
  const env = (() => { const e = new Float64Array(PADLEN + NFFT); for (let t = 0; t < T; t++) for (let i = 0; i < NFFT; i++) e[t * HOP + i] += 1; return e })();
  function istft(spec, each) {
    const y = new Float64Array(PADLEN + NFFT), sc = 1 / NFFT * Math.sqrt(NFFT);
    for (let s = 0; s < SRC; s++) for (let c = 0; c < 2; c++) {
      y.fill(0);
      const oR = ((s * 2 + c) * 2) * BINS * T, oI = oR + BINS * T;
      for (let t = 0; t < T; t++) {
        for (let k = 0; k < BINS; k++) { re[k] = spec[oR + k * T + t]; im[k] = spec[oI + k * T + t] }
        im[0] = 0; im[BINS - 1] = 0;
        for (let k = 1; k < BINS - 1; k++) { re[NFFT - k] = re[k]; im[NFFT - k] = -im[k] }
        fft(re, im, true);
        const o = t * HOP;
        for (let i = 0; i < NFFT; i++) y[o + i] += re[i] * sc;
      }
      const out = new Float64Array(SEG), off = NFFT / 2;
      for (let i = 0; i < SEG; i++) { const e = env[off + i]; out[i] = e > 1e-11 ? y[off + i] / e : 0 }
      each(s, c, out);
    }
  }

  // A processor turns one normalized segment (L, R: Float32Array(SEG)) into Float32Array(8*SEG): stem s, channel c at (s*2+c)*SEG.
  // run(Float32Array mix_spec) -> Promise<Float32Array stems_spec>
  function processor(run) {
    const spec = new Float32Array(4 * BINS * T);
    return async (L, R) => {
      stft([L, R], spec);
      const y = await run(spec), out = new Float32Array(8 * SEG);
      istft(y, (s, c, o) => out.set(o, (s * 2 + c) * SEG));
      return out;
    };
  }

  // ch: [L, R] Float32Array at 44.1 kHz. procs: processors, run side by side, one segment each at a time.
  // Returns {drums,bass,other,vocals}: [Float32Array L, Float32Array R]
  async function separate(ch, procs, opts = {}) {
    const step = opts.step || 0.5, onProgress = opts.onProgress || (() => {}), cancelled = opts.cancelled || (() => false);
    const N = ch[0].length;
    // normalize by the mono mix's mean and deviation (ddof 1)
    let sum = 0; for (let i = 0; i < N; i++) sum += (ch[0][i] + ch[1][i]) / 2;
    const mean = sum / N; let v = 0; for (let i = 0; i < N; i++) { const d = (ch[0][i] + ch[1][i]) / 2 - mean; v += d * d }
    const std = Math.sqrt(v / Math.max(1, N - 1)) + 1e-8;
    const hop = Math.max(1, Math.floor(SEG * step)), border = SEG - hop, wide = N > 2 * border && border > 0;
    const M = wide ? N + 2 * border : N, fade = Math.floor(SEG / 10), lead = wide ? border : 0;
    const xi = i => { const p = i - lead; return p >= 0 && p < N ? p : refl(p, N) };
    const starts = []; const cnt = Math.max(1, Math.ceil((M - SEG) / hop) + 1); for (let k = 0; k < cnt; k++) starts.push(k * hop);
    const out = {}; for (const s of SOURCES) out[s] = [new Float32Array(N), new Float32Array(N)];
    const wsum = new Float32Array(N), fadeIn = i => i < fade ? i / (fade - 1) : 1, K = starts.length;
    let next = 0, done = 0, alive = procs.length; const redo = [];
    onProgress(0, 0, K);
    const worker = async proc => {
      for (;;) {
        if (cancelled()) throw new Error('cancelled');
        const k = redo.length ? redo.pop() : next++; if (k >= K) { if (done >= K || !alive) return; await new Promise(r => setTimeout(r, 100)); continue }
        const s0 = starts[k], n = Math.min(SEG, M - s0), reflectTail = n > SEG / 2, seg = [new Float32Array(SEG), new Float32Array(SEG)];
        for (let c = 0; c < 2; c++) {
          const src = ch[c], dst = seg[c];
          for (let i = 0; i < n; i++) dst[i] = (src[xi(s0 + i)] - mean) / std;
          for (let i = n; i < SEG; i++) dst[i] = reflectTail ? dst[refl(i, n)] : 0;
        }
        let y; try { y = await proc(seg[0], seg[1]) } catch (e) { redo.push(k); if (!--alive) throw e; return } // another processor takes this part
        if (cancelled()) throw new Error('cancelled');
        const w = i => (k > 0 ? fadeIn(i) : 1) * (k < K - 1 ? fadeIn(SEG - 1 - i) : 1);
        for (let s = 0; s < SRC; s++) for (let c = 0; c < 2; c++) {
          const dst = out[SOURCES[s]][c], o = (s * 2 + c) * SEG;
          for (let i = 0; i < n; i++) { const g = s0 + i - lead; if (g >= 0 && g < N) dst[g] += y[o + i] * std * w(i) }
        }
        for (let i = 0; i < n; i++) { const g = s0 + i - lead; if (g >= 0 && g < N) wsum[g] += w(i) }
        done++; onProgress(done / K, done, K);
        await new Promise(r => setTimeout(r, 0));
      }
    };
    await Promise.all(procs.map(worker));
    for (const s of SOURCES) for (const a of out[s]) for (let i = 0; i < N; i++) a[i] = wsum[i] > 0 ? a[i] / wsum[i] : 0;
    return out;
  }

  G.SCNet = { separate, processor, SEG, SOURCES, SHAPE: [1, 4, BINS, T] };
})(typeof self !== 'undefined' ? self : globalThis);
