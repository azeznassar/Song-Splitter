// Around the Beat This! network (CPJKU, MIT): audio at 22.05 kHz -> log-mel frames, and beat scores -> tempo.
(function (G) {
  const N = 1024, HOP = 441, MELS = 128, SR = 22050;
  const cs = new Float64Array(N / 2), sn = new Float64Array(N / 2), win = new Float64Array(N);
  for (let i = 0; i < N / 2; i++) { cs[i] = Math.cos(2 * Math.PI * i / N); sn[i] = Math.sin(2 * Math.PI * i / N) }
  for (let i = 0; i < N; i++) win[i] = .5 - .5 * Math.cos(2 * Math.PI * i / N);
  function fft(re, im) {
    for (let i = 1, j = 0; i < N; i++) { let b = N >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t } }
    for (let size = 2; size <= N; size <<= 1) { const h = size >> 1, st = N / size; for (let i = 0; i < N; i += size) for (let j = 0, k = 0; j < h; j++, k += st) { const a = i + j, b = a + h, tr = re[b] * cs[k] + im[b] * sn[k], ti = im[b] * cs[k] - re[b] * sn[k]; re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti } }
  }
  // Slaney mel scale, triangles of height 1
  const toMel = f => f < 1000 ? f * 3 / 200 : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27), toHz = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp((m - 15) * Math.log(6.4) / 27);
  const edge = Array.from({ length: MELS + 2 }, (_, i) => toHz(toMel(30) + (toMel(11000) - toMel(30)) * i / (MELS + 1)));
  const bank = Array.from({ length: MELS }, (_, m) => { const w = []; for (let k = 0; k <= N / 2; k++) { const f = k * SR / N, v = Math.min((f - edge[m]) / (edge[m + 1] - edge[m]), (edge[m + 2] - f) / (edge[m + 2] - edge[m + 1])); if (v > 0) w.push([k, v]) } return w });
  function mel(x) {
    const T = 1 + Math.floor(x.length / HOP), out = new Float32Array(T * MELS), re = new Float64Array(N), im = new Float64Array(N), mag = new Float64Array(N / 2 + 1), L = x.length;
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < N; i++) { let p = t * HOP - N / 2 + i; if (p < 0) p = -p; if (p >= L) p = 2 * L - 2 - p; re[i] = (x[p] || 0) * win[i]; im[i] = 0 }
      fft(re, im); for (let k = 0; k <= N / 2; k++) mag[k] = Math.hypot(re[k], im[k]) / 32;
      for (let m = 0; m < MELS; m++) { let s = 0; for (const [k, v] of bank[m]) s += mag[k] * v; out[t * MELS + m] = Math.log1p(1000 * s) }
    }
    return { data: out, dims: [1, T, MELS] };
  }
  // beat scores at 50 per second -> beats per minute, or 0 when too few beats were heard
  function tempo(b) {
    const p = []; for (let i = 0; i < b.length; i++) { if (!(b[i] > 0)) continue; let top = true; for (let j = Math.max(0, i - 3); j <= Math.min(b.length - 1, i + 3); j++) if (b[j] > b[i]) top = false; if (!top) continue; const a = b[Math.max(0, i - 1)], c = b[i], d = b[Math.min(b.length - 1, i + 1)], e = a - 2 * c + d; p.push(i + (e < 0 ? .5 * (a - d) / e : 0)) }
    if (p.length < 4) return 0;
    const d = p.slice(1).map((v, i) => v - p[i]), m = d.slice().sort((a, b) => a - b)[d.length >> 1], good = d.filter(v => Math.abs(v / m - 1) < .2), mean = good.reduce((a, v) => a + v, 0) / good.length;
    let k = mean;
    if (good.length / d.length > .8) { let n = 0; const xs = p.map((v, i) => i ? n += Math.round(d[i - 1] / m) : 0), mx = xs.reduce((a, v) => a + v, 0) / p.length, mp = p.reduce((a, v) => a + v, 0) / p.length; let u = 0, w = 0; xs.forEach((v, i) => { u += (v - mx) * (p[i] - mp); w += (v - mx) ** 2 }); const q = u / w; if (Math.abs(q / m - 1) < .04) k = q }
    return 3000 / k;
  }
  G.BeatNet = { mel, tempo, SR };
})(typeof self !== 'undefined' ? self : globalThis);
