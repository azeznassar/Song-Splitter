// Listens to 30 seconds of the song with the Beat This! network and reports the tempo it hears.
self.onmessage = async e => {
  try {
    const { base, model, x } = e.data;
    importScripts(base + 'ort.webgpu.min.js', base + 'beat.js');
    ort.env.wasm.wasmPaths = base; ort.env.wasm.numThreads = 1;
    const s = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ['wasm'] }), m = BeatNet.mel(x);
    const r = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', m.data, m.dims) });
    postMessage({ bpm: BeatNet.tempo(r.beat.data) });
  } catch (err) { postMessage({ bpm: 0, msg: String(err && err.message || err) }) }
};
