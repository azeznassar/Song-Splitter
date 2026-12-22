// Runs SCNet on one CPU core: the page starts several of these to use more cores.
let proc = null;
self.onmessage = async e => {
  const d = e.data;
  if (d.type === 'init') {
    try {
      importScripts(d.base + 'ort.webgpu.min.js', d.base + 'scnet.js');
      ort.env.wasm.wasmPaths = d.base; ort.env.wasm.numThreads = 1;
      const sess = await ort.InferenceSession.create(new Uint8Array(d.model), { executionProviders: ['wasm'] });
      proc = SCNet.processor(spec => sess.run({ mix_spec: new ort.Tensor('float32', spec, SCNet.SHAPE) }).then(r => r.stems_spec.data));
      postMessage({ type: 'ready' });
    } catch (err) { postMessage({ type: 'fail', msg: String(err && err.message || err) }) }
  } else if (d.type === 'seg') {
    try { const out = await proc(d.L, d.R); postMessage({ type: 'out', out }, [out.buffer]) }
    catch (err) { postMessage({ type: 'err', msg: String(err && err.message || err) }) }
  }
};
