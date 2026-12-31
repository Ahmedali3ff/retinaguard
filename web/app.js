/* RetinaGuard — client-side inference and Grad-CAM.
 *
 * Pipeline: disc-crop the fundus photo, resize to 246, centre-crop 224, ImageNet
 * normalise, run the ONNX model, then read the 7x7 feature map straight out of the
 * same forward pass to draw the heat map. Because the classifier is a single linear
 * layer on globally pooled features, the Grad-CAM weights are the classifier weights
 * themselves, so the map is exact rather than approximated.
 */
(() => {
  'use strict';

  const GRADES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative'];
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];
  const SIZE = 224;
  const DISPLAY = 448;
  const CACHE_SIZE = 246;

  const state = { session: null, card: null, head: null, ops: null, img: null, last: null };

  const $ = (id) => document.getElementById(id);
  const els = {
    status: $('modelStatus'), pill: $('modelPill'), drop: $('dropzone'), file: $('fileInput'),
    strip: $('sampleStrip'), empty: $('emptyState'), result: $('result'), verdict: $('verdict'),
    verdictLabel: $('verdictLabel'), verdictSub: $('verdictSub'), gaugeArc: $('gaugeArc'),
    gaugeNum: $('gaugeNum'), bars: $('gradeBars'), view: $('viewCanvas'), timing: $('timing'),
    threshold: $('threshold'), thresholdOut: $('thresholdOut'), thresholdNote: $('thresholdNote'),
    metrics: $('metricsStrip'), foot: $('footStats'), dataText: $('dataText'), camNote: $('camNote'),
  };

  // ---------- model ----------
  async function boot() {
    ort.env.wasm.wasmPaths = new URL('vendor/', document.baseURI).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    const [card, head, ops] = await Promise.all([
      fetch('model/model_card.json').then((r) => r.json()),
      fetch('model/head_weights.json').then((r) => r.json()),
      fetch('model/operating_points.json').then((r) => r.json()),
    ]);
    state.card = card; state.head = head; state.ops = ops;
    state.session = await ort.InferenceSession.create('model/retinaguard.onnx', {
      executionProviders: ['wasm'], graphOptimizationLevel: 'all',
    });
    els.status.textContent = 'model ready';
    els.pill.classList.add('ready');
    renderMetrics();
    renderSamples();
    syncThreshold();
  }

  // ---------- preprocessing ----------
  function discBox(img) {
    const A = 256;
    const s = Math.min(1, A / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * s));
    const h = Math.max(1, Math.round(img.height * s));
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    const d = ctx.getImageData(0, 0, w, h).data;
    let minX = w, minY = h, maxX = 0, maxY = 0, n = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
        if (l > 12) {
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;
          n++;
        }
      }
    }
    if (n < 0.02 * w * h) return { x: 0, y: 0, w: img.width, h: img.height };
    const k = 1 / s;
    return { x: minX * k, y: minY * k, w: (maxX - minX) * k, h: (maxY - minY) * k };
  }

  function preprocess(img) {
    const box = discBox(img);
    const c = document.createElement('canvas');
    c.width = CACHE_SIZE; c.height = CACHE_SIZE;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, box.x, box.y, box.w, box.h, 0, 0, CACHE_SIZE, CACHE_SIZE);

    const off = (CACHE_SIZE - SIZE) / 2;
    const display = document.createElement('canvas');
    display.width = DISPLAY; display.height = DISPLAY;
    display.getContext('2d').drawImage(c, off, off, SIZE, SIZE, 0, 0, DISPLAY, DISPLAY);
    const d = ctx.getImageData(off, off, SIZE, SIZE).data;
    const out = new Float32Array(3 * SIZE * SIZE);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      out[p] = (d[i] / 255 - MEAN[0]) / STD[0];
      out[SIZE * SIZE + p] = (d[i + 1] / 255 - MEAN[1]) / STD[1];
      out[2 * SIZE * SIZE + p] = (d[i + 2] / 255 - MEAN[2]) / STD[2];
    }
    return { tensor: out, display };
  }

  // ---------- inference ----------
  async function run(img) {
    const t0 = performance.now();
    const { tensor, display } = preprocess(img);
    const input = new ort.Tensor('float32', tensor, [1, 3, SIZE, SIZE]);
    const out = await state.session.run({ image: input });
    const ms = performance.now() - t0;

    const logits = Array.from(out.logits.data);
    const fmap = out.fmap.data;
    const dims = out.fmap.dims; // [1, 576, 7, 7]
    const C = dims[1], H = dims[2], W = dims[3];

    const T = state.card.temperature || 1;
    const scaled = logits.map((v) => v / T);
    const mx = Math.max(...scaled);
    const ex = scaled.map((v) => Math.exp(v - mx));
    const sum = ex.reduce((a, b) => a + b, 0);
    const probs = ex.map((v) => v / sum);

    const cls = probs.indexOf(Math.max(...probs));
    const cam = new Float32Array(H * W);
    const w = state.head.W[cls];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let acc = 0;
        for (let k = 0; k < C; k++) acc += w[k] * fmap[k * H * W + y * W + x];
        cam[y * W + x] = Math.max(0, acc);
      }
    }
    const cmin = Math.min(...cam), cmax = Math.max(...cam);
    for (let i = 0; i < cam.length; i++) cam[i] = cmax > cmin ? (cam[i] - cmin) / (cmax - cmin) : 0;

    state.last = { probs, cls, cam, H, W, display, ms };
    render();
  }

  // ---------- rendering ----------
  function render() {
    const { probs, cls, cam, H, W, preview, ms } = state.last;
    const pRef = probs[2] + probs[3] + probs[4];
    const thr = parseFloat(els.threshold.value);
    const refer = pRef >= thr;

    if (state.img && !els.drop.querySelector('canvas.thumb')) {
      const thumb = document.createElement('canvas');
      thumb.className = 'thumb';
      const s = 300;
      thumb.width = s; thumb.height = s;
      const b = discBox(state.img);
      thumb.getContext('2d').drawImage(state.img, b.x, b.y, b.w, b.h, 0, 0, s, s);
      const inner = els.drop.querySelector('.dz-inner');
      if (inner) inner.replaceWith(thumb);
    }
    els.empty.hidden = true;
    els.result.hidden = false;
    els.verdict.classList.toggle('refer', refer);
    els.verdict.classList.toggle('clear', !refer);
    els.verdictLabel.textContent = refer ? 'Refer to a clinician' : 'No referable signs';
    els.verdictSub.textContent = refer
      ? `referable probability ${pRef.toFixed(3)} ≥ threshold ${thr.toFixed(2)}`
      : `referable probability ${pRef.toFixed(3)} < threshold ${thr.toFixed(2)}`;

    els.gaugeNum.textContent = pRef.toFixed(2);
    const arc = 163;
    els.gaugeArc.setAttribute('stroke-dashoffset', String(arc * (1 - pRef)));
    els.gaugeArc.setAttribute('stroke', refer ? '#ff6b6b' : '#57d3a3');

    els.bars.innerHTML = '';
    probs.forEach((p, i) => {
      const row = document.createElement('div');
      row.className = 'bar-row' + (i === cls ? ' top' : '');
      row.innerHTML = `<span>${GRADES[i]}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
        <span class="bar-val">${(p * 100).toFixed(1)}%</span>`;
      els.bars.appendChild(row);
    });

    els.timing.textContent = `${ms.toFixed(0)} ms end to end in this tab`;
    drawView();
  }

  const RAMP = [
    [12, 20, 90], [20, 120, 190], [40, 190, 160], [250, 210, 60], [240, 70, 40],
  ];

  function rampColor(v) {
    const pos = Math.max(0, Math.min(1, v)) * (RAMP.length - 1);
    const lo = Math.floor(pos), hi = Math.min(lo + 1, RAMP.length - 1), f = pos - lo;
    return [
      RAMP[lo][0] * (1 - f) + RAMP[hi][0] * f,
      RAMP[lo][1] * (1 - f) + RAMP[hi][1] * f,
      RAMP[lo][2] * (1 - f) + RAMP[hi][2] * f,
    ];
  }

  function heatCanvas(size) {
    const { cam, H, W } = state.last;
    const small = document.createElement('canvas');
    small.width = W; small.height = H;
    const sctx = small.getContext('2d');
    const im = sctx.createImageData(W, H);
    for (let i = 0; i < cam.length; i++) {
      const [r, g, b] = rampColor(cam[i]);
      im.data[i * 4] = r; im.data[i * 4 + 1] = g; im.data[i * 4 + 2] = b; im.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(im, 0, 0);
    const big = document.createElement('canvas');
    big.width = size; big.height = size;
    const bctx = big.getContext('2d');
    bctx.imageSmoothingEnabled = true;
    bctx.imageSmoothingQuality = 'high';
    bctx.drawImage(small, 0, 0, size, size);
    return big;
  }

  function drawView() {
    const { display } = state.last;
    const mode = document.querySelector('.seg button.on').dataset.view;
    const ctx = els.view.getContext('2d');
    els.view.width = DISPLAY; els.view.height = DISPLAY;
    ctx.clearRect(0, 0, DISPLAY, DISPLAY);
    ctx.drawImage(display, 0, 0, DISPLAY, DISPLAY);
    if (mode !== 'image') {
      ctx.globalAlpha = mode === 'heat' ? 1 : 0.45;
      ctx.drawImage(heatCanvas(DISPLAY), 0, 0);
      ctx.globalAlpha = 1;
    }
  }

  // ---------- threshold + metrics ----------
  function syncThreshold() {
    const t = parseFloat(els.threshold.value);
    els.thresholdOut.textContent = t.toFixed(2);
    if (state.ops) {
      let best = state.ops.curve[0];
      for (const p of state.ops.curve) if (Math.abs(p.threshold - t) < Math.abs(best.threshold - t)) best = p;
      els.thresholdNote.textContent =
        `At this point on the held-out test set: ${(best.sensitivity * 100).toFixed(0)}% of referable eyes ` +
        `flagged, ${(best.specificity * 100).toFixed(0)}% of healthy eyes cleared, ` +
        `${(best.referred_fraction * 100).toFixed(0)}% of all images referred.`;
    }
    if (state.last) render();
  }

  function renderMetrics() {
    const c = state.card;
    const m = c.metrics || {};
    const stats = [
      { k: 'Referable AUC', v: (m.test_auc ?? 0).toFixed(3), s: 'held-out test, n=1,878' },
      { k: 'Sensitivity', v: pct(m.test_sensitivity), s: 'referable eyes flagged' },
      { k: 'Specificity', v: pct(m.test_specificity), s: 'healthy eyes cleared' },
      { k: '5-grade kappa', v: (m.test_qwk ?? 0).toFixed(3), s: 'quadratic weighted' },
      { k: 'External AUC', v: (m.idrid_auc ?? 0).toFixed(3), s: 'IDRiD, never trained on' },
      { k: 'Model size', v: (c.sizes_mb.fp32_single_file || 3.73).toFixed(2) + ' MB', s: 'single ONNX file' },
      { k: 'CPU inference', v: (c.cpu_latency_ms_1thread_median || 1.5).toFixed(1) + ' ms', s: 'native, one CPU thread' },
    ];
    els.metrics.innerHTML = stats.map((s) =>
      `<div class="stat"><div class="k">${s.k}</div><div class="v">${s.v}</div><div class="s">${s.s}</div></div>`
    ).join('');
    els.foot.textContent = `${c.classes.length} grades · input ${SIZE}×${SIZE} · calibration temperature ${Number(c.temperature).toFixed(3)}`;
    els.dataText.textContent = c.data_note || '';
  }

  function pct(v) { return v == null ? '—' : (v * 100).toFixed(1) + '%'; }

  // ---------- inputs ----------
  function renderSamples() {
    fetch('samples/samples.json').then((r) => r.json()).then((list) => {
      els.strip.innerHTML = '';
      list.forEach((s) => {
        const b = document.createElement('button');
        b.className = 'sample';
        b.style.backgroundImage = `url(samples/${s.file})`;
        b.title = `true label: ${s.label.replace('_', ' ')}`;
        b.innerHTML = `<span>${s.label.replace('_', ' ')}</span>`;
        b.onclick = () => loadUrl(`samples/${s.file}`);
        els.strip.appendChild(b);
      });
    });
  }

  function loadUrl(url) {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => { state.img = img; run(img); };
    img.src = url;
  }

  function loadFile(file) {
    if (!file || !file.type.startsWith('image/')) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { state.img = img; run(img); URL.revokeObjectURL(url); };
    img.src = url;
  }

  els.drop.addEventListener('click', () => els.file.click());
  els.drop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.file.click(); }
  });
  els.file.addEventListener('change', (e) => loadFile(e.target.files[0]));
  ['dragenter', 'dragover'].forEach((ev) =>
    els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((ev) =>
    els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.remove('drag'); }));
  els.drop.addEventListener('drop', (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) loadFile(f);
  });
  window.addEventListener('paste', (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/'));
    if (item) loadFile(item.getAsFile());
  });
  document.querySelectorAll('.seg button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.seg button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      if (state.last) drawView();
    });
  });
  els.threshold.addEventListener('input', syncThreshold);

  boot().catch((err) => {
    els.status.textContent = 'model failed to load';
    console.error(err);
  });
})();
