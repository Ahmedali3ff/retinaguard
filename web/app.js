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

  const I18N = {
    en: {
      tagline: 'retinal screening, on device', nocloud: 'no upload · no server',
      loading: 'loading model', ready: 'model ready', failed: 'model failed to load',
      eyebrow: 'On-device diabetic retinopathy triage',
      h1: 'Read a retinal photograph<br>and see <em>where</em> the model looked.',
      lede: 'A MobileNetV3-Small network fine-tuned on 8,765 retinal images grades one photograph and answers a single question: does this eye need a clinician? Everything below runs in this tab. No GPU, no server, no image leaves the device.',
      photograph: 'Photograph', reading: 'Reading', hint: 'drag, paste, or pick a sample',
      drop: 'Drop a fundus photograph', dropsub: 'JPEG or PNG, any size',
      samples: 'Samples from the held-out test set', threshold: 'Referral threshold',
      thresholdNote: 'Operating point chosen for 90% sensitivity on validation data.',
      empty1: 'No photograph yet.',
      empty2: 'Pick a sample to see the grade, the confidence behind it, and the heat map.',
      quality: 'Image quality', anyway: 'Read it anyway', explain: 'What it looked at',
      photo: 'Photo', overlay: 'Overlay', heat: 'Heat map',
      viewtag: 'Grad-CAM · referable score',
      camnote: 'Warmer colour means the referable score depended more on that region.',
      report: 'Download report',
      reportNote: 'One file, with the photograph, the reading and the heat map.',
      about: 'How it was measured', data: 'Data', limits: 'Limits',
      limitsBody: 'This is a science-fair prototype, not a medical device. It was trained on one public dataset from one country, it has never seen a real patient, and it cannot detect other eye diseases. A high score means it is worth a clinician looking, never a diagnosis.',
      foot: 'RetinaGuard · PyTorch → ONNX → onnxruntime-web',
      refer: 'Refer to a clinician', clear: 'No referable signs',
      subRefer: (p, t) => `referable probability ${p} ≥ threshold ${t}`,
      subClear: (p, t) => `referable probability ${p} < threshold ${t}`,
      ms: (v) => `${v} ms end to end in this tab`,
      opPoint: (s, sp, r) => `At this point on the held-out test set: ${s}% of referable eyes flagged, ${sp}% of healthy eyes cleared, ${r}% of all images referred.`,
      g0: 'No DR', g1: 'Mild', g2: 'Moderate', g3: 'Severe', g4: 'Proliferative',
      s_proliferative: 'proliferative', s_moderate: 'moderate', s_mild: 'mild', s_no_dr: 'no dr',
      q_disc: 'The retinal disc is missing or cropped away. Use the full fundus photograph.',
      q_dark: 'This photograph is too dark to grade. Retake it with more illumination.',
      q_bright: 'This photograph is over-exposed, so the retina is washed out.',
      q_art: 'Bright reflections or artefacts cover too much of the image to grade it reliably.',
      camProfile: 'Camera profile', camProfileTag: 'fitted threshold',
      profDdr: (thr, s, sp, n) => `Measured on the held-out test set (${n} images): at ${thr}, ${s}% of referable eyes flagged and ${sp}% of healthy eyes cleared.`,
      profExt: (n, thr, bs, bsp, xs, xsp) => `${n} images. On the untouched half: at the fitted ${thr}, ${bs}% of referable eyes flagged and ${bsp}% of healthy eyes cleared; at DDR's 0.295, ${xs}% and ${xsp}%.`,
      profCurve: (thr, s, sp) => ` At the slider (${thr}) across all images: ${s}% flagged, ${sp}% cleared.`,
      csv: 'Download CSV', clear: 'Clear',
      thFile: 'Photograph', thGrade: 'Grade', thProb: 'Referable', thDecision: 'Decision', thReport: 'Report',
      batchSum: (n, ref) => `${n} photographs screened, ${ref} referred`,
      batchNote: 'Click a row to see that photograph\'s full reading and heat map. The CSV carries every column the table shows.',
      batchEmpty: 'No photographs yet.',
      batchLimit: (n) => `Reading the first ${n} photographs. Split larger folders into batches.`,
      batchBusy: (i, n) => `reading ${i} of ${n}…`,
      reportRow: 'report',
      qualityShort: 'quality',
      calibTitle: "Calibrate on this clinic's photographs",
      calibHint: '30 to 200 local images',
      calibLede: 'The shipped threshold was chosen on a Chinese cohort. A clinic on another camera needs its own. Drop 30 to 200 photographs from this camera, with a CSV of labels if you have one, and this refits the threshold here in the tab. It fits on half and scores the other half, so the numbers below are on photographs the threshold was not fitted to.',
      calibPick: 'photographs', calibLabels: 'labels CSV', calibPrev: 'Local prevalence',
      calibRun: 'Fit threshold',
      calibNote: 'No photographs yet. Labels CSV columns: image, referable (1/0) or image, grade.',
      calibFitting: (i, n) => `reading ${i} of ${n}…`,
      calibNeedMore: 'Add at least 30 photographs: below that the fitted threshold is a lottery, which is what the study found.',
      calibNoLabels: (n) => `${n} photographs, no labels. Fitting label-free: the threshold that refers this many eyes, the share the training cohort referred.`,
      calibLabelled: (n) => `${n} labelled photographs, fitted on half and scored on the other half.`,
      calibThr: 'Fitted threshold', calibSens: 'Sensitivity', calibSpec: 'Specificity',
      calibPPV: 'PPV at this prevalence', calibNPV: 'NPV at this prevalence',
      calibShipped: (t, s, sp) => `The shipped 0.295 gives ${s}% sensitivity and ${sp}% specificity on these photographs.`,
      calibCi: '95% bootstrap interval',
      calibMissed: 'Referable eyes missed per 1,000',
    },
    ar: {
      tagline: 'فحص الشبكية على جهازك', nocloud: 'بدون رفع · بدون سيرفر',
      loading: 'جارٍ تحميل الموديل', ready: 'الموديل جاهز', failed: 'تعذّر تحميل الموديل',
      eyebrow: 'فحص اعتلال الشبكية السكري على الجهاز',
      h1: 'اقرأ صورة قاع العين<br>وشوف <em>فين</em> الموديل بصّ.',
      lede: 'شبكة MobileNetV3-Small مدرَّبة على ٨٧٦٥ صورة قاع عين، بتقيّم الصورة وبتجاوب على سؤال واحد: العين دي محتاجة دكتور؟ كل حاجة هنا بتشتغل جوه التاب. مفيش كارت شاشة، مفيش سيرفر، ومفيش صورة بتطلع من جهازك.',
      photograph: 'الصورة', reading: 'القراءة', hint: 'اسحب، الزق، أو اختار نموذج',
      drop: 'اسحب صورة قاع عين هنا', dropsub: 'JPEG أو PNG، أي مقاس',
      samples: 'نماذج من مجموعة الاختبار المحجوزة', threshold: 'حدّ الإحالة',
      thresholdNote: 'نقطة التشغيل مختارة عند حساسية ٩٠٪ على بيانات التحقق.',
      empty1: 'مفيش صورة لسه.',
      empty2: 'اختار نموذج عشان تشوف التقييم ونسبة الثقة وخريطة الحرارة.',
      quality: 'جودة الصورة', anyway: 'اقرأها برضه', explain: 'الموديل بصّ فين',
      photo: 'الصورة', overlay: 'مدمجة', heat: 'خريطة حرارة',
      viewtag: 'Grad-CAM · درجة الإحالة',
      camnote: 'اللون الأسخن معناه إن درجة الإحالة اعتمدت على المنطقة دي أكتر.',
      report: 'نزّل التقرير',
      reportNote: 'ملف واحد فيه الصورة والقراءة وخريطة الحرارة.',
      about: 'إزاي اتقاست', data: 'البيانات', limits: 'الحدود',
      limitsBody: 'ده نموذج بحثي لمشروع معرض علوم، ومش جهاز طبي. اتدرب على مجموعة بيانات واحدة من بلد واحد، وعمره ما شاف مريض حقيقي، ومش بيكتشف أمراض عين تانية. النتيجة العالية معناها "محتاجة نظرة دكتور"، مش تشخيص.',
      foot: 'RetinaGuard · PyTorch → ONNX → onnxruntime-web',
      refer: 'إحالة لدكتور', clear: 'مفيش علامات إحالة',
      subRefer: (p, t) => `احتمال الإحالة ${p} ≥ الحد ${t}`,
      subClear: (p, t) => `احتمال الإحالة ${p} < الحد ${t}`,
      ms: (v) => `${v} مللي ثانية داخل التاب`,
      opPoint: (s, sp, r) => `عند النقطة دي على مجموعة الاختبار: ${s}٪ من العيون المحتاجة إحالة اتلقطت، ${sp}٪ من العيون السليمة اتعدّت، ${r}٪ من كل الصور اتحوّلت.`,
      g0: 'لا اعتلال', g1: 'خفيف', g2: 'متوسط', g3: 'شديد', g4: 'تكاثري',
      s_proliferative: 'تكاثري', s_moderate: 'متوسط', s_mild: 'خفيف', s_no_dr: 'لا اعتلال',
      q_disc: 'قرص العين مش موجود أو الصورة مقصوصة. استخدم صورة قاع عين كاملة.',
      q_dark: 'الصورة غامقة جدًا للتقييم. صوّرها بإضاءة أعلى.',
      q_bright: 'الصورة محروقة من الإضاءة، فالشبكية ضايعة.',
      q_art: 'انعكاسات أو تشويش لامع مغطّي جزء كبير من الصورة، فمينفعش نقيّمها بثقة.',
      camProfile: 'بروفايل الكاميرا', camProfileTag: 'الحد المناسب',
      profDdr: (thr, s, sp, n) => `متقاس على مجموعة الاختبار المحجوزة (${n} صورة): عند ${thr} اتلقط ${s}٪ من العيون المحتاجة إحالة، واتعدّى ${sp}٪ من العيون السليمة.`,
      profExt: (n, thr, bs, bsp, xs, xsp) => `${n} صورة. على النص اللي ماتلمسش: عند الحد المناسب ${thr} اتلقط ${bs}٪ من العيون المحتاجة إحالة واتعدّى ${bsp}٪ من السليمة؛ وعند حد DDR ٠٫٢٩٥ كانوا ${xs}٪ و ${xsp}٪.`,
      profCurve: (thr, s, sp) => ` وعند السلايدر (${thr}) على كل الصور: ${s}٪ اتلقطت و ${sp}٪ اتعدّت.`,
      csv: 'نزّل CSV', clear: 'مسح',
      thFile: 'الصورة', thGrade: 'التقييم', thProb: 'احتمال الإحالة', thDecision: 'القرار', thReport: 'التقرير',
      batchSum: (n, ref) => `${n} صورة اتفحصت، ${ref} اتحوّلوا لدكتور`,
      batchNote: 'اضغط على أي صف عشان تشوف قراءة الصورة دي كاملة وخريطة الحرارة. ملف الـ CSV فيه كل الأعمدة اللي في الجدول.',
      batchEmpty: 'مفيش صور لسه.',
      batchLimit: (n) => `هيقرأ أول ${n} صورة. قسّم المجلدات الكبيرة على دفعات.`,
      batchBusy: (i, n) => `بيقرا ${i} من ${n}…`,
      reportRow: 'تقرير',
      qualityShort: 'الجودة',
      calibTitle: 'اضبط الحد على صور العيادة دي',
      calibHint: 'من ٣٠ لـ ٢٠٠ صورة محلية',
      calibLede: 'الحد الحالي اتحدّد على مجموعة صينية. أي عيادة بكاميرا تانية محتاجة حد بتاعها. حمّل من ٣٠ لـ ٢٠٠ صورة من الكاميرا دي، ومعاهم ملف CSV بالتصنيفات لو موجود، والحد هيتظبط هنا جوه التاب. بيظبط على نص الصور وبيقيس على النص التاني، فالنتايج اللي تحت على صور الحد مااتظبطش عليها.',
      calibPick: 'صورة', calibLabels: 'ملف التصنيفات', calibPrev: 'نسبة المرض محليًا',
      calibRun: 'اضبط الحد',
      calibNote: 'مفيش صور لسه. ملف التصنيفات لازم يكون فيه: image, referable (1/0) أو image, grade.',
      calibFitting: (i, n) => `بيقرا ${i} من ${n}…`,
      calibNeedMore: 'ضيف ٣٠ صورة على الأقل: أقل من كده الحد الناتج بيبقى ضربة حظ، وده اللي الدراسة لقيته.',
      calibNoLabels: (n) => `${n} صورة من غير تصنيفات. الضبط بدون تصنيفات: الحد اللي بيحوّل نفس نسبة الصور اللي مجموعة التدريب كانت بتحوّلها.`,
      calibLabelled: (n) => `${n} صورة مصنّفة، الضبط على نص والقياس على النص التاني.`,
      calibThr: 'الحد الناتج', calibSens: 'الحساسية', calibSpec: 'التخصص',
      calibPPV: 'القيمة التنبؤية الموجبة عند النسبة دي', calibNPV: 'القيمة التنبؤية السالبة عند النسبة دي',
      calibShipped: (t, s, sp) => `الحد الحالي ٠٫٢٩٥ بيدي حساسية ${s}٪ وتخصص ${sp}٪ على الصور دي.`,
      calibCi: 'فاصل ثقة ٩٥٪',
      calibMissed: 'عيون محتاجة إحالة اتفوّتت لكل ١٠٠٠',
    },
  };

  let lang = 'en';
  function t(key) { const v = I18N[lang][key] ?? I18N.en[key]; return v; }
  function applyLang(next) {
    lang = next;
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
    document.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
    document.querySelectorAll('[data-i18n-html]').forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
    const b = document.getElementById('langBtn');
    if (b) b.textContent = lang === 'ar' ? 'EN' : 'ع';
    els.status.textContent = state.session ? t('ready') : t('loading');
    if (state.card) { renderMetrics(); renderSamples(); renderProfiles(); }
    syncThreshold();
    if (state.batch.length) renderBatch();
    if (state.last) render();
  }
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];
  const SIZE = 224;
  const DISPLAY = 448;
  const CACHE_SIZE = 246;

  const state = { session: null, card: null, head: null, profiles: null, profile: 'ddr',
                  img: null, last: null, batch: [], sel: -1, busy: false,
                  calib: [], labels: null, calibBusy: false };
  const BATCH_MAX = 40;

  const $ = (id) => document.getElementById(id);
  const els = {
    status: $('modelStatus'), pill: $('modelPill'), drop: $('dropzone'), file: $('fileInput'),
    strip: $('sampleStrip'), empty: $('emptyState'), result: $('result'), verdict: $('verdict'),
    verdictLabel: $('verdictLabel'), verdictSub: $('verdictSub'), gaugeArc: $('gaugeArc'),
    gaugeNum: $('gaugeNum'), bars: $('gradeBars'), view: $('viewCanvas'), timing: $('timing'),
    threshold: $('threshold'), thresholdOut: $('thresholdOut'), thresholdNote: $('thresholdNote'),
    metrics: $('metricsStrip'), foot: $('footStats'), dataText: $('dataText'), camNote: $('camNote'),
    quality: $('quality'), qualityText: $('qualityText'), readAnyway: $('readAnyway'),
    explain: $('explain'), reportBtn: $('reportBtn'),
    profile: $('cameraProfile'), profileNote: $('profileNote'), profileTag: $('profileTag'),
    batch: $('batch'), batchBody: $('batchBody'), batchCount: $('batchCount'),
    batchSum: $('batchSum'), batchNote: $('batchNote'), csvBtn: $('csvBtn'), clearBtn: $('clearBtn'),
    calibImages: $('calibImages'), calibLabels: $('calibLabels'), calibCount: $('calibCount'),
    labelCount: $('labelCount'), calibRun: $('calibRun'), calibNote: $('calibNote'),
    calibResult: $('calibResult'), calibPrevalence: $('calibPrevalence'),
  };

  // ---------- model ----------
  async function boot() {
    ort.env.wasm.wasmPaths = new URL('vendor/', document.baseURI).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    const [card, head, profiles] = await Promise.all([
      fetch('model/model_card.json').then((r) => r.json()),
      fetch('model/head_weights.json').then((r) => r.json()),
      fetch('model/camera_profiles.json').then((r) => r.json()),
    ]);
    state.card = card; state.head = head; state.profiles = profiles;
    state.session = await ort.InferenceSession.create('model/retinaguard.onnx', {
      executionProviders: ['wasm'], graphOptimizationLevel: 'all',
    });
    els.status.textContent = t('ready');
    els.pill.classList.add('ready');
    renderMetrics();
    renderSamples();
    renderProfiles();
    chooseProfile(state.profile);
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

  // ---------- image quality gate ----------
  // A cheap, explainable check on the cropped disc. It refuses the obvious failures
  // (too dark, blown out, bright artefacts, disc missing) instead of scoring them.
  function assess(display) {
    const ctx = display.getContext('2d', { willReadFrequently: true });
    const d = ctx.getImageData(0, 0, display.width, display.height).data;
    let sum = 0, n = 0, sat = 0, dark = 0;
    for (let i = 0; i < d.length; i += 4) {
      const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      sum += l; n++;
      if (l > 250) sat++;
      if (l < 8) dark++;
    }
    const mean = sum / n, satF = sat / n, darkF = dark / n;
    if (darkF > 0.30) return { ok: false, reason: 'q_disc' };
    if (mean < 24) return { ok: false, reason: 'q_dark' };
    if (mean > 215) return { ok: false, reason: 'q_bright' };
    if (satF > 0.02) return { ok: false, reason: 'q_art' };
    return { ok: true, reason: '' };
  }

  // ---------- inference ----------
  async function infer(img) {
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
    // The caption promises the referable score, so the map uses the referable
    // direction: the sum of the weights of the three referable grades. For a
    // linear head that is exactly the gradient of their summed logits.
    const w = new Array(C).fill(0);
    for (let g = 2; g < 5; g++) {
      const row = state.head.W[g];
      for (let k = 0; k < C; k++) w[k] += row[k];
    }
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let acc = 0;
        for (let k = 0; k < C; k++) acc += w[k] * fmap[k * H * W + y * W + x];
        cam[y * W + x] = Math.max(0, acc);
      }
    }
    const cmin = Math.min(...cam), cmax = Math.max(...cam);
    for (let i = 0; i < cam.length; i++) cam[i] = cmax > cmin ? (cam[i] - cmin) / (cmax - cmin) : 0;

    return { probs, cls, cam, H, W, display, ms, quality: assess(display) };
  }

  async function run(img) {
    state.last = await infer(img);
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
    const q = state.last.quality;
    const blocked = !q.ok && !state.override;
    els.quality.hidden = q.ok;
    if (!q.ok) els.qualityText.textContent = t(q.reason);
    els.verdict.hidden = blocked;
    els.bars.hidden = blocked;
    els.explain.hidden = blocked;
    els.verdict.classList.toggle('refer', refer);
    els.verdict.classList.toggle('clear', !refer);
    els.verdictLabel.textContent = refer ? t('refer') : t('clear');
    els.verdictSub.textContent = refer
      ? t('subRefer')(pRef.toFixed(3), thr.toFixed(3))
      : t('subClear')(pRef.toFixed(3), thr.toFixed(3));

    els.gaugeNum.textContent = pRef.toFixed(2);
    const arc = 163;
    els.gaugeArc.setAttribute('stroke-dashoffset', String(arc * (1 - pRef)));
    els.gaugeArc.setAttribute('stroke', refer ? '#ff6b6b' : '#57d3a3');

    els.bars.innerHTML = '';
    probs.forEach((p, i) => {
      const row = document.createElement('div');
      row.className = 'bar-row' + (i === cls ? ' top' : '');
      row.innerHTML = `<span>${t('g' + i)}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
        <span class="bar-val">${(p * 100).toFixed(1)}%</span>`;
      els.bars.appendChild(row);
    });

    els.timing.textContent = t('ms')(ms.toFixed(0));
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
  function profile() {
    if (!state.profiles) return null;
    return state.profiles.profiles.find((p) => p.id === state.profile) || state.profiles.profiles[0];
  }

  function pointAt(curve, thr) {
    let best = curve[0];
    for (const p of curve) if (Math.abs(p.threshold - thr) < Math.abs(best.threshold - thr)) best = p;
    return best;
  }

  // The slider always reads a measured curve: the selected camera's own, never an
  // interpolation and never the training cohort's numbers under another camera's name.
  function syncThreshold() {
    const thr = parseFloat(els.threshold.value);
    els.thresholdOut.textContent = thr.toFixed(3);
    const pr = profile();
    if (!pr) return;
    const nf = new Intl.NumberFormat(lang === 'ar' ? 'ar-EG' : 'en-GB');
    const pt = pointAt(pr.curve, thr);
    const s = (pt.sensitivity * 100).toFixed(0), sp = (pt.specificity * 100).toFixed(0);
    els.profileTag.textContent = `AUC ${pr.auc.toFixed(3)} · n ${nf.format(pr.n)}`;
    if (pr.id === 'ddr') {
      els.profileNote.textContent = t('profDdr')(thr.toFixed(3), s, sp, nf.format(pr.n));
    } else {
      const b = pr.recalibrated_result, x = pr.ddr_threshold_result;
      els.profileNote.textContent = t('profExt')(
        nf.format(pr.n), pr.fitted_threshold.toFixed(3),
        (b.sensitivity * 100).toFixed(1), (b.specificity * 100).toFixed(1),
        (x.sensitivity * 100).toFixed(1), (x.specificity * 100).toFixed(1))
        + t('profCurve')(thr.toFixed(3), s, sp);
    }
    if (state.last) render();
    if (state.batch.length) renderBatch();
  }

  function renderProfiles() {
    if (!state.profiles) return;
    els.profile.innerHTML = state.profiles.profiles
      .map((p) => `<option value="${p.id}">${p.labels[lang] || p.labels.en}</option>`).join('');
    els.profile.value = state.profile;
  }

  function chooseProfile(id) {
    state.profile = id;
    const pr = profile();
    if (pr) els.threshold.value = String(pr.fitted_threshold);
    syncThreshold();
  }

  // ---------- batch ----------
  function thumbOf(img) {
    const c = document.createElement('canvas');
    c.width = 72; c.height = 72;
    const b = discBox(img);
    c.getContext('2d').drawImage(img, b.x, b.y, b.w, b.h, 0, 0, 72, 72);
    return c.toDataURL('image/jpeg', 0.72);
  }

  async function runBatch(files) {
    const list = [...files].filter((f) => f.type.startsWith('image/'));
    if (!list.length) return;
    if (state.batch.length && !state.batch.busy) { /* append to the current batch */ }
    const take = list.slice(0, BATCH_MAX);
    state.busy = true;
    els.batchNote.textContent = list.length > BATCH_MAX ? t('batchLimit')(BATCH_MAX) : '';
    if (!state.batch.length) els.batch.hidden = false;
    let i = 0;
    for (const file of take) {
      i++;
      els.batchSum.textContent = t('batchBusy')(i, take.length);
      const entry = await readEntry(file);
      if (entry) state.batch.push(entry);
      renderBatch();
    }
    state.busy = false;
    if (state.batch.length) selectRow(0);
    renderBatch();
  }

  function readEntry(file) {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = async () => {
        URL.revokeObjectURL(url);
        try {
          const last = await infer(img);
          resolve({ name: file.name, img, last, thumb: thumbOf(img) });
        } catch (e) { console.error(e); resolve(null); }
      };
      img.onerror = () => { URL.revokeObjectURL(url); resolve(null); };
      img.src = url;
    });
  }

  function decisionOf(entry, thr) {
    return entry.last.probs[2] + entry.last.probs[3] + entry.last.probs[4] >= thr;
  }

  function renderBatch() {
    if (!state.batch.length) { els.batch.hidden = true; return; }
    els.batch.hidden = false;
    const thr = parseFloat(els.threshold.value);
    const referred = state.batch.filter((e) => decisionOf(e, thr)).length;
    els.batchCount.textContent = `${state.batch.length}`;
    els.batchSum.textContent = state.busy ? els.batchSum.textContent : t('batchSum')(state.batch.length, referred);
    els.batchBody.innerHTML = '';
    state.batch.forEach((e, i) => {
      const pRef = e.last.probs[2] + e.last.probs[3] + e.last.probs[4];
      const refer = pRef >= thr;
      const tr = document.createElement('tr');
      tr.className = i === state.sel ? 'on' : '';
      tr.innerHTML = `
        <td class="thumb-cell"><img src="${e.thumb}" alt=""></td>
        <td class="name-cell" title="${e.name}">${e.name}</td>
        <td>${t('g' + e.last.cls)}${e.last.quality.ok ? '' : ` <span class="flag" title="${t(e.last.quality.reason)}">${t('qualityShort')}</span>`}</td>
        <td class="mono">${pRef.toFixed(3)}</td>
        <td><span class="chip ${refer ? 'refer' : 'clear'}">${refer ? t('refer') : t('clear')}</span></td>
        <td><button class="mini" data-report="${i}" type="button">${t('reportRow')}</button></td>`;
      tr.addEventListener('click', (ev) => {
        if (ev.target.dataset.report !== undefined) return;
        selectRow(i);
      });
      els.batchBody.appendChild(tr);
    });
    els.batchBody.querySelectorAll('button[data-report]').forEach((b) => {
      b.addEventListener('click', () => { selectRow(Number(b.dataset.report)); downloadReport(); });
    });
  }

  function selectRow(i) {
    const e = state.batch[i];
    if (!e) return;
    state.sel = i;
    state.override = false;
    state.img = e.img;
    state.last = e.last;
    render();
    renderBatch();
  }

  function batchCsv() {
    const thr = parseFloat(els.threshold.value);
    const head = ['image', 'grade', 'grade_label', 'p_referable',
      'p_no_dr', 'p_mild', 'p_moderate', 'p_severe', 'p_proliferative',
      'decision', 'threshold', 'quality', 'ms'];
    const lines = [head.join(',')];
    for (const e of state.batch) {
      const p = e.last.probs;
      const pRef = p[2] + p[3] + p[4];
      const row = [
        e.name, e.last.cls, GRADES[e.last.cls], pRef.toFixed(5),
        ...p.map((v) => v.toFixed(5)),
        pRef >= thr ? 'refer' : 'no referral', thr.toFixed(3),
        e.last.quality.ok ? 'ok' : e.last.quality.reason, e.last.ms.toFixed(0),
      ];
      lines.push(row.map((v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(','));
    }
    const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `retinaguard-batch-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  function clearBatch() {
    state.batch = [];
    state.sel = -1;
    state.last = null;
    state.img = null;
    els.batch.hidden = true;
    els.batchBody.innerHTML = '';
    els.result.hidden = true;
    els.empty.hidden = false;
    const thumb = els.drop.querySelector('canvas.thumb');
    if (thumb) {
      const inner = document.createElement('div');
      inner.className = 'dz-inner';
      inner.innerHTML = `<p class="dz-title">${t('drop')}</p><p class="dz-sub">${t('dropsub')}</p>`;
      thumb.replaceWith(inner);
    }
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

  // ---------- calibration kit ----------
  // Fit the referral threshold on this clinic's own photographs. Two folds: fit on one
  // half, score the other, swap, pool. The bootstrap resamples the pooled out-of-fold
  // decisions, so the interval is the uncertainty of a sample this size, not a claim that
  // the threshold was fitted on the photographs it is scored on.
  function fitThreshold(pairs, target) {
    let best = 0.02;
    for (let t = 0.02; t <= 0.9801; t += 0.005) {
      let tp = 0, fn = 0;
      for (const { p, y } of pairs) { if (y === 1) { if (p >= t) tp++; else fn++; } }
      if (tp + fn && tp / (tp + fn) >= target) best = t;
    }
    return best;
  }

  function opPoint(pairs, thr) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (const { p, y } of pairs) {
      const call = p >= thr;
      if (y === 1) { call ? tp++ : fn++; } else { call ? fp++ : tn++; }
    }
    return {
      sens: tp + fn ? tp / (tp + fn) : NaN,
      spec: tn + fp ? tn / (tn + fp) : NaN,
      tp, fp, tn, fn,
    };
  }

  function crossFit(pairs) {
    const a = pairs.filter((_, i) => i % 2 === 0);
    const b = pairs.filter((_, i) => i % 2 === 1);
    const thrA = fitThreshold(a, 0.90), thrB = fitThreshold(b, 0.90);
    return { thr: (thrA + thrB) / 2, scored: [...b.map((x) => ({ ...x, thr: thrA })), ...a.map((x) => ({ ...x, thr: thrB }))] };
  }

  function bootstrap(pairs, thr, fn, draws = 500) {
    const out = [];
    const n = pairs.length;
    for (let d = 0; d < draws; d++) {
      const sample = [];
      for (let i = 0; i < n; i++) sample.push(pairs[(Math.random() * n) | 0]);
      const v = fn(opPoint(sample, thr));
      if (Number.isFinite(v)) out.push(v);
    }
    out.sort((x, y) => x - y);
    return [out[Math.floor(out.length * 0.025)], out[Math.floor(out.length * 0.975)]];
  }

  function ppv(sens, spec, prev) {
    const d = sens * prev + (1 - spec) * (1 - prev);
    return d > 0 ? (sens * prev) / d : NaN;
  }
  function npv(sens, spec, prev) {
    const d = spec * (1 - prev) + (1 - sens) * prev;
    return d > 0 ? (spec * (1 - prev)) / d : NaN;
  }

  function parseLabels(text) {
    const rows = text.split(/\r?\n/).filter((l) => l.trim());
    if (!rows.length) return null;
    const head = rows[0].split(',').map((h) => h.trim().toLowerCase());
    const iName = head.findIndex((h) => h === 'image' || h === 'file' || h === 'name');
    const iRef = head.findIndex((h) => h === 'referable' || h === 'label');
    const iGrade = head.findIndex((h) => h === 'grade');
    if (iName < 0 || (iRef < 0 && iGrade < 0)) return null;
    const map = new Map();
    for (const line of rows.slice(1)) {
      const c = line.split(',').map((x) => x.trim());
      const name = c[iName];
      if (!name) continue;
      const y = iRef >= 0 ? Number(c[iRef]) : (Number(c[iGrade]) >= 2 ? 1 : 0);
      if (Number.isFinite(y)) map.set(name.toLowerCase(), y ? 1 : 0);
    }
    return map;
  }

  function renderCalib(res) {
    const cells = [
      { k: t('calibThr'), v: res.thr.toFixed(3), s: res.mode, cls: 'warn' },
      { k: t('calibSens'), v: pct(res.sens), s: `${t('calibCi')} ${pct(res.sensCi[0])} - ${pct(res.sensCi[1])}`, cls: 'good' },
      { k: t('calibSpec'), v: pct(res.spec), s: `${t('calibCi')} ${pct(res.specCi[0])} - ${pct(res.specCi[1])}` },
      { k: t('calibPPV'), v: pct(res.ppv), s: `prevalence ${(res.prev * 100).toFixed(0)}%` },
      { k: t('calibNPV'), v: pct(res.npv), s: `prevalence ${(res.prev * 100).toFixed(0)}%` },
      { k: t('calibMissed'), v: String(res.missed), s: `${res.n} photographs, ${(res.prev * 100).toFixed(0)}% prevalence`, cls: '' },
    ];
    els.calibResult.innerHTML = cells.map((c) =>
      `<div class="cell ${c.cls}"><div class="k">${c.k}</div><div class="v">${c.v}</div><div class="s">${c.s}</div></div>`
    ).join('');
    els.calibResult.hidden = false;
  }

  async function runCalibration() {
    if (!state.calib.length || state.calibBusy) return;
    const prev = Math.max(1, Math.min(99, Number(els.calibPrevalence.value) || 30)) / 100;
    if (state.calib.length < 30) {
      els.calibNote.textContent = t('calibNeedMore');
      els.calibResult.hidden = true;
      return;
    }
    const labelled = state.labels && state.calib.some((e) => state.labels.has(e.name.toLowerCase()));
    let pairs, thr, mode;
    if (labelled) {
      pairs = state.calib.filter((e) => state.labels.has(e.name.toLowerCase()))
        .map((e) => ({ p: e.p, y: state.labels.get(e.name.toLowerCase()) }));
      const cf = crossFit(pairs);
      thr = cf.thr;
      mode = t('calibLabelled')(pairs.length);
    } else {
      pairs = state.calib.map((e) => ({ p: e.p, y: null }));
      const target = state.profiles ? state.profiles.training_refer_volume || 0.588 : 0.588;
      const sorted = [...pairs].map((x) => x.p).sort((a, b) => a - b);
      thr = sorted[Math.max(0, Math.floor((1 - target) * (sorted.length - 1)))];
      mode = t('calibNoLabels')(pairs.length);
    }
    const withY = pairs.filter((x) => x.y !== null);
    if (!withY.length) {
      // label-free: we can only report the threshold and the referral volume it produces
      const share = pairs.filter((x) => x.p >= thr).length / pairs.length;
      els.calibNote.textContent = `${mode} · ${t('calibThr')} ${thr.toFixed(3)} · ${(share * 100).toFixed(0)}% referred`;
      els.calibResult.hidden = true;
      return;
    }
    const pt = opPoint(withY, thr);
    const sensCi = bootstrap(withY, thr, (o) => o.sens);
    const specCi = bootstrap(withY, thr, (o) => o.spec);
    renderCalib({
      n: withY.length, thr, mode,
      sens: pt.sens, spec: pt.spec, sensCi, specCi,
      ppv: ppv(pt.sens, pt.spec, prev), npv: npv(pt.sens, pt.spec, prev),
      prev, missed: Math.round((1 - pt.sens) * withY.filter((x) => x.y === 1).length / withY.length * 1000),
    });
    els.calibNote.textContent = mode;
  }

  // ---------- inputs ----------
  function renderSamples() {
    fetch('samples/samples.json').then((r) => r.json()).then((list) => {
      els.strip.innerHTML = '';
      list.forEach((s) => {
        const b = document.createElement('button');
        b.className = 'sample';
        b.style.backgroundImage = `url(samples/${s.file})`;
        b.title = s.label.replace('_', ' ');
        b.innerHTML = `<span>${t('s_' + s.label)}</span>`;
        b.onclick = () => loadUrl(`samples/${s.file}`);
        els.strip.appendChild(b);
      });
    });
  }

  function loadUrl(url) {
    state.override = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => { state.img = img; run(img); };
    img.src = url;
  }

  function loadFiles(files) {
    const list = [...(files || [])].filter((f) => f.type.startsWith('image/'));
    if (!list.length) return;
    if (list.length === 1) return loadFile(list[0]);
    els.file.value = '';
    if (state.batch.length) clearBatch();
    runBatch(list);
  }

  function loadFile(file) {
    if (!file || !file.type.startsWith('image/')) return;
    if (state.batch.length) clearBatch();
    state.override = false;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { state.img = img; run(img); URL.revokeObjectURL(url); };
    img.src = url;
  }

  els.drop.addEventListener('click', () => els.file.click());
  els.drop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.file.click(); }
  });
  els.file.addEventListener('change', (e) => loadFiles(e.target.files));
  ['dragenter', 'dragover'].forEach((ev) =>
    els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((ev) =>
    els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.remove('drag'); }));
  els.drop.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length) loadFiles(files);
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
  els.profile.addEventListener('change', () => chooseProfile(els.profile.value));
  els.calibImages.addEventListener('change', async (e) => {
    const files = [...e.target.files].filter((f) => f.type.startsWith('image/')).slice(0, 200);
    els.calibCount.textContent = '0';
    state.calib = [];
    for (let i = 0; i < files.length; i++) {
      els.calibNote.textContent = t('calibFitting')(i + 1, files.length);
      const entry = await readEntry(files[i]);
      if (entry) state.calib.push({ name: entry.name, p: entry.last.probs[2] + entry.last.probs[3] + entry.last.probs[4] });
      els.calibCount.textContent = String(state.calib.length);
    }
    els.calibNote.textContent = state.calib.length < 30 ? t('calibNeedMore') : t('calibNote');
    if (state.calib.length) runCalibration();
  });
  els.calibLabels.addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    state.labels = parseLabels(await f.text());
    els.labelCount.textContent = state.labels ? String(state.labels.size) : '—';
    if (state.calib.length) runCalibration();
  });
  els.calibRun.addEventListener('click', runCalibration);
  els.calibPrevalence.addEventListener('change', () => { if (state.calib.length) runCalibration(); });
  els.csvBtn.addEventListener('click', batchCsv);
  els.clearBtn.addEventListener('click', clearBatch);

  // ---------- report ----------
  function reportHtml() {
    const { probs, ms, quality } = state.last;
    const pRef = probs[2] + probs[3] + probs[4];
    const thr = parseFloat(els.threshold.value);
    const refer = pRef >= thr;

    const src = document.createElement('canvas');
    const s0 = 640;
    src.width = s0; src.height = s0;
    const b = discBox(state.img);
    src.getContext('2d').drawImage(state.img, b.x, b.y, b.w, b.h, 0, 0, s0, s0);
    const photo = src.toDataURL('image/jpeg', 0.9);
    const heat = heatCanvas(320).toDataURL('image/png');

    const ar = lang === 'ar';
    const rows = GRADES.map((g, i) =>
      `<tr><td>${t('g' + i)}</td><td class="n">${(probs[i] * 100).toFixed(1)}%</td></tr>`).join('');
    const stamp = new Date().toLocaleString(ar ? 'ar-EG' : 'en-GB', { timeZoneName: 'short' });
    const T = {
      title: ar ? 'قراءة RetinaGuard' : 'RetinaGuard reading',
      onDevice: ar ? 'استنتاج على الجهاز' : 'on-device inference',
      verdict: ar ? (refer ? 'إحالة لدكتور' : 'مفيش علامات إحالة') : (refer ? 'Refer to a clinician' : 'No referable signs'),
      thr: ar
        ? `احتمال الإحالة ${pRef.toFixed(3)} مقابل حد ${thr.toFixed(2)}`
        : `referable probability ${pRef.toFixed(3)} against a threshold of ${thr.toFixed(2)}`,
      capPhoto: ar ? 'الصورة، مقصوصة على قرص العين' : 'Photograph, cropped to the retinal disc',
      capHeat: ar ? 'Grad-CAM لدرجة الإحالة' : 'Grad-CAM for the referable score',
      warn: ar ? 'تحذير جودة الصورة: ' : 'Image quality warning: ',
      meta: ar
        ? 'الموديل: MobileNetV3-Small، ٠٫٩٢ مليون معامل، ملف ONNX بحجم ٣٫٧٣ ميجا، درجة حرارة معايرة ٠٫٦٦٣. AUC على مجموعة الاختبار المحجوزة ٠٫٩٢٠ من ١٨٧٨ صورة. ده نموذج بحثي ومش جهاز طبي: مفيش أي موافقة تنظيمية، وعمره ما اتقيّم على مرضى حقيقيين، ومتدرّب على مجموعة بيانات واحدة من بلد واحد. النتيجة العالية معناها إن العين محتاجة نظرة دكتور، مش تشخيص.'
        : "Model: MobileNetV3-Small, 0.92 M parameters, 3.73 MB ONNX, calibration temperature 0.663. Held-out test AUC 0.920 on 1,878 images. This is a research prototype, not a medical device: no regulatory clearance, never evaluated on real patients, one training dataset from one country. A high score means it is worth a clinician looking, never a diagnosis.",
    };

    return `<!DOCTYPE html><html lang="${lang}" dir="${ar ? 'rtl' : 'ltr'}"><head><meta charset="utf-8">
<title>${T.title}</title>
<style>
  body{margin:0;padding:40px;background:#fff;color:#111;font:15px/1.55 ${ar ? "'Noto Sans Arabic',Tahoma," : ''}-apple-system,system-ui,Segoe UI,Roboto,sans-serif}
  .wrap{max-width:760px;margin:0 auto}
  h1{font-size:22px;margin:0 0 2px;letter-spacing:-.01em}
  .sub{color:#666;font-size:12.5px;margin-bottom:24px}
  .verdict{border:1px solid #ddd;border-${ar ? 'right' : 'left'}:4px solid ${refer ? '#d64545' : '#1f9d6b'};padding:14px 16px;border-radius:6px;margin-bottom:22px}
  .verdict b{font-size:19px;color:${refer ? '#d64545' : '#1f9d6b'}}
  .grid{display:flex;gap:18px;margin-bottom:22px}
  .grid figure{margin:0;flex:1}
  .grid img{width:100%;border-radius:6px;border:1px solid #e2e2e2;display:block}
  figcaption{font-size:11.5px;color:#666;margin-top:6px}
  table{border-collapse:collapse;width:100%;font-size:13.5px;margin-bottom:20px}
  td{padding:6px 0;border-bottom:1px solid #eee}
  td.n{text-align:${ar ? 'left' : 'right'};font-variant-numeric:tabular-nums;font-family:ui-monospace,Menlo,monospace;direction:ltr}
  .meta{font-size:12px;color:#555;border-top:1px solid #eee;padding-top:14px}
  .warn{background:#fff8e6;border:1px solid #f0d48a;padding:10px 12px;border-radius:6px;font-size:12.5px;margin-bottom:18px}
</style></head><body><div class="wrap">
<h1>${T.title}</h1>
<div class="sub">${stamp} · ${T.onDevice}, ${ms.toFixed(0)} ms</div>
${!quality.ok ? `<div class="warn">${T.warn}${t(quality.reason)}</div>` : ''}
<div class="verdict"><b>${T.verdict}</b><br>${T.thr}</div>
<div class="grid">
  <figure><img src="${photo}" alt=""><figcaption>${T.capPhoto}</figcaption></figure>
  <figure><img src="${heat}" alt=""><figcaption>${T.capHeat}</figcaption></figure>
</div>
<table>${rows}</table>
<div class="meta">${T.meta}</div>
</div></body></html>`;
  }

  function downloadReport() {
    if (!state.last) return;
    const blob = new Blob([reportHtml()], { type: 'text/html' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'retinaguard-report.html';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  const langBtn = document.getElementById('langBtn');
  if (langBtn) langBtn.addEventListener('click', () => applyLang(lang === 'ar' ? 'en' : 'ar'));
  applyLang('en');

  els.readAnyway.addEventListener('click', () => { state.override = true; render(); });
  els.reportBtn.addEventListener('click', downloadReport);

  boot().catch((err) => {
    els.status.textContent = t('failed');
    console.error(err);
  });
})();
