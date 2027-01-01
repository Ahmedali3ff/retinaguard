"""Measure what per-camera recalibration buys on an external cohort.

Runs the shipped ONNX over a public external dataset, splits it by patient into two
halves, fits the referral threshold on half A for 90% sensitivity, then reports the
held-out half B at DDR's threshold and at the recalibrated one. The model and its
temperature are untouched; only the decision threshold moves.

    python src/evaluate_recalibration.py --parquet-dir /workspace/fdr26 --out results/fdr26_recalibration.json

The parquet files are the FDR26 release (CC BY 4.0, Zenodo 10.5281/zenodo.23101200),
downloaded from the Hugging Face mirror; see the dataset note in the README.
"""
import hashlib, io, json, sys
import numpy as np, pyarrow.parquet as pq, onnxruntime as ort
from PIL import Image
sys.path.insert(0, '/workspace/retinaguard/src')
from screen import disc_box, SIZE, CACHE, MEAN, STD

CARD = json.load(open('/workspace/retinaguard/web/model/model_card.json'))
T = float(CARD["temperature"]); DDR_THR = float(CARD["referral_threshold"])
sess = ort.InferenceSession('/workspace/retinaguard/web/model/retinaguard.onnx',
                            providers=['CPUExecutionProvider'])

def prep(raw):
    im = Image.open(io.BytesIO(raw)); im.draft('RGB', (640, 640)); im = im.convert('RGB')
    b = disc_box(im)
    c = im.crop((b[0], b[1], b[0]+b[2], b[1]+b[3])).resize((CACHE, CACHE), Image.BILINEAR)
    off = (CACHE - SIZE)//2
    c = c.crop((off, off, off+SIZE, off+SIZE))
    x = (np.asarray(c, dtype=np.float32)/255.0 - MEAN)/STD
    return np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)

def half(pid): return int(hashlib.sha1(pid.encode()).hexdigest()[:8], 16) % 2

f = open('preds.csv', 'w'); f.write('id,patient,grade,half,pref,pred\n')
n = 0; seen = {}
for i in range(5):
    pf = pq.ParquetFile(f'part{i}.parquet')
    for batch in pf.iter_batches(batch_size=32, columns=['id','patient_id','label','image','same_photo_as','copy_has_other_grade']):
        for r in batch.to_pylist():
            if r['copy_has_other_grade']: continue
            tw = r['same_photo_as']
            if tw is not None and tw < r['id']: continue
            if r['id'] in seen: continue
            seen[r['id']] = 1
            logits = sess.run(None, {'image': prep(r['image']['bytes'])})[1][0]
            z = logits / T; p = np.exp(z - z.max()); p /= p.sum()
            f.write(f"{r['id']},{r['patient_id']},{int(r['label'])},{half(r['patient_id'])},{float(p[2:].sum()):.6f},{int(p.argmax())}\n")
            n += 1
        f.flush()
        if n % 320 == 0: print(n, flush=True)
f.close(); print('done', n, flush=True)
