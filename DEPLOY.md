# Shipping it

Everything here is committed locally and ready to push. Nothing has been pushed or deployed.

## 1. Repository

Suggested name: **retinaguard** under `Ahmedali3ff`.

```bash
cd /workspace/retinaguard
git remote add origin git@github.com:Ahmedali3ff/retinaguard.git
git branch -M main
git push -u origin main
```

Size: about 25 MB tracked, largest file 11 MB (`web/vendor/ort-wasm-simd-threaded.wasm`,
the ONNX Runtime WASM binary, bundled so the demo works with no network). Well under
GitHub's limits. If the WASM binary is unwanted in git, delete `web/vendor/` and load
onnxruntime-web from a CDN instead, at the cost of needing internet for the demo.

Two commits, both with a real message. No dataset images are committed except the four
demonstration photographs in `web/samples/`, which are covered by DDR's CC BY-NC-SA licence
and credited in the README.

## 2. Demo

The site in `web/` is fully static: no build step, no framework, no server-side code.

Vercel: import the repo, set **Root Directory** to `web`, Framework Preset **Other**, Build
Command empty, Output Directory `web`. Or from the CLI:

```bash
cd /workspace/retinaguard/web && vercel --prod
```

Anything that serves static files works the same way (GitHub Pages, Netlify, Cloudflare
Pages). Total payload on first load: 3.7 MB model + 11 MB WASM + 0.4 MB JS + 0.1 MB samples,
then cached.

It needs no API keys, no environment variables and no account beyond the host. All inference
is in the browser.

## 3. After deploying

Open the URL, click the "proliferative" sample, and check that:

- the model pill reads "model ready" within a few seconds;
- the verdict says "Refer to a clinician" with referable probability 1.00;
- the heat map appears in Overlay mode;
- the reading takes well under a second.

If the model pill stays on "loading model", the ONNX or the WASM is not being served from
`web/model/` and `web/vendor/`; check that the deploy included both directories.

## 4. Before the fair

- Read `docs/SCIENCE_FAIR_SCRIPT_AR.md` once out loud. It is written in short sentences with
  numbers spelled out.
- The English summary for the written submission is `docs/SCIENCE_FAIR_SUMMARY_EN.md`.
- If a judge asks about the moderate sample in the demo strip: the model grades it
  proliferative while the label says moderate. That is the per-grade weakness described in
  the README (moderate-grade sensitivity 0.62), and the referral decision is still correct.
  Say that plainly rather than hiding the sample.
