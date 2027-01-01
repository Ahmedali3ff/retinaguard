# Shipping it

The repository is public and the demo is deployed. This file records how, so it can be
repeated or moved to another host.

## 1. Repository

**https://github.com/Ahmedali3ff/retinaguard** (public, default branch `main`).

To push a change from a clone:

```bash
git clone https://github.com/Ahmedali3ff/retinaguard.git
cd retinaguard
git add -A && git commit -m "..."
git push origin main        # HTTPS, no SSH key needed
```

Size: about 20 MB tracked, largest file 11 MB (`web/vendor/ort-wasm-simd-threaded.wasm`,
the ONNX Runtime WASM binary, bundled so the demo works with no network). Well under
GitHub's limits. If the WASM binary is unwanted in git, delete `web/vendor/` and load
onnxruntime-web from a CDN instead, at the cost of needing internet for the demo.

No dataset images are committed except the four demonstration photographs in `web/samples/`,
which are covered by DDR's CC BY-NC-SA licence and credited in the README.

## 2. Demo

**https://retinaguard-web.vercel.app**

The site in `web/` is fully static: no build step, no framework, no server-side code. On
Vercel it is the project `retinaguard-web`, imported from the GitHub repository with:

- Root Directory: `web`
- Framework Preset: Other
- Build Command: empty
- Output Directory: empty
- Environment Variables: none

Every push to `main` redeploys it. To deploy the same folder somewhere else, anything that
serves static files works: GitHub Pages, Netlify, Cloudflare Pages, or locally with
`cd web && python3 -m http.server 8000`.

Total payload on first load: 3.7 MB model + 11 MB WASM + 0.4 MB JS + 0.1 MB samples, then
cached. It needs no API keys and no account beyond the host. All inference is in the browser.

## 3. After deploying

Open the URL, click the "proliferative" sample, and check that:

- the model pill reads "model ready" within a few seconds;
- the verdict says "Refer to a clinician" with referable probability 1.000;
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
