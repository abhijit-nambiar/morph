# Morph

Morph edits a whole album to match one or a few **reference edits**, consistently across every scene, and only touches **light, colour, tone, detail and noise** — it never crops, warps, moves, adds or removes anything.

You make the reference(s) one of two ways:

* **Your own edit** – spend your time on the one or few photos you like most (Lightroom, Capture One, anything) and hand Morph the exported JPEGs. Crops/straightening in your edit are fine; Morph registers it back onto the original.
* **Prompted** – describe the look in words, get several candidates from a generator (built-in local stand-in today; any image API drops in), pick one, then fine-tune global and per-region sliders (subject, background, sky, greenery, hair, face skin, body skin, eyes, lips, clothes) with a live preview.

Morph then reverse-engineers each reference into a deterministic recipe of Lightroom-style sliders, adapts it to every other photo's lighting, harmonizes within each scene and (more softly) across scenes, and exports full-resolution files with EXIF/ICC preserved.

Editing uses 32-bit floating-point sRGB. Embedded RGB profiles (including AdobeRGB, Display P3 and ProPhoto) are converted into that working space without reducing high-bit inputs to 8 bits. Exports convert back into the source profile; RAW exports use sRGB. Colours outside the sRGB gamut are clipped on import, so a wide-gamut output profile does not restore those colours. TIFF exports retain 16-bit precision within this working gamut.

## Showcase presentation

* **View online:** [open the slides in your browser](https://raw.githack.com/abhijit-nambiar/morph/main/docs/presentation/morph-showcase.html)
* **Offline:** download [`docs/presentation/morph-showcase.html`](docs/presentation/morph-showcase.html), a single self-contained file that opens in any browser.

Use the arrow keys to move between slides. Press `S` to open the speaker notes. The source files are in [`docs/presentation/`](docs/presentation/). After editing `index.html`, run `python3 docs/presentation/build_standalone.py` to rebuild the single-file version.

## Run Morph on your machine

Morph runs locally as a browser app: a React + Vite frontend (`studio-web/`) talking to the Python Morph engine on `127.0.0.1`. Your photos never leave your machine, and originals are never modified.

**You need:** Git, [Git LFS](https://git-lfs.com/), Python 3.10+, Node.js 18+ with npm, and a browser. A GPU is not required.

```bash
git clone https://github.com/abhijit-nambiar/morph.git
cd morph
git lfs install --local && git lfs pull        # example images are stored in Git LFS

python3 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -e '.[dev]'

cd studio-web
npm install
npm run dev
```

Open **http://127.0.0.1:5173**. `npm run dev` starts both servers: the Morph engine API on `127.0.0.1:8643` and Vite on `127.0.0.1:5173`, which proxies `/api` to the engine. Press **Ctrl+C** to stop both. Next time, just run `cd studio-web && npm run dev`.

On Windows, use `py -3 -m venv .venv` and `.venv\Scripts\pip.exe` for the install step; the dev script finds `.venv\Scripts\python.exe` automatically. To use a different Python, set `MORPH_PYTHON=/path/to/python`.

**In the studio:**

1. **open studio**, then choose an album folder or select photos. Nothing is typed as a path; files are uploaded into a project folder under `runs/react-studio/`.
2. **group:** Morph analyses the album and groups it into scenes.
3. **references:** for one or more scenes, upload your edited version of the suggested photo (or pick another). One reference is enough; skipped scenes use edits from other scenes.
4. **apply and review:** Morph fits your edits and applies them to the whole album. Compare original and edited, revise references and rerun.
5. **download:** a ZIP of full-resolution edited images, with EXIF and colour profiles preserved.

**view workflow** on the landing page shows a worked example made with real Morph outputs.

**First run and limits**

- The first analysis downloads model weights from Hugging Face (about 500 MB) and can take several minutes; later runs use the cache. Set `HF_TOKEN` to avoid unauthenticated rate limits.
- Everything runs on CPU. Fitting a reference takes around a minute or two on a laptop, and jobs run one at a time.
- Project folders under `runs/react-studio/` hold copies of your uploads and exports; delete them when you no longer need them.
- The API only accepts requests from loopback (`127.0.0.1`/`localhost`); it is not meant to be exposed on a network.

## Command line

The same engine is available from the terminal after the Python install above (activate it with `. .venv/bin/activate`). The original Python web UI is still available as `morph studio`.

```bash
morph init  proj  path/to/album             # analyse photos (regions, faces, embeddings) + group into scenes
morph suggest proj                          # which photos make the best references, and why
morph studio  proj [--dump CAMERA_DUMP]      # web UI: cull -> references (prompt/pick/region tweaks) -> apply & review
```

Or entirely from the command line:

```bash
morph reference proj DSC_0906-4.jpg --edit my_edits/DSC_0906-4.jpg       # your own edit as a reference
morph generate  proj DSC_1280-55.jpg --prompt "warm golden hour, soft glowing skin, slightly darker background"
morph pick      proj DSC_1280-55.jpg 0                                     # choose candidate 0
morph adjust    proj DSC_1280-55.jpg face_skin.texture=-0.3 background.saturation=-0.2 eyes.exposure=0.15
morph apply     proj --out edited/                                         # whole album -> edited/photos, recipes, review page

# one shot
morph edit path/to/album --look "airy, lifted shadows, clean skin" --out edited/
morph edit path/to/album --edit-dir my_edits/ --out edited/               # use whichever photos you edited
```

### From the camera: RAW files and auto-culling

Every command accepts camera RAW files next to (or instead of) JPEGs: Nikon `.NEF`/`.NRW` and every other format LibRaw reads (`.CR2/.CR3`, `.ARW`, `.RAF`, `.ORF`, `.RW2`, `.DNG`, …). RAWs are rendered with the camera's white balance, no auto-brightening (so a burst stays consistent), highlight blending and a gentle fixed film-like tone curve, matched against Nikon's own JPEG previews, so they start from a neutral, pleasing base instead of flat linear data. When a RAW and a JPEG share a stem (RAW+JPEG mode) the RAW is used. Exports keep full resolution and EXIF (camera, lens, exposure, capture time, GPS) and the colour profile (sRGB for RAW). Every source is exported as 8-bit JPEG for screens by default (quality 95, 4:4:4); `--format tif` writes 16-bit TIFFs for print, and `--format same` keeps each source's own format. `--max-mb N` picks the highest JPEG quality that keeps each file under N MB, never reducing resolution (if the limit is unreachable, the smallest file is written). Studio's Apply step has the same choices.

Dump a card into a folder and let Morph pick the keepers:

```bash
morph cull  card_dump/ --out album/                     # writes album/ (symlinks) + album/cull.json
morph cull  card_dump/ --dry-run -v                     # just report; nothing is written except the score cache
morph cull  card_dump/ --out album/ --focus-strictness 0.8 --burst-keep 2 --keep-closed-eyes --reject DSC_0042.NEF
morph edit  card_dump/ --cull --look "airy, clean skin" --out edited/   # cull -> analyse -> edit in one go
```

Per frame it measures **focus where it matters** (the eyes of the main faces, else the people, else the sharpest part of the frame, so shallow depth of field isn't punished) as an estimated blur radius in pixels at a 2560-px view, **motion blur** (blur that is much stronger in one direction), **exposure** of the subject in EV plus highlight clipping, **closed eyes**, and **bursts / near-duplicates** (capture time + appearance). Then it rejects clear failures and keeps the best frame(s) of each burst, with a human-readable reason for every decision. Scores are cached in `card_dump/.morph-cull/`, so changing thresholds re-decides instantly. Thresholds (`--focus-strictness 0..1`, `--max-motion`, `--exposure-tolerance`, `--max-clip`, `--burst-keep`, `--burst-similarity`, `--burst-gap`, …) map to `morph.cull.CullSettings`. `--no-people` skips the face/person models for a much faster, frame-only pass.

From Python (this is what Studio uses):

```python
from morph.cull import score_folder, decide, build_album, CullSettings
scores = score_folder("card_dump", progress=lambda i, n, name: ...)   # list[FrameScore], cached
decisions = decide(scores, CullSettings(focus_strictness=0.7),       # list[Decision]: keep, override, reasons, flags,
                   overrides={"DSC_0042.NEF": True})                 #   burst_id/rank/size, focus/exposure/stability/quality 0..1
build_album(decisions, "album", mode="link")                         # symlinks (or "copy") the kept frames
CullSettings.schema()   # [{key, label, type, min, max, step, default, help}] to build a settings UI
```

`scripts/make_cull_benchmark.py` builds a labelled dump from a folder of good photos (adds defocused, background-focused, shaken, badly exposed and near-duplicate frames, with capture times) and reports precision/recall. On the 88 originals here (182 frames, `python scripts/make_cull_benchmark.py Morph/originals runs/cull-bench`), default settings:

| | precision | recall |
|---|---|---|
| reject (should go) | 0.90 | 0.97 |
| keep (should stay) | 0.96 | 0.89 |

Every defocused, background-focused, shaken, under- and over-exposed frame is rejected (50/50) and every mildly imperfect one (dark, bright, noisy, slightly soft) except one is kept. Nearly all remaining misses are real consecutive frames of the album (1–4 s apart, same pose) that the photographer kept but the culler treats as one burst and keeps the best of; raise `--burst-keep` or `--burst-similarity` for albums like that. Scoring takes about 2 s per frame on an 8-core CPU with the people models. `--no-people` scores about 0.25 s per frame but cannot tell a background-focused frame from a sharp one as well (reject 0.85 / 0.93, keep 0.91 / 0.83).

`--generator` accepts `local`, `openai` (uses `OPENAI_API_KEY`, sends the original + prompt), any `https://…` endpoint that takes `{"image": b64png, "prompt", "n"}` and returns `{"images": [b64png…]}`, or `files:DIR` for candidates you made elsewhere.

Candidates from external generators (and uploaded hand edits) are re-segmented so the distortion guard can compare regions and face counts against the original; the built-in `local` generator only renders slider recipes, so it skips that step. Set `MORPH_THREADS=N` to cap CPU threads when several morph jobs share a machine.

## How it works

| Stage | Module | What it does |
|---|---|---|
| Analyse | `album.py`, `segment.py` | Working-res copy; soft masks for subject, background, sky, greenery, hair, face skin, body skin, eyes, lips, clothes (SegFormer human + face parsing + ADE scene parsing, edge-snapped with a guided filter); DINOv2 embeddings of the whole frame and of the background only; per-region Lab statistics, sharpness, clipping. Cached by file hash. |
| Scenes | `scenes.py` | Agglomerative clustering on background embedding + colour + capture time. |
| Suggest | `scenes.py` | Greedy coverage (facility location) over setting/lighting similarity, weighted by reference quality (sharp subject, faces, no clipping). |
| Generate | `generate.py`, `look.py` | Pluggable generators. The local one parses photographic vocabulary with region targeting and intensity modifiers ("slightly darker background", "very soft skin", "no grain") and renders variations on top of an auto-tone baseline. |
| Guard | `guard.py` | Every candidate is registered to the original (SIFT homography / ECC), then checked for edge overlap, local structure correlation, region-mask IoU and face count. Verdict: pass / repairable (changed pixels are excluded from fitting) / reject. |
| Fit | `fit.py`, `render.py` | A differentiable PyTorch renderer of global + per-region sliders (exposure, contrast, highlights, shadows, whites, blacks, WB, vibrance/saturation, HSL ×8, colour grading, curves, clarity, texture, dehaze, noise reduction, sharpening, grain, vignette); Adam fits it to the target in Lab, confidence-weighted and region-balanced. |
| Propagate | `propagate.py` | Blends reference recipes by similarity; predicts where each region should land (reference result + damped share of this photo's difference); harmonizes those targets within a scene and across scenes; solves a small per-photo correction so rendered region statistics hit them. |
| Export | `export.py` | Full-res render with guided-upsampled masks, EXIF/ICC/XMP kept, geometry + edge check on every file, per-photo recipe JSON, before/after review page. |

With sparse references, a substantially brighter scene with a different backdrop keeps more of its
own brightness instead of being normalized toward a darker setting. This protection requires both
bright highlights and a mean lightness beyond the reference's original distribution; backlit
portraits still receive lighting correction. The reference recipe always carries over, and each
output recipe records `adaptation_confidence` for the extra statistical correction. A reference in
the same scene retains full adaptation. Eyes and lips retain the face parser's soft detail through
analysis and full-resolution export; broader regions continue to use edge-aware mask refinement.

Benchmark against a hand-edited album (use K of your edits as references, predict the rest):

```bash
morph evaluate Morph/originals Morph/edits --out runs/eval -k 3
```

On the bundled 88-photo album (mean CIEDE2000 to the hand edit on held-out photos; lower is better):

| references | untouched original | copy nearest reference's recipe | morph |
|---|---|---|---|
| 3 | 8.72 | 5.93 | **5.23** |
| 6 | 8.73 | 4.72 | **4.55** |

## Research archive

Everything below documents the earlier research prototype and static showcase, kept for reference. To use Morph on your own photos, see [Run Morph on your machine](#run-morph-on-your-machine).

Morph learns a look from one edited reference photo, corrects small lighting/settings differences, and reuses the saved look across a scene. The showcase contains 88 photos, 14 reviewed lighting groups and three styles, with an eight-stage interactive pipeline walkthrough.

## Archived static showcase

The saved website is static HTML, CSS, JavaScript and images. Serving it requires **Git, Git LFS, Python 3 and a browser**. Python 3.11 is recommended. You do not need Node.js, npm, API keys, a GPU or the image-processing dependencies to view it.

Install [Git LFS](https://git-lfs.com/) before cloning. On macOS with Homebrew, use `brew install git-lfs`; on Ubuntu/Debian, use `sudo apt install git-lfs`. Then:

```bash
git clone https://github.com/abhijit-nambiar/morph.git
cd morph
git lfs install --local
git lfs pull
python3 -m http.server 8765 --bind 127.0.0.1 --directory outputs/morph-showcase
```

Open **[the pipeline walkthrough](http://127.0.0.1:8765/#process)** or [the cover](http://127.0.0.1:8765/). Keep the terminal running while presenting; press **Ctrl+C** to stop the server. The server serves only the showcase folder on your own machine. Once the clone and LFS downloads finish, the saved showcase works offline.

On Windows, install Git LFS and Python 3, run the same Git commands, then use:

```powershell
py -3 -m http.server 8765 --bind 127.0.0.1 --directory outputs/morph-showcase
```

Run these commands from the **repository root**, the folder containing this README. The showcase output folder is approximately **3 GB**; allow additional space for the dataset, historical outputs and Git LFS objects.

### What must be present

Keep the entire [showcase folder](./outputs/morph-showcase/) together. It contains:

- `index.html` and `showcase-data.json`: the page and its saved data. The page embeds its data and does not run the image pipeline in the browser.
- `assets/`: preview images for comparisons, the walkthrough and gallery.
- `models/`, `varied-album/` and `final-albums/`: linked fitting evidence, simulated inputs and full-resolution exports.
- `local-experiment/`: the separately labeled person-aware example.
- The JSON reports and Markdown notes linked from the page.

Website links are relative to `outputs/morph-showcase/`. File references in the saved current showcase and attached person-experiment reports are relative to the **repository root**. Keep the repository structure intact; no particular username or checkout location is required. Original images are in [Morph/originals](./Morph/originals/), with 88 corresponding human edits in [Morph/edits](./Morph/edits/).

**Before cloning elsewhere:** the latest README, [implementation](./outputs/morph-starter/) and complete showcase folder must be committed and pushed to the branch you clone. Uncommitted local files are not included in a clone. The repository's `.gitattributes` uses Git LFS for images, so their LFS objects must also be uploaded.

### Presenting

Start with **Pipeline walkthrough**, choose a scene/photo/style, and follow **Group → Style → Fit → Vary → Normalize → Replay → Album → Verify**. Each step shows saved inputs, outputs and evidence. Use the step tabs or Previous/Next; arrow keys, Home and End navigate a focused step tab.

**Present** enables chapter navigation with left/right arrows; Escape exits. The album gallery supports scene filtering and a five-stage photo inspector. See [presenter notes](./outputs/morph-showcase/PRESENTER-NOTES.md) for a five-to-seven-minute walkthrough.

The three 88-photo styled albums use **global tone/color and per-photo normalization**. Face-region and person-mask lighting are separate experiments, illustrated in the local-light chapter; they are not applied to those albums.

### Troubleshooting

- **Missing `index.html`:** confirm you are at the repo root and have the branch containing `outputs/morph-showcase/`. Running a server cannot recover outputs that were never committed/pushed.
- **Images are missing or tiny text files:** run `git lfs pull`. An LFS pointer starts with `version https://git-lfs.github.com/spec/v1`; the actual image content must be downloaded. Resolve any reported Git/LFS authentication error before continuing.
- **Port already in use:** replace `8765` with `8766` in the server command and browser URL.
- **`python3` is not found:** install Python 3, or use `python`/`py -3` if that is the Python 3 command on your system.
- **Old page after updating the repo:** reload the browser. If serving from another working directory, use the correct path to `outputs/morph-showcase` in `--directory`.

## Optional: regenerate the showcase

Serving the saved website does not require regeneration. To rerun fitting, simulated variation, normalization, exports and evaluation, install the processing dependencies into a virtual environment. Run from the repo root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r outputs/morph-starter/requirements-normalization.txt
.venv/bin/python outputs/morph-starter/showcase_workflow.py Morph/originals \
  --scenes outputs/morph-starter/showcase-scenes.json \
  --styles outputs/morph-starter/showcase-styles.json \
  --seed 20261030 --jobs 1 --out outputs/morph-showcase-reproduction
python3 -m http.server 8766 --bind 127.0.0.1 --directory outputs/morph-showcase-reproduction
```

On Windows, use `py -3 -m venv .venv` and `.venv\Scripts\python.exe` for the processing commands; join the continued command onto one line in PowerShell.

Choose a **new output directory** for each run. Full-resolution processing can take several minutes and needs additional disk space. The workflow selects the renderer using validation; it stops for inspection if cubic is not selected. Increase `--jobs` to `2` or `3` if memory permits. The source originals and human edits are preserved.

To include the same historical person-mask example, append `--person-experiment outputs/morph-resumed` to the workflow command. This copies an existing mask/result; generating new person masks separately requires macOS Vision and Swift command-line tools. The default reproduction explains the local-light branch without attaching its historical images.

To check a downloaded showcase's preview images and file links after installing the dependencies:

```bash
.venv/bin/python outputs/morph-starter/verify_showcase_artifact.py outputs/morph-showcase \
  --out showcase-local-verification.json
```

The verification output must be a new file. To run the portable end-to-end workflow tests:

```bash
.venv/bin/python -m unittest discover -s outputs/morph-starter -p 'test_style_workflow.py'
```

The full implementation and additional research commands are documented in [the starter README](./outputs/morph-starter/README.md). The saved site was also checked from a relocated repository copy: all 1,334 linked website files resolved and all 306 full-resolution exports verified. See [the portability report](./outputs/morph-showcase/portability-verification.json).

## Results and research history

The [results report](./outputs/morph-showcase/RESULTS.md) records measurements, verification and limitations. This is a controlled demonstration on one reviewed album using synthetic settings variations and agent-authored style targets. It measures restoration against a reference-calibrated clean baseline. It does not establish human-edit quality or unseen-album performance. Across-scene intent depends on intended references and a shared style recipe.

- [Current showcase notes](./outputs/morph-showcase/README.md): output layout and interpretation.
- [Person-light experiment](./outputs/morph-resumed/): the separate 13-photo, two-scene experiment and mask reviews.
- [Code-only ZIP](./outputs/morph-starter.zip): reusable implementation, without the showcase images.
- [Earlier reconstruction](./outputs/morph-reconstruction/) and [research presenter notes](./outputs/morph-research-presenter-notes.md): historical research. Archived logs/reports may retain paths from their original machines; they are not dependencies of the current site.
- [Session 27](./27/) and [session 28](./28/): historical agent/approval logs.

Next research priorities are aligned evaluation of the 88 supplied human edits, additional albums with photographer review, reliable grouping/reference selection, and local illumination/subject-mask validation. No CI or deployment is configured for this local showcase.
