# Decision log

[README](../README.md) · [Phase 1](phase1.md) · [Phase 2](phase2.md) · [Phase 3](phase3.md) · [Phase 4](phase4.md) · [GeoTIFF input](geotiff.md) · [NAIP demo](demo/README.md) · [NAIP diagnosis](naip-diagnosis.md)

These are the decisions that shaped the results, in the order they came up. Each entry gives what happened,
the options, what was chosen and why, and how it was checked. Numbers link to the page where they were measured.

## Project rules (set before Phase 1, kept throughout)

### 1. Evaluation protocol: choose on val, score test once
- **What happened:** LEVIR-CD has an official 445 / 64 / 128 train / val / test split. Any setting chosen while
  looking at test results would make the test score optimistic.
- **Options:** pick checkpoints, thresholds and settings on test (common in papers); cross-validate; or use val
  for every choice and score test once per final setting.
- **Chosen:** val for every choice; test scored once per final setting. This covers the checkpoint, the decision
  threshold (re-selected for every exported and quantized variant), the polygon cleanup and the service's
  default model. The fixed seed is 42.
- **Checked:** every results table states what was chosen on val. The few test numbers from settings that were
  later replaced are labelled as such:
  - [Phase 1 results](phase1.md#results-phase-1);
  - [the INT8 thresholds](phase3.md#int8-quantization);
  - [the polygon selection](phase4.md#building-outlines-mask--geojson).

### 2. Weights, data and licences
- **What happened:**
  - LEVIR-CD may only be used for academic, non-commercial purposes.
  - The MiT-b0 encoder weights for SegFormer are under NVIDIA's non-commercial licence, which extends to models
    fine-tuned from them.
- **Options:** publish trained weights with a licence note; publish only the U-Net (no NVIDIA weights in it);
  publish nothing but code.
- **Chosen:** publish code only, under MIT, and state that MIT covers the code only.
  - No weights anywhere: pretrained, trained, ONNX or INT8. Not in the repository, releases or Hugging Face.
  - The Docker image contains no model; it is mounted at run time.
  - No image is pushed to a registry.
  - The README ships no LEVIR-CD sample images, because the terms don't clearly allow them.
  - Using the NVIDIA weights at all was a separate, explicit approval in Phase 2.
- **Checked:** before every push, a tracked-files check prints any model, archive, log or data file (it has
  printed nothing on every push). CI's container smoke test uses a random-weight model.
  See [Data and license](data-and-license.md).

### 3. Phase gates, costs and the shared machine
- **What happened:** the work runs on a personal Mac that other projects also use.
- **Chosen:**
  - Each phase stops for review.
  - Anything that costs money or installs system-wide needs approval first. No cloud was used.
  - Tools are pinned, sha256-checked binaries in a gitignored `tools/`, and Python packages live only in the
    project's `.venv`.
  - Timing runs only on AC power: the benchmark and load-test scripts refuse to run otherwise, and record
    `pmset` and the background CPU load.
- **Checked:** [the speed method](phase3.md#speed-and-size) and
  [the load-test environment](phase4.md#rolling-update-and-load-test).

## Phase 1: U-Net baseline

### 4. The BatchNorm bug found by an overfitting check
- **What happened:** before the 3-hour run, the model was trained on 16 fixed tiles. The loss reached 0.012,
  yet eval-mode F1 on the same tiles was only 0.580.
- **Options:** start the long run anyway (the training loss looked fine); lower the learning rate; or find out
  why train mode and eval mode disagree.
- **Chosen:** find out. The shared encoder ran the two dates in separate calls, so in training BatchNorm
  normalised each date with its own batch statistics, while in eval it used shared running statistics. Running
  both dates through the encoder as one batch fixed it: eval F1 rose to 0.950 on the same tiles.
- **Checked:** the bug can be re-created with `--separate-dates`, and a unit test checks that train and eval
  agree. See [the sanity check](phase1.md#sanity-check-overfitting-a-few-batches).

### 5. Thresholds from one validation pass
- **Options:** fixed 0.5; a coarse threshold sweep; or exact metrics for every threshold from probability
  histograms.
- **Chosen:** histograms of changed and unchanged pixels over val give exact metrics at every threshold from
  0.05 to 0.95 in one pass. The F1-maximising value is saved in `threshold.json`, and every consumer reads it from
  there: evaluation, C++, the service and the CLI. It is never hard-coded.
- **Checked:** val F1 0.8720 at 0.45 vs 0.8718 at 0.50. The C++ program and the service match the Python counts
  exactly ([C++ parity](phase3.md#c-program)).

## Phase 2: SegFormer

### 6. SegFormer collapsed from scratch: the cause, then the pretrained encoder
- **What happened:** SegFormer trained from scratch with the U-Net's settings predicted no change by epoch 2
  (val F1 0.000).
- **Options:**
  - tune the learning rate until it trains;
  - change the loss or sampling;
  - find the cause first, then decide.
- **Chosen:** find the cause, in three steps, all on val or train data:
  1. Learning-rate probes: three rates collapsed or failed the same way, so the rate was probably not the cause.
  2. Overfit checks with each training setting added in turn: none explained a collapse. SegFormer can fit 16
     tiles.
  3. A scale ladder (16 → 128 → 1,024 crops): from scratch it memorises the training crops (train F1 0.78–0.94)
     but reaches val F1 0.004–0.132. With the ImageNet encoder, val F1 is 0.801 on the same budget.

  The cause is generalisation from scratch on about 445 images. So the encoder starts from ImageNet MiT-b0
  weights, after a separate licence approval. Their sha256 is checked before loading.
- **Checked:** [the probe, overfit and scale-ladder tables](phase2.md#why-the-segformer-learning-rate-differs-and-why-the-encoder-is-pretrained).
  The from-scratch rows are kept as the ablation.

### 7. Learning rates, stated as untuned
- **Chosen:** SegFormer at 1e-4. It tied with 6e-5 on a 3-epoch probe (val F1 0.594 vs 0.591) and was picked
  for higher val precision; the difference is within noise. The U-Net's 1e-3 was never tuned. Both facts are
  stated next to the results, because the comparison is not like-for-like.
- **Also found:** with AdamW in float32, weight decay 1e-4 is a no-op below lr ≈ 2.985e-4. So it is inactive for
  SegFormer and active for 63% of the U-Net's steps ([Phase 2](phase2.md#results-phase-2-transformer-vs-u-net)).

### 8. Comparing models with a paired bootstrap, not a single number
- **What happened:** the U-Net's test F1 was 0.0086 higher than SegFormer's.
- **Options:** report the difference as is; or put an interval on it.
- **Chosen:** a paired bootstrap over the 128 test images (10,000 resamples, seed 42, pooled F1 per resample).
  Mean difference 0.0086, 95% interval [0.0036, 0.0133]. It is stated that the interval covers test-image
  variation only, because each model was trained once.
- **Checked:** [Phase 2 results](phase2.md#results-phase-2-transformer-vs-u-net).

## Phase 3: export, INT8, C++, speed

### 9. Fixed tiles, dynamic batch; static INT8 calibrated on train
- **Chosen:**
  - ONNX with a fixed 256 × 256 tile (as validated) and a dynamic batch.
  - Static INT8 calibrated on 256 **train** tiles only.
  - Each quantized variant gets its own threshold, re-selected on val.
  - The README shows all six variants and names no winner by test F1. SegFormer static INT8's threshold moved to
    0.27, and that is stated.
- **Checked:** [ONNX parity and the six-variant table](phase3.md#int8-quantization). The C++ masks equal the
  Python masks on all 128 test pairs for all six models ([C++ parity](phase3.md#c-program)).

## Phase 4: polygons, service, deployment

### 10. Polygon cleanup selection rule (changed twice on val, before test)
- **What happened:** the first two rules picked bad settings for reasons unrelated to quality.
  - Rule 1, "highest building F1 rounded to 3 decimals, then fewer vertices": barely simplified (74 vertices),
    decided by where the rounding fell.
  - Rule 2, "fewest vertices within 0.005 of the best building F1": picked a setting at the grid edge that cost
    0.0061 val pixel F1.
- **Chosen:** the fewest vertices among settings within 0.005 of the best val building F1 **and** within 0.005 of
  the raw mask's val pixel F1. The grid was widened so the choice is not at an edge. Both replaced rules and their
  picks are recorded in `params.json`. Test was scored once, after the final rule.
- **Checked:** [the polygon table](phase4.md#building-outlines-mask--geojson): test building F1 0.695 → 0.776
  for −0.0044 pixel F1, median 94 → 11 vertices.

### 11. The service's default model
- **Chosen:** U-Net INT8 static, by val F1 (0.8721, the highest of the six variants) and file size (2.08 MB, the
  smallest). Not by test.
- **Checked:** the containerised service's masks equal the C++ masks on all 128 test pairs: 0 of 134,217,728
  pixels differ ([Docker](phase4.md#docker)).

### 12. Bounded inference per pod; one connection per request in the load test
- **What happened:**
  - With uvicorn running several inferences at once, pods used 1.3–1.5 GiB, close to their limit.
  - With keep-alive connections, kube-proxy (which balances connections, not requests) left one pod idle.
- **Chosen:**
  - One inference at a time per pod (`BCD_MAX_CONCURRENT=1`) and `MALLOC_ARENA_MAX=2`. That is about 0.5 GiB at
    similar throughput.
  - The load test opens a new connection per request.
  - The autoscaler was shown working (2 → 3 replicas) and then removed, so measurements run at a fixed 2 replicas.
- **Checked:** [rolling update and load test](phase4.md#rolling-update-and-load-test): 0 of 143 requests failed
  over 3 restarts. Throughput levels at 2.4 pairs/s, limited by the VM's 4 vCPUs.

### 13. A separate Colima profile for Kubernetes
- **What happened:** the default Colima VM is shared with about 10 containers from other projects.
- **Options:** resize or restart the default VM; run kind inside it; or use a separate VM.
- **Chosen:**
  - A separate profile, `bcd` (4 CPUs, 8 GiB, 30 GB), addressed only through `DOCKER_CONTEXT=colima-bcd` and a
    project kubeconfig.
  - `--activate=false` was added because `colima start` otherwise switches the global Docker context.
  - The global context and `~/.kube/config` were never changed.
  - After Phase 4, the profile was stopped but not deleted, and only this project's image was removed from the
    shared VM.
- **Checked:** the VM size is recorded with the load-test results and named as the limit
  ([Kubernetes](phase4.md#kubernetes-kind-local-only)).

## Real imagery

### 14. GeoTIFF input: strict checks, no silent reprojection
- **Chosen:**
  - A pair must share CRS, size and pixel grid (within 1/1000 px), and be RGB uint8. Otherwise it is a clear
    error, never an automatic reprojection.
  - Sides are reflect-padded to multiples of 256 and read in blocks.
  - Areas come from the source CRS if it is projected, else from UTM. Mercator also uses UTM, because its scale
    grows with latitude.
- **Checked:** the masks equal the C++ masks on all 128 test pairs with 1024 and 256 px blocks. On synthetic
  squares, the corners are within 1e-6° and the areas within 1%
  ([GeoTIFF input](geotiff.md#checks-on-real-runs)).

### 15. NAIP as the real-imagery source
- **Options:**
  - AWS NAIP buckets: requester-pays, ruled out.
  - USGS EarthExplorer: needs an account.
  - The Microsoft Planetary Computer STAC API: free, anonymous, public-domain imagery.
- **Chosen:** Planetary Computer. Three Texas areas picked by eye for visible new construction, with item ids and
  dates recorded. Both years were resampled to one 0.5 m grid (bilinear).
- **Checked:** [the NAIP demo](demo/README.md): item ids, dates and the exact grid are in each `source.json`.

### 16. The NAIP finding: report it, diagnose it, don't tune or retrain yet
- **What happened:** the default U-Net found 0 / 5 / 0 polygons where hundreds of houses were built. SegFormer
  found most of them.
- **Options:**
  - switch the default model;
  - add preprocessing until the demo looks good;
  - report the failure and diagnose it first.
- **Chosen:**
  - Report it as the main finding, with both models labelled and no tuning on the demo areas.
  - Diagnose without retraining:
    - input statistics;
    - histogram matching;
    - three resampling methods;
    - logits and encoder feature differences;
    - LEVIR-CD **val** degraded to NAIP's contrast and blur.
- **Checked:** [NAIP diagnosis](naip-diagnosis.md).
  - On labelled val, NAIP-like contrast plus blur drops the U-Net's F1 from 0.872 to 0.006 (recall 0.003).
  - On NAIP, histogram matching (0/5/0 → 170/32/97 polygons) and native-resolution input (99/9/37) partly
    restore detections.
  - Season, content and the remaining misses are not ruled out.
  - Whether to retrain, and how, is left open for review.

### 17. A real-world check with OpenStreetMap
- **What happened:** the NAIP areas have no labels.
  - The ohsome API's v1 is retired, and v2 needs an API key.
  - The Overpass API is keyless and serves historical snapshots.
- **Chosen:** Overpass, counting OSM buildings at the two NAIP dates. Before proposing any metric, the counts
  were checked to see whether coverage is good enough. OSM edit dates are not construction dates.
- **Checked:** [OSM check](osm-check.md). At the 2022 NAIP dates, OSM had 11, 0 and 23 new buildings in the
  three areas, against hundreds visible. Today it has 783, 142 and 676 more. That is too thin to measure at the
  image dates, so no protocol was proposed. Using today's OSM, with its post-2022 buildings, is left as an open
  option for review.

### 18. Fixing the NAIP failure: an opt-in option, a labelled benchmark, one retrain
- **What happened:** the diagnosis (16) found two causes, colour/contrast and blur. Today's OSM can give a
  precision proxy, but no recall (17).
- **Options:**
  - make histogram matching the default;
  - retrain with augmentation;
  - switch the default to SegFormer;
  - search over augmentations on NAIP.
- **Chosen:**
  - `--match-histogram` as an inference option. It becomes the default only if it changes clean LEVIR-CD val F1
    by less than 0.002.
  - Degraded copies of LEVIR-CD val and test (colour, blur σ = 1.5, both), fixed from NAIP statistics before any
    training.
  - **One** U-Net retrain with photometric and blur augmentation, with ranges set to cover NAIP. The ranges and
    the checkpoint and threshold rules (mean F1 over clean plus the three degraded val sets) were committed
    before the run (`77d87b3`).
  - No search, and nothing tuned on NAIP or on test.
- **Checked:** [robustness](robustness.md).
  - **Histogram matching** changed clean val F1 by −0.0667, so it stays opt-in.
  - **Test F1, both degradations:** Phase 1 U-Net 0.0083, SegFormer 0.5875, robust U-Net 0.7862. The robust
    U-Net loses 0.023 clean F1 (0.8660 → 0.8426).
  - **On NAIP,** the robust U-Net finds 332, 66 and 416 polygons, against 0, 5 and 0 for the Phase 1 U-Net.
    0.5–6.1% of them touch no current OSM building.
  - **Kept as it was:** the Phase 1 U-Net stays in the results table. The default model was not changed.

### 19. A small labelled check on new NAIP areas
- **What happened:** the demo areas have no labels, and OSM can give a precision proxy only (17, 18).
- **Options:**
  - label the demo areas;
  - label new areas;
  - label outlines;
  - label points.
- **Chosen:**
  - **New areas** (Celina and Iowa Colony, TX), so the boxes are untouched by anything already looked at with
    model output.
  - **Four 250 m boxes**, drawn by seed 42 among the high-change half of a 4 × 4 grid.
  - **Point labels,** one per new building, plus unsure points. Points are fast for one labeller and enough
    for found/false counts. Outline quality is not measured.
  - The protocol, the boxes and the scoring code were committed before labelling, and no model was run on the
    areas. No bootstrap with n = 4 boxes.
- **Checked:** [protocol](naip-labels/protocol.md). Results are pending the labels.

### 20. A public map page
- **What happened:** the README images are static. A swipe shows what the models found better than a strip of
  panels does.
- **Options:**
  - Leaflet or MapLibre;
  - a CDN or vendored files;
  - with or without an OSM basemap.
- **Chosen:**
  - **Leaflet 1.9.4,** vendored with sha512 checks. A 1 km image overlay needs no vector-tile engine.
  - **NAIP crops reprojected to Web Mercator** as the only base layer.
  - **No OSM tiles,** so the tile usage policy does not come into it.
  - A static `site/`, deployed by a Pages workflow.
- **Checked:** [map page](site.md):
  - page weight 0.74 MB on first load, 1.87 MB for every file;
  - a CI check of the files, the GeoJSON and the links;
  - browser checks at 390 and 1440 px.
