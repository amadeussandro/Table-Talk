# TableTalk web

Live: https://tabletalk-app.vercel.app (the old address https://tabletalk-group3.vercel.app still works)

A static web version of the Streamlit TableTalk app. It is one file, `public/index.html`, with the 80 curated demo predictions embedded. Analysis runs in the visitor's browser (transformers.js + ONNX Runtime Web), so it needs no server and no API key.

- **Dashboard**: saved predictions from the Python version (clause-two-stage-v4). It includes filters, sentiment per aspect, an outlet × aspect heatmap, rating vs aspect sentiment, complaints and praise per outlet, language mix, rating distribution, a review explorer with highlighted evidence, and CSV export.
- **Single Review / CSV Analysis**: live inference with the same two Horizon-Labs models, pinned to the revisions in `reports/model_manifest.json`. The first load downloads about 540 MB, which the browser then caches.
- **Metodologi**: the pipeline, the data and an honest evaluation status (there are no human labels yet).

## Faster model loading

The Horizon-Labs "quantized" ONNX files only quantize the embedding. Their MatMul weights are still fp32, at 268 MB per model. `python-original/slim_models.py fp16` stores those weights as fp16 (compute stays fp32). `split_external.py` then splits each model into two files under Vercel's 100 MB per-file limit. The files are served from `public/models/` with Brotli and a one-year cache.

- First download is about 360 MB, down from about 600 MB from Hugging Face. Ready in about 35 s on first visit and about 15 s from cache, including warm-up.
- Analysis takes about 0.5 s per review.
- An int8 MatMul variant was tried and rejected: it matched only 52/320 labels.

To regenerate the models: `slim_models.py fp16`, then `split_external.py slim/fp16 slim/fp16-split`, then copy `slim/fp16-split/*` to `public/models/Horizon-Labs/`.

## Test CSVs

- `test-csv/TableTalk_Dummy_Upload_30_Reviews.csv` is the team's 30 dummy reviews (columns `review_text, outlet, review_rating`).
- `test-csv/TableTalk_Edge_Cases_12.csv` covers validation: Indonesian column names, `tp` abbreviation, smoke complaint, sarcasm, duplicates, reviews under 3 words, formula guard on export, French (skipped) and rating out of range. The `catatan_uji` column says what each row is expected to show.

## Parity with Python

All 80 demo reviews were run in the browser and compared with `curated_predictions.csv`. The 320 aspect labels matched 320/320. The language label matched 66/80, because the web version uses a word-list detector instead of Lingua. That label only decides whether a review gets skipped.

`python-original/parity.py` re-runs the original `inference.py` on chosen review IDs.

## Models

The GitHub repo includes the web models in `public/models/` (~360 MB, every file under 100 MB), so a fresh clone can be deployed as is. The Google Drive copy leaves them out. The original Python models (268 MB per file) and the virtualenv are in neither; recreate them as below. If you deploy from the Drive copy, recreate `public/models/` first, otherwise live analysis breaks. In PowerShell, from `python-original`:

```
python -m venv .venv
.venv\Scripts\python -m pip install "transformers>=5,<6" "onnxruntime>=1.20,<2" "lingua-language-detector>=2.1,<3" pandas numpy onnx
```

Then download these files from the two Hugging Face repos at the revisions in the team's `reports/model_manifest.json` into `python-original/models/<name>/`: `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` and `onnx/model_quantized.onnx`.

- Horizon-Labs/multilingual-zeroshot-small @ 45a82162039093db6971f4f4bc79e4896611c294
- Horizon-Labs/multilingual-sentiment-small @ ab89a63e3da7b516fbb2a6c81909aef95d368000

```
.venv\Scripts\python slim_models.py fp16
.venv\Scripts\python split_external.py slim/fp16 slim/fp16-split
.venv\Scripts\python parity_all.py slim/fp16-split
```

The last command must print 320/320. Then copy `slim/fp16-split/*` into `public/models/Horizon-Labs/`.

## Update and deploy

```
python build.py
npx vercel deploy --prod --yes --name tabletalk-group3
```

Edit `src/index.html` and never `public/index.html`, because `build.py` overwrites it.
