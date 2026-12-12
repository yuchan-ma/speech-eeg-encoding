# Neural Encoding of Natural Speech Across EEG Frequency Bands

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)
![MNE-Python](https://img.shields.io/badge/MNE--Python-24566B?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-B74229?style=flat-square)
![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-E5B735?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-276C85?style=flat-square)

How much do contextual language representations improve EEG prediction beyond the speech envelope, word timing and lexical frequency?

This analysis follows **19 listeners across 380 audiobook recordings**, from raw 128-channel EEG to cross-validated temporal response functions (TRFs). Nested models relate acoustic features, word surprisal and GPT-2 hidden states to band-specific EEG responses on held-out story segments.

**Key finding.** The speech envelope predicted EEG in all four bands. Word onset and frequency improved delta prediction. In alpha, the apparent benefit of adding GPT-2 layer 12 to a model that already included surprisal disappeared after an exploratory adjustment for elapsed time.

## Main Results

![Unthresholded EEG topographies and frontocentral temporal response functions](results/all_01_tracking.png)

**Figure 1. Speech tracking across frequency bands.** The scalp maps show signed, unthresholded estimates at all sensors. From top to bottom, they show envelope prediction (*r*), the change after adding word onset and frequency (Δ*r*), and the further change after adding surprisal and layer 12 together. Envelope tracking was strongest in delta and theta. The largest positive change for the combined contextual predictors occurred in alpha.

The right column shows frontocentral TRFs for the envelope, word onset and surprisal. Map values and TRF coefficients are multiplied by 1,000 for display. See [Statistical Findings](#statistical-findings) for the corrected maps.

## EEG Preprocessing and Quality Control

![EEG preprocessing](results/02_quality.png)

**Figure 2. From raw EEG to band-specific responses.** Raw and cleaned traces, median Welch spectra, selected independent components and scalp power maps illustrate artifact screening for participant 001, run 01. Five channels were flagged for interpolation in this run, and one independent component was removed.

Across all 380 recordings, every independent component analysis (ICA) fit converged. Of these, 378 used 16 components and two used 12. All runs were retained, including one with 34 of 128 channels interpolated. The [run-level quality table](results/quality.csv) records channel flags, component exclusions, clipping and recording lengths.

## Stimulus Feature Extraction and Temporal Alignment

![Feature alignment](results/03_alignment.png)

**Figure 3. Aligning speech, language features and EEG.** The first eight seconds of the same recording show how continuous acoustic variation relates to discrete word and phone boundaries. Word frequency, surprisal and hidden states share word-onset timestamps. The first 64 dimensions of layer 12 are held until the next word for visualization only. The TRF models use impulses at word onset.

## Brain–LLM Alignment

![GPT-2 layer profiles](results/04_layer_profiles.png)

**Figure 4. Predictive gain by GPT-2 layer.** Each model adds one layer’s hidden states to the same baseline containing acoustic, lexical and surprisal predictors (M4). Mean alpha gains were larger for layers 1–8 than for layer 12. Lines show participant means and shading denotes ±1 SEM. Each band has its own vertical scale.

These profiles are descriptive and precede the elapsed-time adjustment. Only layer 12 underwent that sensitivity analysis, so the profiles cannot establish a time-independent advantage for earlier layers.

## Cognitive Model Comparison

![Model comparison](results/05_models.png)

**Figure 5. Incremental prediction across nested models.** Participant scores and group means show how held-out correlations change as predictors enter the model. Delta prediction peaked at M4, whereas alpha prediction was highest at M5 before time adjustment.

| Model | Predictor added to the preceding model | Interpretation |
|:--|:--|:--|
| M1 | Speech envelope | Acoustic baseline |
| M2 | Word-onset impulses | Word timing |
| M3 | Zipf frequency from `wordfreq` | Lexical frequency |
| M4 | GPT-2 word surprisal | Unexpectedness in context |
| M5 | GPT-2 layer 12 hidden states | Contextual representation beyond surprisal |

[Model summaries](results/model_summary.csv) · [Participant scores](results/scores.csv)

## Statistical Findings

![Multi-band EEG encoding](results/01_tracking.png)

**Figure 6. Cluster-corrected speech tracking.** The maps retain positive scores or gains within significant spatial clusters. Empty scalp maps indicate that no positive sensor cluster survived multiple-comparison correction (cluster-level p < 0.05). The table reports unscaled means across sensors, including sensors outside significant clusters.

| Held-out Pearson correlation or change | Delta | Theta | Alpha | Beta |
|:--|--:|--:|--:|--:|
| Envelope (M1), *r* | 0.0354 | 0.0351 | 0.0136 | 0.0115 |
| Onset and frequency (M3 − M1), Δ*r* | +0.0045 | +0.0016 | −0.0018 | −0.0012 |
| Surprisal and layer 12 (M5 − M3), Δ*r* | −0.0014 | −0.0046 | +0.0117 | +0.0031 |

- **Acoustic tracking.** Positive envelope clusters survived correction in all four bands.
- **Word timing and frequency.** The delta gain formed a significant spatial cluster (*p* = 0.0108). Leaving out one participant at a time yielded mean gains of +0.0040 to +0.0048.
- **Combined contextual predictors.** M5 − M3 yielded a positive alpha cluster (*p* = 0.0314). This contrast includes both surprisal and hidden states.
- **Surprisal TRF.** In a separate temporal test, the M4 surprisal coefficient showed a negative cluster spanning sampled lags of 94–313 ms (*p* = 0.0408).

### Sensitivity to elapsed time

The **layer 12 contrast (M5 − M4)** isolates the contribution of hidden states conditional on surprisal. After inspecting the first four participants, we added three polynomial terms and two exponential decays (2 s and 10 s) to both models to account for slow trends and early-run transients.

Mean alpha Δ*r* changed from **+0.0111 to −0.0052**. Adjusted means were negative in every band and remained negative in every leave-one-participant-out analysis. These results do not establish an independent predictive benefit from layer 12. This exploratory control does not test other layers or isolate the effect of surprisal.

[Group contrasts](results/contrasts.csv) · [Cluster statistics](results/clusters.csv) · [Time control](results/position_control.csv) · [Leave-one-out checks](results/leave_one_out.csv)

## Dataset

[OpenNeuro ds004408, version 1.0.8](https://doi.org/10.18112/openneuro.ds004408.v1.0.8) provides 128-channel EEG sampled at 512 Hz while 19 participants listened to the same English audiobook over 20 runs each. Word and phone TextGrids accompany the recordings. The 20 stimuli contain 11,419 word events. Alignment follows the start times documented by the data providers.

## Methods

Ridge-regularized TRFs predict **filtered voltage** in delta (1–4 Hz) and theta (4–8 Hz), and **log power** in alpha (8–12 Hz) and beta (13–30 Hz). Five-fold cross-validation holds out every fifth run together. The participant is the independent unit for inference.

<details>
<summary>Raw EEG processing and response construction</summary>

MNE-Python reads the BrainVision files and maps A1–D32 channel labels to the BioSemi 128 template. BIDS flags and extreme median sample differences identify sensors for interpolation. Average referencing and resampling to 128 Hz precede 0.5–45 Hz filtering. FastICA is fitted on 1–30 Hz data with 16 components and fallbacks of 12 and 8. Up to two high-kurtosis frontal components are removed per run.

Header scaling yields implausible absolute voltages. Raw and cleaned traces share a robust scale estimated from the cleaned run, with cleaned values clipped at ±12 units. Alpha and beta responses use the logarithm of squared Hilbert amplitude. Each run is trimmed to the shared EEG and stimulus interval, cropped by one second at each edge and standardized separately at 64 Hz.

</details>

<details>
<summary>Speech features and GPT-2 inference</summary>

The envelope is computed by rectification, 20 Hz low-pass filtering and compression with a 0.6 power law. Lowercase TextGrid words are tokenized with leading spaces. [GPT-2 Small](https://huggingface.co/openai-community/gpt2) runs locally with a fresh context for each run. Word surprisal sums causal token losses in bits. The final subtoken supplies the word representation at each of 12 layers.

</details>

<details>
<summary>TRF estimation and cross-validation</summary>

Each training fold fits eight principal components per layer. Scalar predictors use 45 lags from −93.75 to 593.75 ms. Embedding components use nine five-sample lag bins. Training columns are scaled to unit norm before ridge regression with a fixed penalty of 0.1. The solver uses sufficient statistics to avoid constructing a large time-by-feature-by-sensor array. Unit tests compare it with dense regression.

Scores average held-out Pearson correlations and standardized-response R² across folds. Negative scores and changes are retained. The TRF panels summarize standardized M4 coefficients over 12 geometrically selected frontocentral electrodes. Gaussian smoothing (σ = 1 sample) applies only to displayed curves and SEM.

</details>

<details>
<summary>Cluster-based permutation tests</summary>

Participant-level sign flips with 10,000 draws compare each observed cluster mass with the maximum across 12 maps or 12 time courses within the corresponding family. Spatial tests use sensor adjacency and positive one-sided *t* thresholds. Temporal tests use unsmoothed estimates, two-sided thresholds and contiguous lags of the same sign. Both tests use a cluster-forming threshold of *p* < 0.05 and a corrected cluster threshold of *p* < 0.05.

</details>

### Interpretation and limitations

- All listeners heard the same story. Cross-validation measures generalization to held-out segments of that story.
- The assumed sensor geometry and automatic ICA selections introduce uncertainty. Component choices warrant visual review. The voltage scale precludes absolute microvolt claims.
- Voltage and log power have different physiological interpretations. Zero-phase filtering limits temporal precision, and cluster tests do not establish individual sensor significance or exact onset latencies.
- A word may still be unfolding acoustically when its full representation is assigned to word onset. This offline analysis cannot establish when listeners first have access to that information.

## Reproducibility

Use Python 3.12, Bash, `curl` and `uv`. Allow approximately 35 GB for data, model weights and caches. The lock file records the Apple Silicon environment. On other platforms, substitute `requirements.txt` for `requirements.lock`.

```bash
uv venv --python 3.12
uv pip install -r requirements.lock
bash scripts/run.sh
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests
```

<details>
<summary>Downloads, verification and caching</summary>

The downloader resumes partial transfers and checks files against the OpenNeuro manifest. GPT-2 Small weights are verified by SHA-256. The pipeline selects MPS when available and writes monitoring logs to `logs/`. Downloaded data, model weights and intermediate caches stay outside Git. Start with an empty cache after changing preprocessing, lag settings or feature definitions.

</details>
