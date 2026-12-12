# Neural Encoding of Natural Speech Across EEG Frequency Bands

How much does a contextual language model add to EEG prediction after accounting for sound, word timing and lexical frequency?

![Held-out encoding scores and frontocentral TRFs](results/01_tracking.png)

The analysis covers all 19 participants and 380 recordings. The maps show positive prediction scores or gains in significant spatial clusters. An empty outline means no positive cluster survived correction. The short lines below each head identify the corresponding frequency band in the right column. [Signed maps](results/all_01_tracking.png) show every sensor without a significance mask.

## Findings

| Sensor-averaged held-out score | Delta | Theta | Alpha | Beta |
|---|---:|---:|---:|---:|
| Envelope r | .0354 | .0351 | .0136 | .0115 |
| Add onset and frequency Δr | .0045 | .0016 | −.0018 | −.0012 |
| Add surprisal and GPT-2 layer 12 Δr | −.0014 | −.0046 | .0117 | .0031 |

The envelope predicted EEG in all four bands. Adding word onset and frequency improved Delta prediction (cluster p = .0108). The Delta gain stayed positive when each participant was removed in turn, ranging from .0040 to .0048. For Alpha, the combined contextual contrast produced a positive spatial cluster (p = .0314). The separate M4 surprisal coefficient showed a negative temporal cluster spanning sampled lags from 94 to 313 ms (p = .0408).

**Does the embedding gain survive a time control?** The original layer 12 comparison against M4 gave a mean Alpha Δr of +.0111. After inspecting the first four participants, we added an exploratory control for elapsed time to both models. Three polynomial terms and two exponential decays (2 s and 10 s) capture slow trends and early-run transients. The mean Alpha Δr fell to −.0052. The adjusted mean was negative in every band, including across all leave-one-participant-out checks. These data do not establish an independent benefit from layer 12 in this model. This control does not test the other layers or isolate the effect of surprisal.

[Group contrasts](results/contrasts.csv) · [Corrected clusters](results/clusters.csv) · [Individual scores](results/scores.csv) · [Time control](results/position_control.csv) · [Leave-one-out checks](results/leave_one_out.csv)

**Quality notes.** All 380 ICA fits converged, 378 at 16 components and two at 12. Interpolation reached 34 of 128 channels in one run. All recordings were retained. The automatic ICA selections and the assumed BioSemi geometry remain sources of uncertainty. Values shown in the main figure are scaled by 1,000. Figures are 600 dpi PNGs.

## Data and outputs

[OpenNeuro ds004408 v1.0.8](https://doi.org/10.18112/openneuro.ds004408.v1.0.8) contains 19 listeners, each with 20 runs of English audiobook speech, 128 EEG channels sampled at 512 Hz, and word and phone TextGrids. The code uses the start alignment documented by the data providers. The 20 stimuli contribute 11,419 word events. All GPT-2 inference runs locally.

- [Signal quality](results/02_quality.png) shows raw and cleaned traces, median Welch spectra, selected ICA maps and band power for participant 001, run 01.
- [Feature alignment](results/03_alignment.png) shows the first eight seconds of that run. Hidden-state colors show the first 64 dimensions, held to the next word for display. Modeling uses impulses.
- [Figure 4 · GPT-2 layer profiles](results/04_layer_profiles.png) shows the change in held-out r relative to M4 before the exploratory time control. Lines show participant means and shading shows ±1 SEM. Each band has its own vertical scale.
- [Nested models](results/05_models.png) shows participant-level performance and the group mean.
- [Quality table](results/quality.csv) records the EEG and audio lengths, bad sensors, ICA exclusions, convergence and clipping for each run.

## Reproduce

Use Python 3.12, curl and uv. Reserve about 35 GB for the data, model and caches. The lock file records the Apple Silicon environment. Use requirements.txt for other platforms.

```bash
uv venv --python 3.12
uv pip install -r requirements.lock
bash scripts/run.sh
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests
```

The downloader resumes partial files and checks the OpenNeuro manifest. GPT-2 Small weights are verified by SHA-256. MPS is selected when available. Monitoring logs live under logs/. Generated data, model files and intermediate arrays stay outside Git. Start with an empty cache after changing preprocessing, lag settings or the feature definitions.

## Analysis

**EEG.** MNE reads the BrainVision files. The A1–D32 channel labels are mapped to the BioSemi 128 template. BIDS flags and extreme median sample differences identify sensors for interpolation. After average referencing and resampling to 128 Hz, a 0.5–45 Hz filter precedes FastICA (16 components, with 12 and 8 as convergence fallbacks) fitted to 1–30 Hz data. Up to two high-kurtosis frontal components are removed per run. This heuristic needs visual review. Header scaling gives implausible absolute voltages, so both traces use the same cleaned-run robust scale, with cleaned values clipped at ±12 units. No absolute microvolt claims are made.

**Responses.** Delta (1–4 Hz) and theta (4–8 Hz) use filtered voltage. Alpha (8–12 Hz) and beta (13–30 Hz) use log squared Hilbert amplitude. Scores are comparable as predictive correlations, while the response types have different interpretations. Zero-phase filtering limits timing claims. Each run is trimmed to the common support with one second removed at both edges and standardized separately at 64 Hz.

**Stimuli.** The compressed speech envelope uses rectification, 20 Hz low-pass filtering and a 0.6 power law. Lowercase TextGrid words are tokenized with leading spaces. [GPT-2 Small](https://huggingface.co/openai-community/gpt2) receives a fresh context at each run boundary. Surprisal sums causal token losses in bits. The final subtoken of each word supplies the hidden state at each of 12 layers. Word-onset placement indexes processing of the current word, which may still be unfolding acoustically. This is an offline encoding analysis.

| Model | Added feature |
|---|---|
| M1 | Speech envelope |
| M2 | Word onset |
| M3 | Zipf frequency from wordfreq |
| M4 | GPT-2 surprisal |
| M5 | Layer 12 hidden states |

**Estimation.** Five folds hold out every fifth run together. Each training fold fits eight PCA dimensions per layer. Scalar features have 45 lags from −93.75 to 593.75 ms. Embedding PCs use nine five-sample lag bins. Ridge uses a fixed penalty of 0.1 after training-column unit-norm scaling. Sufficient statistics avoid materializing a large time-by-feature-by-sensor tensor. Tests compare this solver to direct dense regression. Scores average held-out correlations and standardized-response R² across folds. Negative scores and negative changes are retained.

**Reading the main figure.** Rows show M1 r, M3 − M1 Δr and M5 − M3 Δr. The last contrast includes both surprisal and hidden states. Figure 4 isolates the added hidden-state contribution relative to M4. The right column shows standardized M4 coefficients for envelope, word onset and surprisal over 12 geometrically selected frontocentral electrodes. Display curves and SEM use a one-sample Gaussian smoothing kernel (σ = 1 sample). Inference uses unsmoothed participant estimates.

**Statistics.** The independent unit is the participant. A sign-flip test with 10,000 draws compares each detected cluster mass with the maximum over all 12 maps or all 12 time courses within its family. Spatial tests use positive one-sided t thresholds and sensor adjacency. Temporal tests use two-sided thresholds with contiguous same-sign lags. Both use cluster-forming p < .05 and corrected cluster p < .05. Cluster membership does not establish significance of individual electrodes or exact onset latencies. Layer comparisons are descriptive. All participants heard the same story, so estimates describe generalization to held-out segments of this story.
