# Audit Measurement Error Lab

**Independent AI-assisted synthetic technical demonstration.** An audit analyst wants to estimate the conditional relationship between latent standardized exposure and a continuous review-effort index (which can be negative because it is not literal hours). The measured exposure is noisy. Can a separate validation cohort support an interpretable correction? This is a statistical assurance example, not an inference about actual investigations or a causal estimate for real audit work.

## Run locally

Python 3.12. No external API, credentials, data uploads, paid models, or real client data.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python measurement.py            # regenerate the repeated benchmark; may take a minute
python -m unittest -v
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Change the measurement scenario, seed, or evidence cohort; inspect coefficient and uncertainty intervals, calibration diagnostics, sampled evidence rows, and CSV. API docs at /docs.

## Method and architecture

```text
Seeded fictional mechanism
    | separate validation and analysis draws
    +-> validation: (reference exposure R, measured proxy W, segment G)
    |       OLS R ~ 1 + W + G -> frozen mapping
    +-> analysis: (review effort Y, W, G)
            naive OLS Y ~ 1 + W + G
            corrected OLS Y ~ 1 + predicted exposure + G
    | synthetic oracle (actual latent X available to evaluation only)
    +-> two-cohort resampling + diagnostics + benchmark
        -> FastAPI -> interactive chart, evidence page, CSV
```

The data generation is X = normal(0,1) + 0.65 G, G ~ Bernoulli(.35), Y = 2 + 1.5 X + 0.8 G + independent standard-normal noise. Baseline proxy W = X + independent normal error with SD 0.85. True conditional coefficient beta = 1.5 in every regime. Validation cohort contains 450 independently drawn cases, analysis cohort 1,800. A separate noisy/biased reference stress is described below. All latent values and Y in validation are hidden from the observed exports; the oracle uses latent X only for synthetic evaluation.

The regression-calibration challenger estimates E[X|W,G] using a linear validation fit to R, then predicts on analysis rows and fits Y using the calibrated exposure and segment. With accurate validation reference, correct approximately linear conditional means, nondifferential measurement error and transportable calibration, this can reduce attenuation. In this specific single-predictor linear setup with the same segment adjustment, corrected coefficient equals naive coefficient divided by calibration slope, verified by a test. A correction cannot make a biased reference accurate or repair outcome-dependent measurement noise. These are conditional association estimates for the simulated mechanism; actual causal interpretation needs identification, not just measurement correction.

Two samples are independently resampled with replacement within each cohort for each of 120 bootstrap replicates. Calibration and outcome regression are both refit. The 2.5% and 97.5% empirical quantiles provide pointwise percentile intervals, not guaranteed finite-sample confidence levels or coverage under misspecification. The bootstrap includes uncertainty in the mapping rather than treating fitted exposures as fixed. It assumes independent observations within each cohort; clustered real audit data needs a corresponding design-aware procedure. No singular fits silently converted to zero: invalid fits raise, and a failed bootstrap validity minimum returns no interval.

Diagnostics: within-segment ratio of analysis to validation proxy standard deviation, threshold outside [0.8,1.25]; calibration slope magnitude < .2; calibration R² < .2. Thresholds are illustrative and fixed before evaluation, not empirically optimized. Observed spread can flag changed measurement distributions without identifying why. Absence of a warning does not demonstrate that error is independent, a reference is accurate, or a model is eligible for production.

### Four regimes

| Fixture | Validation | Analysis | Key challenge |
|---|---|---|---|
| Classical | W = X + e(.85); R = X | Same measurement | Independent error attenuates naive slope |
| Target noise shift | Same as classical | W error SD 1.65 | Mapping is not portable |
| Outcome-dependent | W also includes 0.85 × outcome noise; R = X | Same contaminated proxy | Nondifferential assumption fails |
| Biased reference | R = 0.70 X + .35 G + independent noise SD .25 | Classical W | Validation fit learns wrong target |

No calibration algorithm uses latent X in analysis or Y in validation. Reference scenario labels and oracle are pedagogical; real practitioners generally do not know the actual error mechanism.

## Reproduced results

60 seeds 1200–1259 per scenario, each with 450 validation + 1,800 analysis rows, **540,000 scenario-case observations**. Shared seeds across scenarios do not make them independent; the first three have paired latent/noise draws, while the extra biased-reference draws alter later RNG consumption. 120 bootstrap replicates per scenario-seed, coverage recorded across 60 simulated cohorts. See benchmark.json for full-precision metrics.

| Regime | Naive mean | Corrected mean | Naive RMSE | Corrected RMSE | Corrected coverage | Diagnostic warnings |
|---|---:|---:|---:|---:|---:|---:|
| Classical | .8637 | 1.4862 | .6367 | .0735 | 95% | 0/60 |
| Target noise shift | .3978 | .6845 | 1.1024 | .8166 | 0% | 60/60 |
| Outcome-dependent | .9537 | 2.3574 | .5465 | .8684 | 0% | 0/60 |
| Biased reference | .8652 | 2.1233 | .6352 | .6317 | 0% | 0/60 |

Under classical assumptions, correction greatly decreases RMSE, but its mean bootstrap interval width .2804 versus naive .0949 reflects extra uncertainty. When measurement error depends on outcome noise, correction overshoots the true slope and has worse RMSE than naive. The biased reference yields a similar RMSE but an opposite-direction bias. No warning flag in these two scenarios means the diagnostics fail to catch the hidden assumption break. The analysis oracle's mean slope is within .002 of 1.5 in all regimes; 90–91.7% empirical oracle coverage illustrates Monte Carlo sampling variability and limitations of the finite bootstrap. These are controlled demonstrations, not measured operational quality or real effect estimates.

## API

```bash
curl "http://127.0.0.1:8000/api/audit?seed=1200&regime=outcome_dependent&cohort=validation"
curl "http://127.0.0.1:8000/api/audit?regime=target_noise_shift&cohort=analysis&page=2"
curl "http://127.0.0.1:8000/api/export?cohort=analysis&regime=classical"
curl "http://127.0.0.1:8000/api/benchmark"
```

23 unit/API tests verify known coefficients, singularity handling, independent cohorts, reproducibility, algebraic identity, stress scenarios, two-sample bootstrap, data separation, parameter validation, static assets, filtering/paging and CSV. JS syntax checked. Interactive browser QA not performed.

## Production limitations

Before correcting real measurements, document measurement methodology and reference provenance; obtain an independently validated representative reference sample, assess error structure and transport across operational subgroups, model nonclassical errors explicitly, incorporate design, selection, clustering and reference uncertainty, conduct sensitivity analysis, and use qualified review. A noisy outcome is not necessarily a noisy exposure. This project is a linear didactic simulation, not a universal correction for binary, nonlinear or causal models. No regulatory certification, production readiness, deployment or real client results claimed. Original synthetic demo material; dependency licenses remain their own. **No root license or reuse grant has been issued.**
