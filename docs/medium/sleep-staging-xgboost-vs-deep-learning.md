# XGBoost vs. Deep Learning for Sleep Staging: The Test That Changed My Mind

*Hand-crafted features and a gradient-boosted tree beat a CNN + BiGRU, and it took an external test set to see by how much.*

---

## Abstract

Automatic sleep staging assigns one of five stages (Wake, N1, N2, N3, REM) to every 30-second epoch of an overnight recording. Reported accuracies are often hard to compare because feature design and data splitting vary widely. Using the Sleep-EDF Expanded Sleep Cassette study (153 nights, 78 healthy adults aged 25–101), I compare a feature-based XGBoost classifier with a CNN + bidirectional GRU trained on raw signals. Both use the same channels (EEG Fpz-Cz, EEG Pz-Oz, horizontal EOG), preprocessing, labels and folds.

The feature pipeline computes 24 physiologically motivated descriptors per channel: log absolute and relative power in six bands from slow waves to beta, including the sigma band for sleep spindles; band ratios; spectral entropy, edge and peak frequency; time-domain statistics; and Hjorth parameters. Two EOG–EEG coupling features bring the total to 74. Because human scorers read each epoch in context, every feature is also added at lags t±1 and t±2 and as 5- and 11-epoch rolling means, giving 518 features. Smoothed context features dominated importance, led by EOG slow-wave power, the delta/beta ratio and frontal sigma power. Log and relative powers also make the model largely insensitive to differences in signal amplitude between recordings.

All models are evaluated with 5-fold cross-validation grouped by subject, so both nights of a person always fall in the same fold. Each night is cropped to the scored sleep period ± 30 minutes, so that easy daytime wake does not inflate accuracy. On 37 nights from 20 young subjects, XGBoost reached κ 0.795 and the deep model κ 0.770, a non-significant difference (p = 0.17). On a frozen external test of 116 nights from 60 unseen, mostly older subjects, XGBoost fell to κ 0.716 and the deep model to κ 0.594 (p = 2 × 10⁻¹¹), with several nights collapsing entirely to Wake. Retraining the same XGBoost on all 78 subjects improved κ for young and older subjects alike (pooled κ 0.766, accuracy 83%). N1 remains the hardest stage (F1 0.50).

Subject-wise splits are necessary but not sufficient: a population-shifted test exposed a gap that cross-validation hid. With tens of subjects, engineered, amplitude-robust context features outperform end-to-end learning.

---

Every 30 seconds of a sleep study gets one label from a human expert: **Wake, N1, N2, N3 (deep sleep) or REM**. A single night is about a thousand of those labels, and scoring it by hand takes an hour or more. Automating it is a classic machine-learning problem. It also tests how well you evaluate a model.

I built two sleep stagers on the same data with the same evaluation protocol:

1. **XGBoost** on hand-crafted EEG/EOG features
2. **A CNN + bidirectional GRU** that learns directly from the raw signal

In cross-validation they came out roughly even. On people the models had never seen before, they did not.

## The data

I used the **Sleep-EDF Expanded** dataset (PhysioNet), Sleep Cassette study. It has 153 overnight recordings from 78 healthy adults aged 25–101. Each recording has an expert hypnogram.

- **Channels:** EEG Fpz-Cz, EEG Pz-Oz and horizontal EOG, all at 100 Hz
- **Preprocessing:** 0.3 Hz zero-phase high-pass filter, then 30-second epochs (3 × 3,000 samples)
- **Labels:** the old R&K stages 3 and 4 merged into N3 (AASM convention). Movement and unscored epochs are excluded.
- **Window:** each night is cropped to the scored sleep period ± 30 minutes. The raw files run about 22 hours, mostly daytime wake. Leaving that in inflates accuracy because daytime wake is trivially easy to classify.

Most of the experiments used the first **37 nights from 20 young subjects (aged 25–34)**. That's about 40k epochs: 42% N2, 20% Wake, 18% REM, 13% N3 and only 7% N1.

### Evaluation: split by person, not by epoch

Neighbouring 30-second epochs are nearly identical. If you shuffle epochs into train and test at random, the model sees the same person, and almost the same signal, on both sides. That gives impressive numbers that mean little.

Every result below uses **5-fold cross-validation grouped by subject**: both nights of a person always land in the same fold. I report **Cohen's κ**, which corrects for chance agreement and is the standard metric in sleep scoring, together with accuracy and macro F1. Model comparisons use a paired Wilcoxon test on per-night κ.

## Model 1: XGBoost on features

For each epoch and each channel I computed 24 features that a sleep technician would recognise:

- **Log band powers:** slow (0.5–1 Hz), delta, theta, alpha, sigma (spindles, 12–15 Hz), beta
- **Relative band powers** and ratios such as delta/beta and theta/alpha
- **Spectral shape:** spectral entropy, 95% spectral edge frequency, peak frequency
- **Time domain:** standard deviation, skewness, kurtosis, zero-crossing rate, Hjorth mobility and complexity

Two cross-channel features (the EOG/EEG power ratio and their correlation) bring this to **74 base features**.

Then comes the step that matters most. Experts never score an epoch in isolation; they look at its neighbours. So each feature is also added at epochs t±1 and t±2 and as rolling means over 5 and 11 epochs. That gives **518 features**.

The classifier is XGBoost with 400 trees, depth 6 and learning rate 0.05. Class weights are a square-root-softened inverse class frequency, so N1 isn't ignored. There was no hyperparameter search.

The most important features by gain were *smoothed context* features: EOG slow-wave power over 2.5 minutes, the Pz-Oz delta/beta ratio, and frontal sigma power (sleep spindles, the signature of N2).

## Model 2: CNN + BiGRU on raw signals

The deep model belongs to the TinySleepNet / DeepSleepNet family (303k parameters):

```text
input: 20 consecutive epochs × (3 channels × 3000 samples)
 └─ shared epoch encoder
      Conv1d(3→32, k=50, stride 6) → MaxPool → 3× Conv1d(64, k=8) → MaxPool
      mean+max pooling → Linear(128)
 └─ bidirectional GRU (128 per direction)   ← learns the context XGBoost gets by hand
 └─ Linear → 5 stage logits per epoch
```

It was trained with weighted cross-entropy, Adam, ±10% random channel gain as augmentation, and early stopping on held-out *training* subjects. The test fold was never used for any decision.

## Round 1: cross-validation (37 nights, 20 subjects)

| Model | Accuracy | Macro F1 | Cohen's κ |
|---|---|---|---|
| XGBoost (features) | **0.850** | 0.796 | **0.795** |
| CNN + BiGRU (raw) | 0.829 | 0.783 | 0.770 |
| Average of both models' probabilities | 0.858 | 0.809 | 0.807 |

XGBoost was ahead, but **not significantly** (p = 0.17). The per-stage picture was more interesting:

![Per-stage F1 for XGBoost and CNN + BiGRU](figures/fig1_per_class_f1.png)

The deep model was slightly better on **Wake and N1**. It seems to pick up raw waveform cues such as alpha bursts and eye blinks. It was worse on **N2, N3 and REM**, mostly because it called N2 epochs REM. Telling N2 from REM depends on sparse events: spindles and K-complexes in N2, rapid eye movements in REM. The sigma-band and EOG features encode these directly. A network trained on 13 people has to discover them on its own.

Because the two models fail in different places, simply averaging their probabilities gave a **significantly** better κ of 0.807 (p = 0.005). At this point the story looked like "they're complementary, ship the ensemble."

## Round 2: the external test

Then I downloaded the rest of the Sleep Cassette study: **116 more nights from 60 new subjects**, many of them much older. I froze both models and ran them unchanged.

This population is different. Wake made up 37% of the window instead of 20%, N1 doubled to 12%, deep sleep fell from 13% to 5%, and the median number of awakenings per night doubled from 12 to 24.

![Kappa drop from cross-validation to the external test](figures/fig2_cv_vs_external.png)

- **XGBoost** lost 0.08 κ, which is noticeable but graceful.
- **The CNN + BiGRU** lost 0.18 κ. On 5 nights it labelled 94–100% of the night as Wake (κ ≈ 0). XGBoost scored κ 0.38–0.85 on those same nights.
- **The ensemble's advantage disappeared** (p = 0.70 against XGBoost alone).
- On the external set, XGBoost beat the deep model on 88 of 116 nights (p = 2 × 10⁻¹¹). The difference that cross-validation called "not significant" was large.

Signal amplitude explains part of the deep model's failure. The new recordings have lower EEG amplitude, and the nights with the lowest amplitude hurt the deep model far more than XGBoost. It doesn't explain every collapsed night, though. My working hypothesis: an encoder trained on 13 young people learns absolute signal properties that don't carry over to other people. XGBoost's log-power and *relative*-power features are largely insensitive to overall gain by design.

**Lesson:** subject-wise CV estimates performance on *similar* new people. It says much less about a population that differs from your training set.

## Round 3: retrain on everyone

The fix for XGBoost was boring: keep everything identical and train on **all 153 nights / 78 subjects** (195k epochs). I re-evaluated with new subject-wise folds.

| Nights evaluated | Trained on 20 young subjects | Trained on all 78 subjects |
|---|---|---|
| 116 new nights | κ 0.716 | **κ 0.750** (p = 9 × 10⁻⁷) |
| 37 original young nights | κ 0.795 | **κ 0.809** (p = 0.02) |

More varied data helped **both** populations, including the young subjects the first model was built for. Pooled over all 153 nights, the final model reaches **κ 0.766 and 83% accuracy**. Its per-night estimates of N3, REM and Wake minutes are within about ±4 minutes of the expert on average. The first model under-counted N1 by 29 minutes per night; that bias is gone.

![Confusion matrix of the final XGBoost model](figures/fig3_confusion_v2.png)

The remaining errors sit where human scorers disagree too. **N1** is the weakest stage (F1 0.50): a quarter of it is called N2 and 15% is called Wake. The next largest error is N3 vs N2 at the slow-wave threshold.

## A bonus lesson: don't over-smooth the hypnogram

A common trick is to post-process predictions with an HMM (Viterbi decoding with transition probabilities learned from the training hypnograms) so that isolated, implausible stage flips go away. On these models it changed κ by at most ±0.005. That's noise, because the context features already capture the temporal structure.

What the HMM *did* change was the shape of the night:

![HMM smoothing removes stage transitions and awakenings](figures/fig4_hmm_night_structure.png)

It removed more than half the transitions and about 60% of real awakenings. Metrics like WASO and sleep fragmentation are built from exactly those events, so the shipped model returns the **unsmoothed** classifier output. On the full 153 nights the HMM actually lowered κ (0.766 → 0.749).

## Takeaways

1. **Evaluate by subject, and then on a different population if you can.** Cross-validation made the two models look tied. An external test showed a 0.12 κ gap.
2. **With tens of subjects, domain features are hard to beat.** Relative band powers and multi-epoch context features are cheap, interpretable and robust to amplitude differences between recordings. The deep model needs more varied training data, gain-invariant inputs and stronger augmentation before it's competitive.
3. **Data variety beat model complexity.** The biggest single improvement came from retraining the *same* XGBoost on more varied people.
4. **Judge post-processing by what users measure.** A smoother hypnogram can match on κ while being wrong about how often someone woke up.
5. **Cost matters too.** XGBoost cross-validates in about 6 minutes on a laptop CPU and stages a 22-hour recording in a few seconds. The deep model needed about 54 minutes for the same cross-validation.

**What's next:** retrain the deep model on all 153 nights with amplitude-invariant inputs, then test both models on a truly external dataset (e.g. Sleep-EDF Sleep Telemetry), since every Sleep Cassette night is now in the training folds.

---

*This is a research/portfolio project, not a medical device. The models are trained on one public dataset with one montage. Data: Kemp et al., Sleep-EDF Expanded, PhysioNet.*
