---
layout: post
title: "Do We Need Transformers for Cyber Incident Classification?"
description: "A reproducible, CPU-scale study of accuracy, explanations and robustness on VCDB"
date: 2026-12-02
tags: [nlp, cybersecurity, transformers, explainability, robustness, reproducibility]
excerpt: "I fine-tuned three compact transformers on cyber incident summaries and compared them with a TF-IDF baseline. The transformers did not clearly win. Here is what I measured, and what I think it means."

categories: [LLM]

mermaid: true
published: true
---

**TL;DR**

- I compared a TF-IDF + logistic regression baseline with three compact transformers on 9,681 cyber incident summaries.
- The best transformer (BERT-small) scored a macro-F1 of 0.801 against 0.792 for the baseline. The gap is within noise (95% interval: -0.014 to +0.031).
- Both model types rely on many of the same cue words, such as *hacked*, *ransomware*, *phishing* and *stolen*.
- The bigger risk is drift. The mix of incident types changes a lot over time, and a year like 2026 acts as a marker for it.
- Everything runs on a CPU runtime and reproduces from a pinned data snapshot.

## Abstract

Security teams describe incidents in free text, and classifying these descriptions by incident type could speed up triage and reporting. Fine-tuned transformers are the default tool for such tasks, but their cost and opacity make it fair to ask what they add over a simple baseline. I study this on the VERIS Community Database (VCDB), using 9,681 unique incident summaries with six multi-label action types (for example hacking, malware and social engineering). I compare a TF-IDF and logistic regression baseline with three compact transformers (BERT-mini, ELECTRA-small and BERT-small) fine-tuned on a CPU runtime. The best transformer, BERT-small, reaches a macro-F1 of 0.801 against 0.792 for the baseline. The gap of +0.009 has a 95% bootstrap interval of -0.014 to +0.031, so I cannot claim a difference. Word-level explanations show that both model types rely on many of the same cue words (top-3 overlap 0.48, against 0.22 expected by chance). Robustness tests show that years in the text act as markers of era, because the label mix in VCDB shifts strongly over time (hacking grows from 22% to 78% of incidents), and that random typos at a 20% word rate cost both models about 0.03 macro-F1. The notebooks reproduce every number on a standard Colab CPU runtime.

## 1. Introduction

Organisations record security incidents as short written reports. Take this real summary from the database I use:

> *Phishing attack on HR results in account compromises of 18K employees*

An analyst would tag it with an incident type, here **social** (social engineering). Tagging reports like this supports triage, statistics and sharing between teams. Doing it by hand is slow, so text classification is an attractive tool.

Fine-tuned transformer language models such as BERT [1] are the usual choice for text classification. They are also costly to train, harder to explain than a linear model, and not always better. For short, keyword-rich texts such as incident summaries, a simple TF-IDF baseline may be hard to beat. So I ask: **what does a fine-tuned transformer add over a TF-IDF baseline on this task, in accuracy, calibration, explanations and robustness?**

I answer this on the public VERIS Community Database (VCDB) [2] with a pipeline that runs end to end on a CPU runtime. I keep the models small on purpose. This makes the study cheap to reproduce, and it leaves room to report uncertainty and run checks that a larger budget would often skip.

My contributions are:

1. A cleaned multi-label benchmark from a pinned VCDB snapshot. Cleaning matters: one summary appears 747 times, and exact duplicates would otherwise leak between training and test data.
2. A comparison of a TF-IDF baseline with three compact transformers, with bootstrap confidence intervals and calibration.
3. A model-agnostic explanation analysis (word occlusion) that compares what the two model types rely on, with agreement and faithfulness checks.
4. Robustness tests (year shortcuts, typos, time shift) and a documented label drift in VCDB.

## 2. Related work

**Security incident text.** Ochoa and Finlayson [3] describe, in a two-page poster, a design for an NLP system that targets the VERIS format. They propose a classifier that separates cyber-related from non-cyber texts, and further classifiers that decide which VERIS parameters apply, using VCDB reports paired with news articles. I instead use the short summaries written for each VCDB incident, and I evaluate a concrete pipeline.

**Domain language models.** SecureBERT [4] is a language model trained on a large cybersecurity corpus. I could not fine-tune models of that size on a CPU, so I use compact general-domain models and leave domain models as future work.

**Compact transformers.** Turc et al. [5] release 24 pre-trained miniature BERT models (4M to 110M parameters) and show that pre-training and then fine-tuning compact models is a competitive baseline. ELECTRA [6] uses a different pre-training task and is reported to be especially efficient for small models. I use both families.

**Incident narratives in other fields.** Pothina and Ganguli [7] adapt BERT to classify mine accident narratives and report gains over a Random Forest baseline on 81,298 narratives. Hölzing et al. [8] compare a TF-IDF baseline with transformer models on 617 hospital incident reports and add SHAP explanations. My design is similar, and my domain is cybersecurity.

**Explanations and calibration.** I use word occlusion, which deletes parts of the input to see what changes (first used on images) [9], and a deletion test in the spirit of the comprehensiveness measure of the ERASER benchmark [10]. I measure calibration with reliability diagrams and the expected calibration error [11].

## 3. Data

### 3.1 The VCDB snapshot

VCDB is a public database of security incidents recorded with the VERIS framework [2]. Each incident is a JSON record with a free-text summary and structured labels. I use a pinned snapshot of the project repository (commit `9fab77d`, 25 November 2026) so that anyone obtains identical data. The snapshot has 11,669 incident files, of which 520 have no summary. The data is released under CC BY-SA 4.0, and the examples below are quoted from it. The maintainers state that they deliberately select healthcare cases, so the sample is not representative of all incidents.

### 3.2 Labels

The VERIS *action* field records what happened. It has eight values: hacking, malware, social, misuse, physical, error, environmental and unknown. An incident can have several. I keep six and drop *environmental* (10 incidents) and *unknown*. I then drop 193 incidents left with no label. These are action types, not only attacks: *error* is unintentional, and *physical* includes theft.

| Label | Real example from the test set |
|---|---|
| hacking | 5k emails and passwords dumped to pastebin from gaming site. |
| malware | Brooklyn Hospital Center Hit by ransomware and losses some of its patient data |
| social | Phishing attack on HR results in account compromises of 18K employees |
| misuse | A former employee of Barclays Bank has been fined 3,360 after being found guilty of illegally accessing a customers data. |
| physical | ATM skimmer captures approximately 50 payment card records at undisclosed bank. |
| error | 200 students' tax forms were erroneously mailed to other recipients by school clerk. |

One incident can carry several labels. For example, VCDB codes *IObit forum hacked and used to distribute ransomware to it's customers* with three: **hacking**, **malware** and **social**. That is why this is a multi-label task: the model answers yes or no for each of the six labels separately.

### 3.3 Duplicate texts

The summaries contain many exact duplicates: 90 texts occur more than once, covering 1,365 of 10,956 rows. One text, *MOVEit vulnerability exploited. Data stolen.*, occurs 747 times (probably because one campaign hit hundreds of organisations that were each logged separately, but that is my guess).

Why this matters: if the same text sits in both the training set and the test set, the model is rewarded for remembering it, and the score is inflated. So I merge identical texts into one row. In 14 of the 90 groups the copies had different label sets, and I take the union. This leaves 9,681 unique texts.

### 3.4 Statistics and splits

Label counts (texts): hacking 3,387; malware 993; social 689; misuse 1,851; physical 1,319; error 2,688. 11.7% of texts carry more than one label. Before de-duplication, summaries had a median of 29 words, a 90th percentile of 197 and a 99th percentile of 620.

I split 80/10/10 into 7,757 training, 967 validation and 957 test texts. Social is only 7% of the texts, so a plain random split could leave very few social examples in the validation set. I therefore use iterative stratification for multi-label data [12], which spreads each label evenly, with a fixed seed (42). The test set has 339 hacking, 99 malware, 69 social, 185 misuse, 132 physical and 269 error examples.

### 3.5 Label drift over time

| Incident year | Texts | Hacking | Malware | Social | Misuse | Physical | Error |
|---|---|---|---|---|---|---|---|
| 2012 or earlier | 2,102 | 0.22 | 0.04 | 0.03 | 0.29 | 0.13 | 0.35 |
| 2013 to 2017 | 4,915 | 0.28 | 0.08 | 0.06 | 0.21 | 0.19 | 0.29 |
| 2018 to 2022 | 1,275 | 0.36 | 0.22 | 0.08 | 0.11 | 0.07 | 0.31 |
| 2023 or later | 1,389 | 0.78 | 0.18 | 0.15 | 0.04 | 0.02 | 0.09 |

*Table 1. Share of texts with each label, by incident year.*

![Line chart of the share of incidents per label by incident year. Hacking rises strongly over time while error, misuse and physical fall.](/assets/cyber-incident-cls/fig1-label-drift.png)

*Figure 1. Incident types drift over time. The share of hacking rises from 0.22 to 0.78, while error falls from 0.35 to 0.09.*

Think of it like a news feed that changes its focus: early entries describe lost laptops and insider misuse, recent ones describe breaches and ransomware. A classifier trained on one period meets a different mix in another. I return to this in Section 5.4.

## 4. Methods

### 4.1 Models

I used scikit-learn [13] for the baseline and the Hugging Face Transformers library [14] for the transformers.

**Baseline.** TF-IDF turns each text into a vector of word weights. A word like *ransomware* gets a large weight in a text that contains it, because few other texts do, while a word like *the* gets almost none. I use word unigrams and bigrams (minimum document frequency 2, sublinear term frequency) and train one logistic regression per label with balanced class weights. I chose the regularisation strength C from 1, 4 and 16 on the validation set (C = 16).

**Transformers.** I fine-tune three compact models: BERT-mini (`google/bert_uncased_L-4_H-256_A-4`, about 11M parameters) and BERT-small (`google/bert_uncased_L-4_H-512_A-8`, about 29M), both from the miniature BERT family [5], and ELECTRA-small (`google/electra-small-discriminator`, about 14M) [6]. I excluded DistilBERT (about 67M) because its estimated CPU training time was above my budget.

### 4.2 Training

Each transformer is fine-tuned with a binary cross-entropy loss over the six labels for 4 epochs (so the model sees all 7,757 training texts four times), with batch size 32, a maximum length of 128 tokens, AdamW (weight decay 0.01), linear learning rate decay with 6% warmup and gradient clipping at 1.0. The learning rate was 1e-4 for BERT-mini and ELECTRA-small and 5e-5 for BERT-small. I did not tune hyperparameters. Batches group texts of similar length to save compute. I trained one seed (0) per model on a Colab CPU runtime.

### 4.3 Decision threshold

A model outputs a probability for each label, and I need a yes or no. For each model I choose one global threshold on the validation set (grid 0.10 to 0.90 in steps of 0.05), maximising macro-F1, and apply it to the test set. The baseline gets the same treatment. I also report the baseline with the default threshold of 0.5.

*Hypothetical example:* if a model says P(social) = 0.42 for a text, a threshold of 0.5 means "not social", while a threshold of 0.35 means "social". A lower threshold finds more true social incidents but raises more false alarms.

### 4.4 Metrics and uncertainty

- **Micro-F1** pools all yes/no decisions, so common labels like hacking dominate it.
- **Macro-F1** averages the F1 of each label equally, so the rare social label counts as much as hacking.

To see how much a score could change by luck, I use a percentile bootstrap. My test set has 957 texts. I redraw 957 texts with replacement 2,000 times, compute the score each time, and take the middle 95%. For BERT-small macro-F1 this gives 0.771 to 0.825 around the observed 0.801. All models are scored on the same resamples, so differences between models are paired.

For calibration I compute the expected calibration error (ECE, 10 equal-width bins) and the Brier score over all (text, label) pairs [11]. A well-calibrated model is honest about its confidence: if it says 0.8 on 100 (text, label) pairs, about 80 of them should truly have the label.

### 4.5 Explanations

I explain both model types with **word occlusion** [9]: for each word, I delete it and record how much each label's probability drops. Using one method for both models makes the explanations comparable. Here is a real example from my test set, where the true label is hacking. Red means the word pushes toward the true label, blue means it pushes away, and darker means stronger (each line is scaled to its own strongest word):

<div class="expl-example">
<p><b>True label: hacking</b><br>LR: <span style="background:rgba(60,100,230,0.03);padding:1px 3px;border-radius:3px">"sister</span> <span style="background:rgba(220,60,60,0.02);padding:1px 3px;border-radius:3px">site"</span> <span style="background:rgba(220,60,60,0.75);padding:1px 3px;border-radius:3px">hacked,</span> <span style="background:rgba(60,100,230,0.03);padding:1px 3px;border-radius:3px">potentially</span> <span style="background:rgba(60,100,230,0.02);padding:1px 3px;border-radius:3px">exposing</span> <span style="background:rgba(220,60,60,0.09);padding:1px 3px;border-radius:3px">username/pw</span> <span style="background:rgba(60,100,230,0.03);padding:1px 3px;border-radius:3px">for</span> <span style="background:rgba(220,60,60,0.02);padding:1px 3px;border-radius:3px">mu-43.com</span><br>bert-small: <span style="background:rgba(220,60,60,0.02);padding:1px 3px;border-radius:3px">"sister</span> <span style="background:rgba(60,100,230,0.01);padding:1px 3px;border-radius:3px">site"</span> <span style="background:rgba(220,60,60,0.75);padding:1px 3px;border-radius:3px">hacked,</span> <span style="background:rgba(220,60,60,0.00);padding:1px 3px;border-radius:3px">potentially</span> <span style="background:rgba(220,60,60,0.01);padding:1px 3px;border-radius:3px">exposing</span> <span style="background:rgba(60,100,230,0.02);padding:1px 3px;border-radius:3px">username/pw</span> <span style="background:rgba(60,100,230,0.00);padding:1px 3px;border-radius:3px">for</span> <span style="background:rgba(60,100,230,0.01);padding:1px 3px;border-radius:3px">mu-43.com</span></p>
</div>

Both models mark *hacked,* as by far the most important word. The word *potentially* has almost no effect.

I explain 500 test texts with 4 to 60 words (of 957). For each label I rank words by their mean probability drop over texts that truly have that label (words seen at least three times, with common English stop words hidden). I measure agreement between models with the Spearman rank correlation and with the overlap of the top-3 words, compared with the overlap expected by chance. For example, if both models pick *hacked*, *site* and *potentially* as their top 3 for a text, the overlap is 3 of 3. If they share one of the three, it is 1 of 3.

I test **faithfulness** with a deletion test in the spirit of ERASER [10]: I delete the top-3 words of an explanation and measure how far the true label's probability falls, compared with deleting 3 random words. If an explanation really points at the words the model uses, deleting them should hurt much more than deleting random words.

### 4.6 Robustness tests

All tests reuse the thresholds chosen on the clean validation set.

**Years.** In the 245 test texts that contain a year, I delete the years, set them all to 2026, or set them all to 2014. A real example:

- Clean: *In December 2012, Vector relocated its office. In the process, they apparently left behind a laptop containing PII.*
- Years deleted: *In December , Vector relocated its office. ...*
- All years set to 2026: *In December 2026, Vector relocated its office. ...*
- All years set to 2014: *In December 2014, Vector relocated its office. ...*

I also add the prefix 'In 2026.' or 'In 2014.' to **every** test text and measure the change in mean predicted probability. For example, *5k emails and passwords dumped to pastebin from gaming site.* becomes *In 2026. 5k emails and passwords dumped to pastebin from gaming site.* If a model leans on the year, its predictions will move even though nothing about the incident changed.

**Typos.** For 10% or 20% of the words with at least four letters, I swap two letters, drop one or double one. I average three random draws. A real example at a 20% rate:

- Clean: *1200 Usernames and passwords dumped after web site breach. Purported to be part of #OpMarzoNegro. No specific hacking details provided in OSINT.*
- Noisy: *1200 Usernaems and paswsords dumped after web siite breach. Purorted to be part of #OpMarzoNegro. No secific hacking detaiils provided in OSINT.*

**Time.** I report scores by incident year. For the baseline I also compare training on all training texts with training only on texts from 2020 or earlier, and test on the 161 test texts from 2021 or later. This is like studying last decade's incidents and then being asked about this year's.

## 5. Results

### 5.1 Accuracy

| Model | Parameters | Micro-F1 [95% CI] | Macro-F1 [95% CI] | Macro-F1 vs baseline | CPU training time |
|---|---|---|---|---|---|
| TF-IDF + LR (tuned threshold) | n/a | 0.837 [0.818, 0.853] | 0.792 [0.764, 0.815] | baseline | seconds |
| BERT-mini | 11M | 0.835 [0.814, 0.854] | 0.787 [0.755, 0.812] | -0.005 [-0.030, +0.018] | 11.8 min |
| ELECTRA-small | 14M | 0.812 [0.792, 0.831] | 0.751 [0.727, 0.772] | -0.041 [-0.065, -0.016] | 34.0 min |
| BERT-small | 29M | 0.845 [0.825, 0.863] | 0.801 [0.771, 0.825] | +0.009 [-0.014, +0.031] | 39.1 min |

*Table 2. Test results (957 texts), one training seed per model. With the default 0.5 threshold the baseline scores 0.842 micro-F1 and 0.796 macro-F1.*

![Dot plot with 95 percent intervals of micro-F1 and macro-F1 for the TF-IDF baseline and three compact transformers. The intervals overlap strongly.](/assets/cyber-incident-cls/fig2-main-results.png)

*Figure 2. F1 on the test set. Each dot is the score and each line is the 95% bootstrap interval. The intervals overlap strongly.*

Neither BERT-mini nor BERT-small is clearly different from the baseline: the intervals for the macro-F1 difference include zero. ELECTRA-small is clearly worse, but I did not tune its learning rate and its validation score was still improving at the end of training, so this is not a fair ranking of the architectures. For BERT-small the validation macro-F1 also rose in the last epoch (0.783 to 0.794), which suggests that longer training could help.

| Label | Test texts | TF-IDF + LR | BERT-mini | ELECTRA-small | BERT-small |
|---|---|---|---|---|---|
| Hacking | 339 | 0.87 | 0.87 | 0.87 | 0.87 |
| Malware | 99 | 0.73 | 0.71 | 0.68 | 0.74 |
| Social | 69 | 0.61 | 0.59 | 0.41 | 0.60 |
| Misuse | 185 | 0.82 | 0.81 | 0.82 | 0.84 |
| Physical | 132 | 0.82 | 0.86 | 0.83 | 0.86 |
| Error | 269 | 0.89 | 0.88 | 0.89 | 0.90 |

*Table 3. F1 per label on the test set.*

![Grouped bar chart of F1 per label for each model. Social and malware are the hardest labels.](/assets/cyber-incident-cls/fig3-per-label-f1.png)

*Figure 3. F1 per label. Social and malware are the hardest.*

Hacking and error are easy (F1 about 0.87 to 0.90 for all models). Social is the hardest (F1 about 0.6, with only 69 test texts), followed by malware (about 0.7). The transformers score higher on physical (0.86 against 0.82), but I did not test per-label differences, and with 132 test texts they may be within noise.

### 5.2 Calibration

All models are reasonably well calibrated. ECE and Brier scores are 0.020 and 0.048 for the baseline, 0.020 and 0.050 for BERT-mini, 0.012 and 0.051 for ELECTRA-small, and 0.010 and 0.045 for BERT-small. In the reliability diagram the baseline sits below the diagonal between predicted probabilities of 0.1 and 0.5, which means it is somewhat over-confident there: when it says 0.3, the label is present less often than 30% of the time. BERT-small is best on both measures, but I did not compute intervals for them, and the ECE is pooled over all (text, label) pairs, most of which are easy negatives.

![Reliability diagram. All models lie close to the diagonal. The TF-IDF baseline is below it for predicted probabilities between 0.1 and 0.5, meaning it is somewhat over-confident.](/assets/cyber-incident-cls/fig4-reliability.png)

*Figure 4. Reliability diagram on the test set, pooled over all labels.*

### 5.3 Explanations

| Label | Baseline top words | BERT-small top words |
|---|---|---|
| Hacking | ddos, hackers, credentials, hacking, dumped | hackers, hacking, hacked, compromised, attacks |
| Malware | malware, ransomware, attack, computers, hit | malware, ransomware, ransom, hit, care |
| Social | phishing, email, attack, stolen, 2026 | phishing, 2026, ransomware, group, stolen |
| Misuse | insider, trade, secrets, employee, arrested | insider, unauthorized, worked, employee, staff |
| Physical | theft, stolen, skimming, stole, laptop | theft, stolen, skimming, stole, skimmer |
| Error | lost, misconfigured, accidentally, error, dumpster | misconfigured, lost, sending, county, sensitive |

*Table 4. Top-5 words per label by mean occlusion drop (500 test texts).*

Both models use sensible cue words. Two more real examples show how similar and how different they can be. In the first, both models agree on the cue word *hacking*, but BERT-small also marks *breach.* and *Purported*. Notice that the text says *No specific hacking details provided*, so both models react to the keyword even though the sentence is about missing details. This keyword behaviour is what I come back to in the discussion.

<div class="expl-example">
<p><b>True label: hacking</b><br>LR: <span style="background:rgba(60,100,230,0.04);padding:1px 3px;border-radius:3px">1200</span> <span style="background:rgba(220,60,60,0.15);padding:1px 3px;border-radius:3px">Usernames</span> <span style="background:rgba(220,60,60,0.18);padding:1px 3px;border-radius:3px">and</span> <span style="background:rgba(220,60,60,0.26);padding:1px 3px;border-radius:3px">passwords</span> <span style="background:rgba(220,60,60,0.15);padding:1px 3px;border-radius:3px">dumped</span> <span style="background:rgba(60,100,230,0.04);padding:1px 3px;border-radius:3px">after</span> <span style="background:rgba(220,60,60,0.11);padding:1px 3px;border-radius:3px">web</span> <span style="background:rgba(220,60,60,0.17);padding:1px 3px;border-radius:3px">site</span> <span style="background:rgba(220,60,60,0.13);padding:1px 3px;border-radius:3px">breach.</span> <span style="background:rgba(60,100,230,0.08);padding:1px 3px;border-radius:3px">Purported</span> <span style="background:rgba(60,100,230,0.06);padding:1px 3px;border-radius:3px">to</span> <span style="background:rgba(60,100,230,0.06);padding:1px 3px;border-radius:3px">be</span> <span style="background:rgba(60,100,230,0.01);padding:1px 3px;border-radius:3px">part</span> <span style="background:rgba(220,60,60,0.01);padding:1px 3px;border-radius:3px">of</span> <span style="background:rgba(60,100,230,0.00);padding:1px 3px;border-radius:3px">#OpMarzoNegro.</span> <span style="background:rgba(60,100,230,0.04);padding:1px 3px;border-radius:3px">No</span> <span style="background:rgba(60,100,230,0.05);padding:1px 3px;border-radius:3px">specific</span> <span style="background:rgba(220,60,60,0.75);padding:1px 3px;border-radius:3px">hacking</span> <span style="background:rgba(220,60,60,0.06);padding:1px 3px;border-radius:3px">details</span> <span style="background:rgba(220,60,60,0.04);padding:1px 3px;border-radius:3px">provided</span> <span style="background:rgba(60,100,230,0.01);padding:1px 3px;border-radius:3px">in</span> <span style="background:rgba(60,100,230,0.04);padding:1px 3px;border-radius:3px">OSINT.</span><br>bert-small: <span style="background:rgba(60,100,230,0.17);padding:1px 3px;border-radius:3px">1200</span> <span style="background:rgba(220,60,60,0.12);padding:1px 3px;border-radius:3px">Usernames</span> <span style="background:rgba(60,100,230,0.02);padding:1px 3px;border-radius:3px">and</span> <span style="background:rgba(60,100,230,0.33);padding:1px 3px;border-radius:3px">passwords</span> <span style="background:rgba(220,60,60,0.03);padding:1px 3px;border-radius:3px">dumped</span> <span style="background:rgba(220,60,60,0.03);padding:1px 3px;border-radius:3px">after</span> <span style="background:rgba(60,100,230,0.08);padding:1px 3px;border-radius:3px">web</span> <span style="background:rgba(60,100,230,0.09);padding:1px 3px;border-radius:3px">site</span> <span style="background:rgba(220,60,60,0.56);padding:1px 3px;border-radius:3px">breach.</span> <span style="background:rgba(220,60,60,0.49);padding:1px 3px;border-radius:3px">Purported</span> <span style="background:rgba(220,60,60,0.18);padding:1px 3px;border-radius:3px">to</span> <span style="background:rgba(220,60,60,0.01);padding:1px 3px;border-radius:3px">be</span> <span style="background:rgba(220,60,60,0.17);padding:1px 3px;border-radius:3px">part</span> <span style="background:rgba(220,60,60,0.12);padding:1px 3px;border-radius:3px">of</span> <span style="background:rgba(220,60,60,0.01);padding:1px 3px;border-radius:3px">#OpMarzoNegro.</span> <span style="background:rgba(60,100,230,0.03);padding:1px 3px;border-radius:3px">No</span> <span style="background:rgba(60,100,230,0.16);padding:1px 3px;border-radius:3px">specific</span> <span style="background:rgba(220,60,60,0.75);padding:1px 3px;border-radius:3px">hacking</span> <span style="background:rgba(220,60,60,0.09);padding:1px 3px;border-radius:3px">details</span> <span style="background:rgba(60,100,230,0.08);padding:1px 3px;border-radius:3px">provided</span> <span style="background:rgba(60,100,230,0.02);padding:1px 3px;border-radius:3px">in</span> <span style="background:rgba(220,60,60,0.04);padding:1px 3px;border-radius:3px">OSINT.</span></p>
</div>

In the second (true label: error), both models pick *glitch* as the key word:

<div class="expl-example">
<p><b>True label: error</b><br>LR: <span style="background:rgba(60,100,230,0.00);padding:1px 3px;border-radius:3px">129</span> <span style="background:rgba(220,60,60,0.15);padding:1px 3px;border-radius:3px">student's</span> <span style="background:rgba(220,60,60,0.33);padding:1px 3px;border-radius:3px">information</span> <span style="background:rgba(60,100,230,0.05);padding:1px 3px;border-radius:3px">published</span> <span style="background:rgba(220,60,60,0.07);padding:1px 3px;border-radius:3px">on</span> <span style="background:rgba(220,60,60,0.14);padding:1px 3px;border-radius:3px">public</span> <span style="background:rgba(220,60,60,0.01);padding:1px 3px;border-radius:3px">web</span> <span style="background:rgba(60,100,230,0.09);padding:1px 3px;border-radius:3px">site</span> <span style="background:rgba(220,60,60,0.29);padding:1px 3px;border-radius:3px">due</span> <span style="background:rgba(220,60,60,0.06);padding:1px 3px;border-radius:3px">to</span> <span style="background:rgba(60,100,230,0.00);padding:1px 3px;border-radius:3px">a</span> <span style="background:rgba(60,100,230,0.03);padding:1px 3px;border-radius:3px">self-defined</span> <span style="background:rgba(60,100,230,0.13);padding:1px 3px;border-radius:3px">"computer</span> <span style="background:rgba(220,60,60,0.75);padding:1px 3px;border-radius:3px">glitch".</span><br>bert-small: <span style="background:rgba(60,100,230,0.09);padding:1px 3px;border-radius:3px">129</span> <span style="background:rgba(220,60,60,0.06);padding:1px 3px;border-radius:3px">student's</span> <span style="background:rgba(60,100,230,0.04);padding:1px 3px;border-radius:3px">information</span> <span style="background:rgba(220,60,60,0.11);padding:1px 3px;border-radius:3px">published</span> <span style="background:rgba(60,100,230,0.05);padding:1px 3px;border-radius:3px">on</span> <span style="background:rgba(220,60,60,0.02);padding:1px 3px;border-radius:3px">public</span> <span style="background:rgba(60,100,230,0.10);padding:1px 3px;border-radius:3px">web</span> <span style="background:rgba(60,100,230,0.10);padding:1px 3px;border-radius:3px">site</span> <span style="background:rgba(220,60,60,0.10);padding:1px 3px;border-radius:3px">due</span> <span style="background:rgba(60,100,230,0.10);padding:1px 3px;border-radius:3px">to</span> <span style="background:rgba(60,100,230,0.05);padding:1px 3px;border-radius:3px">a</span> <span style="background:rgba(60,100,230,0.01);padding:1px 3px;border-radius:3px">self-defined</span> <span style="background:rgba(60,100,230,0.10);padding:1px 3px;border-radius:3px">"computer</span> <span style="background:rgba(220,60,60,0.75);padding:1px 3px;border-radius:3px">glitch".</span></p>
</div>

Their word rankings agree beyond chance: over 575 text-label pairs the mean Spearman correlation is 0.29 and the top-3 overlap is 0.48, against 0.22 expected by chance. Agreement is highest for physical (top-3 overlap 0.66) and lowest for social (0.39, only 34 texts). For error, the baseline picks direct cues (*lost*, *misconfigured*, *accidentally*) while BERT-small also leans on context words (*county*, *sensitive*). The year *2026* appears among the top social words for both models, which motivated the robustness tests in Section 5.4.

![Bar chart of the overlap between the top-3 words of the baseline and BERT-small per label, compared with the overlap expected by chance. Agreement is above chance for every label.](/assets/cyber-incident-cls/fig5-explanation-agreement.png)

*Figure 5. Share of top-3 words that both models pick, per label, against the share expected by chance.*

| Model tested | Delete top-3 baseline words | Delete top-3 BERT-small words | Delete 3 random words |
|---|---|---|---|
| TF-IDF + LR | 0.411 | 0.264 | 0.067 |
| BERT-small | 0.339 | 0.376 | 0.059 |

*Table 5. Average drop in the true label's probability after deleting words (575 text-label pairs). Larger means more faithful.*

![Bar chart of the average drop in the true label's probability after deleting three words. Words picked by either model hurt far more than random words.](/assets/cyber-incident-cls/fig6-faithfulness.png)

*Figure 6. Faithfulness test. Words chosen by either model hurt far more than random words.*

Both explanations are far more damaging than random deletion (4 to 6 times), so they point at words the models really use. The baseline's words hurt BERT-small almost as much (0.339) as BERT-small's own words (0.376). This fits the idea that BERT-small learned many of the same keywords as the baseline, which would also explain their similar accuracy.

### 5.4 Robustness

**Years.** Editing years has little effect on classification. On the 245 test texts that contain a year, all changes in macro-F1 are within 0.01 and every interval includes zero (Table 6).

| Change applied to years | TF-IDF + LR | BERT-small |
|---|---|---|
| Deleted | -0.002 [-0.017, +0.010] | -0.003 [-0.029, +0.021] |
| All set to 2026 | -0.010 [-0.027, +0.005] | -0.005 [-0.016, +0.005] |
| All set to 2014 | +0.004 [-0.007, +0.015] | -0.001 [-0.026, +0.023] |

*Table 6. Change in macro-F1 (95% interval) on the 245 test texts with a year. Clean macro-F1 on these texts is 0.765 (baseline) and 0.762 (BERT-small).*

The insertion test shows what the models learned about 2026. Adding 'In 2026.' to every text raises the mean predicted probability of hacking by 6.3 points (baseline) and 5.8 points (BERT-small), and lowers error by 3.0 and 2.9 points. Misuse falls by 3.5 and 0.9 points, and social changes by +0.3 and +2.0 points. So the year works as a marker of era (recent incidents are mostly hacking), not as a cue for social engineering, although BERT-small shows a small social effect. Adding 'In 2014.' moves the baseline in the opposite direction (hacking -1.7, misuse +2.0, physical +1.4 points) and barely moves BERT-small (largest change 0.5 points).

![Two bar charts. Adding In 2026 to every text raises the predicted probability of hacking by about 6 points and lowers error and misuse. Adding In 2014 moves the baseline the other way and barely moves BERT-small.](/assets/cyber-incident-cls/fig7-year-insertion.png)

*Figure 7. Change in mean predicted probability (in percentage points) after adding a year to the start of every test text.*

**Typos.** At a 10% word rate, macro-F1 falls by 0.019 for the baseline (0.792 to 0.773) and by 0.014 for BERT-small (0.801 to 0.787). At 20% it falls by 0.034 (0.792 to 0.758) and 0.027 (0.801 to 0.774). Both models degrade gently and the difference between them is small. I did not compute intervals for it.

![Line chart of macro-F1 against the share of words with typos. Both models lose a small amount of macro-F1 as typos increase, at a similar rate.](/assets/cyber-incident-cls/fig8-typos.png)

*Figure 8. Macro-F1 as the share of words with typos grows.*

**Time.** Both models score higher on newer incidents (Table 7), probably because newer incidents are mostly hacking, which is easy.

| Incident year | Test texts | Baseline macro-F1 | BERT-small macro-F1 |
|---|---|---|---|
| 2017 or earlier | 674 | 0.762 | 0.778 |
| 2018 to 2022 | 155 | 0.809 | 0.803 |
| 2023 or later | 128 | 0.830 | 0.811 |

*Table 7. Scores by incident year on the random-split test set (every era was seen in training).*

When the baseline is trained only on texts from 2020 or earlier, its macro-F1 on the 161 newer test texts drops from 0.817 to 0.727 (change -0.090, 95% interval -0.167 to +0.018; micro-F1 0.866 to 0.734). The drop is large, but the interval includes zero, so I treat it as suggestive.

![Left: macro-F1 by incident year for both models, higher for newer incidents. Right: the baseline trained only on incidents up to 2020 scores lower on 2021-or-later incidents than the baseline trained on all years.](/assets/cyber-incident-cls/fig9-time-shift.png)

*Figure 9. (a) Macro-F1 by incident year. (b) The baseline on incidents from 2021 or later, trained on all years or only up to 2020.*

## 6. Discussion

**Do we need transformers here?** On this task and at this scale I find no clear evidence that we do. The best compact transformer matches the baseline within noise, while the baseline trains in seconds instead of tens of minutes and can be inspected directly through its coefficients. The explanations suggest a reason: both models rely on many of the same cue words, such as *hacked* for hacking, *ransomware* for malware, *phishing* for social, *stolen* for physical and *insider* for misuse. VCDB summaries are short and keyword-rich, so a linear model over words can capture most of the signal. This is a hypothesis, not a proven cause.

**How this relates to other work.** MineBERT [7] reports large gains over a Random Forest on a much larger corpus with jargon and ambiguous words, and a hospital study [8] reports gains over a TF-IDF baseline on 617 reports. My result differs. I did not test why, but possible reasons include the domain, the language, the size of the models, and how strong the baseline is. Mine uses bigrams, class weights and a tuned regularisation strength, and I only tested compact transformers.

**What transformers may add.** BERT-small has the best calibration (ECE 0.010 against 0.020) and the best Brier score, and its error explanations lean more on context words. I did not test whether these differences are reliable. Next I would repeat each model with 3 to 5 seeds, tune the learning rate (especially for ELECTRA-small), run a full temporal split for the transformers, and test a cybersecurity-specific model such as SecureBERT [4] on a GPU.

**Practical lessons.** The main risk is drift: the mix of incident types changes strongly over time, and years in the text carry this signal. A deployed classifier should be monitored and retrained on recent incidents. Exact duplicates (one text appeared 747 times) can inflate scores, so incident corpora should be de-duplicated before splitting.

## 7. Limitations

- One training seed per model. Intervals reflect test-set sampling only, not seed-to-seed variation.
- Hyperparameters were not tuned, and ELECTRA-small in particular may be under-trained at its learning rate.
- Only compact models (up to 29M parameters) were tested. Results may not transfer to larger or domain-specific models such as SecureBERT [4].
- Labels are VERIS action types, not pure attack labels, and summaries and labels do not always line up. For example, the test set contains *A large amount of information was leaked in a hacking breach of Taipei city computers.* with only the malware label. The label may come from details that are not in the summary, but it shows that the text alone does not always determine the label.
- VCDB is a selected sample (the maintainers choose healthcare cases deliberately), and reporting practices change over time.
- Only exact duplicates were removed. Near-duplicates (templated texts) remain.
- Texts were cut at 128 tokens.
- Explanations cover 500 of 957 test texts (4 to 60 words). Occlusion shows what a model relies on, not what causes a label, and deleting words creates unnatural text.
- The time-shift test covers the baseline only, with 161 texts, on a random split. A full temporal split is future work.
- The ECE is pooled over labels and has no interval.
- I did not ask human judges whether the highlighted words make sense. The faithfulness test shows which words the models use, not whether those words are good reasons.

## 8. Reproducibility

The data snapshot is pinned (commit `9fab77d0493d542b4544bc2526341389d9e19f74`). Seeds are fixed (split seed 42, model seed 0). Steps 1 and 2 (data, split and baseline) gave identical numbers on two separate machines. Predictions, model weights and result tables are saved after each step. The notebooks run on a Colab CPU runtime, and training took about 85 minutes in total.

| Notebook | What it does |
|---|---|
| `vcdb_paper_notebook_steps1to3.ipynb` | Data, split, baseline and the three transformers |
| `vcdb_step4_stats.ipynb` | Confidence intervals and calibration |
| `vcdb_step5_explanations.ipynb` | Word occlusion, agreement and faithfulness |
| `vcdb_step6_robustness.ipynb` | Years, typos and time shift |
| `vcdb_step7_figures.ipynb` | All figures in this post |

[GitHub link, Colab links and library versions.](https://github.com/mzwae/transformers-text-classification-using-bert) VCDB is released under CC BY-SA 4.0. Derived data that I share keeps the same licence and credits Verizon.

## 9. Conclusion

On short incident summaries from VCDB, compact fine-tuned transformers match a TF-IDF baseline in accuracy, and they rely on many of the same cue words. Both are somewhat robust to typos and to edits of years, but the strong drift in incident types over time is a real risk for deployment. I provide a cheap, fully reproducible pipeline so that others can test larger models, more seeds and true temporal splits.

## References

[1] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, Minneapolis, MN, USA, Jun. 2019, pp. 4171-4186. doi: [10.18653/v1/N19-1423](https://doi.org/10.18653/v1/N19-1423).

[2] Verizon, "VERIS Community Database (VCDB)," GitHub repository, commit 9fab77d, Nov. 2026. [Online]. Available: [https://github.com/vz-risk/VCDB](https://github.com/vz-risk/VCDB) (no DOI)

[3] A. J. Ochoa and M. A. Finlayson, "POSTER: Analysis and parsing of unstructured cyber-security incident data," in *Proc. ACM Conf. Security and Privacy in Wireless and Mobile Networks (WiSec)*, Miami, FL, USA, May 2019, pp. 345-346. doi: [10.1145/3317549.3326324](https://doi.org/10.1145/3317549.3326324).

[4] E. Aghaei, X. Niu, W. Shadid, and E. Al-Shaer, "SecureBERT: A domain-specific language model for cybersecurity," arXiv:2204.02685, 2022. doi: [10.48550/arXiv.2204.02685](https://doi.org/10.48550/arXiv.2204.02685).

[5] I. Turc, M.-W. Chang, K. Lee, and K. Toutanova, "Well-read students learn better: On the importance of pre-training compact models," arXiv:1908.08962, 2019. doi: [10.48550/arXiv.1908.08962](https://doi.org/10.48550/arXiv.1908.08962).

[6] K. Clark, M.-T. Luong, Q. V. Le, and C. D. Manning, "ELECTRA: Pre-training text encoders as discriminators rather than generators," in *Proc. ICLR*, 2020. arXiv:2003.10555. doi: [10.48550/arXiv.2003.10555](https://doi.org/10.48550/arXiv.2003.10555).

[7] R. Pothina and R. Ganguli, "Contextual representation in NLP to improve success in accident classification of mine safety narratives," *Minerals*, vol. 13, no. 6, Art. no. 770, Jun. 2023. doi: [10.3390/min13060770](https://doi.org/10.3390/min13060770).

[8] C. R. Hölzing, P. Meybohm, O. Happel, P. Kranke, and C. Meynhardt, "Transformer models enhance explainable risk categorization of incidents compared to TF-IDF baselines," *AI*, vol. 6, no. 9, Art. no. 223, Sep. 2025. doi: [10.3390/ai6090223](https://doi.org/10.3390/ai6090223).

[9] M. D. Zeiler and R. Fergus, "Visualizing and understanding convolutional networks," in *Computer Vision, ECCV 2014*, Lecture Notes in Computer Science, vol. 8689. Cham, Switzerland: Springer, 2014, pp. 818-833. doi: [10.1007/978-3-319-10590-1_53](https://doi.org/10.1007/978-3-319-10590-1_53).

[10] J. DeYoung et al., "ERASER: A benchmark to evaluate rationalized NLP models," in *Proc. ACL*, Online, Jul. 2020, pp. 4443-4458. doi: [10.18653/v1/2020.acl-main.408](https://doi.org/10.18653/v1/2020.acl-main.408).

[11] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, PMLR vol. 70, 2017, pp. 1321-1330. [Online]. Available: [https://proceedings.mlr.press/v70/guo17a.html](https://proceedings.mlr.press/v70/guo17a.html). arXiv doi: [10.48550/arXiv.1706.04599](https://doi.org/10.48550/arXiv.1706.04599).

[12] K. Sechidis, G. Tsoumakas, and I. Vlahavas, "On the stratification of multi-label data," in *Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2011)*, Lecture Notes in Computer Science, vol. 6913. Berlin, Germany: Springer, 2011. doi: [10.1007/978-3-642-23808-6_10](https://doi.org/10.1007/978-3-642-23808-6_10).

[13] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, no. 85, pp. 2825-2830, 2011. [Online]. Available: [https://jmlr.org/papers/v12/pedregosa11a.html](https://jmlr.org/papers/v12/pedregosa11a.html) (no journal DOI; arXiv version: arXiv:1201.0490)

[14] T. Wolf et al., "Transformers: State-of-the-art natural language processing," in *Proc. EMNLP: System Demonstrations*, Online, Oct. 2020, pp. 38-45. doi: [10.18653/v1/2020.emnlp-demos.6](https://doi.org/10.18653/v1/2020.emnlp-demos.6).
