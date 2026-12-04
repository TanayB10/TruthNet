# TruthNet — Enhanced Hybrid Fact-Checking for Believable Fake News Detection

TruthNet is an interpretable, multi-stage fake news detection and fact-checking framework developed as a final-year capstone project at **PES University, Bengaluru, India**, and published/presented at the **11th International Conference on Information and Communication Technology for Intelligent Systems (ICTIS 2026)**.

> **Published Paper:** *Enhanced Hybrid Fact-Checking for Believable Fake News Detection*  
> **Authors:** Tanay Balakrishna, Vishal Kumar Rahul, Yugabharathi E, Samanvi P, and Vinay Joshi  
> **Conference Session:** [ICTIS 2026 Program Page (Virtual Room A)](https://11thictisthailand.sched.com/event/2KLh4/enhanced-hybrid-fact-checking-for-believable-fake-news-detection)  
> **Proceedings:** Springer *Lecture Notes in Networks and Systems (LNNS)* — *ICT for Intelligent Systems: Proceedings of ICTIS 2026, Volume 7* (ISBN: `978-3-032-38852-0`)

---

## Overview

Many automated fake news classifiers rely heavily on surface-level stylistic cues and struggle when false articles are written fluently in a professional journalistic style ("believable fake news"). TruthNet addresses this by unifying deep contextual modeling, adversarial robustness, rule-based plausibility screening, external claim-level web verification, and non-linear ensemble fusion into a single pipeline.

### System Architecture

1. **Deep Contextual Encoder (`BertLSTMWithSubjectAdv`)**
   - Uses pre-trained `bert-base-uncased` token embeddings (`max_length=128`) passed into a bidirectional LSTM (`hidden_size=128`) concatenated with a learned `32`-dimensional subject embedding.
2. **Adversarial Robustness**
   - Trained with Fast Gradient Sign Method (FGSM) perturbations ($\epsilon$ scheduled from `0.005` to `0.02`) and controlled Gaussian embedding noise to resist paraphrasing and stylistic manipulation.
3. **Heuristic & Impossibility Screening (`LLMEarlyScreener`, `EnhancedContentAnalyzer`)**
   - Detects high-risk linguistic red flags (excessive capitalization/punctuation, sensationalism, conspiracy framing) and domain-specific impossible claims (biological, medical, physical, technological, and economic impossibilities).
4. **Claim-Level External Web Verification (`EnhancedWebVerifier`)**
   - Extracts verification queries from the title and key sentences, queries Google News RSS (quoted and unquoted), and scores support against trusted journalistic and scientific domains (e.g., Reuters, AP, BBC, NASA, Nature, WHO, CDC).
5. **XGBoost Ensemble Meta-Classifier (`xgb_fact_checker_ensemble.json`)**
   - Combines five heterogeneous signals $\mathbf{x} = [p_{dl},\ s_{imp},\ s_{claim},\ s_{web},\ s_{cred}]$ using a regularized XGBoost binary logistic classifier (`100` trees) for interpretable final assessment.

---

## Experimental Results (ICTIS 2026)

| Evaluation Setting | Result |
| --- | --- |
| Adversarial BERT–BiLSTM (8,980 Kaggle test articles) | **99.84%** accuracy |
| XGBoost Ensemble Meta-Classifier | **96.84%** accuracy, **0.97** Precision / Recall / F1 (vs. 73.7% rule-based, 74.0% Logistic Regression) |
| Curated Believable Fake News Subset (50 articles) | **98%–100%** recall |
| Real-World News Evaluation (trusted publishers) | **92.3%–96.0%** accuracy |
| Out-of-Distribution / Obviously Fake Analysis | **54.9%–58.8%** accuracy (highlights need for broader commonsense & multimodal grounding) |

---

## Repository Structure

```text
TruthNet-GitHub/
├── app.py                              # Flask web server & ImprovedHybridFactChecker pipeline
├── index.html                          # Standalone frontend interface
├── xgb_fact_checker_ensemble.json      # Trained XGBoost ensemble meta-classifier (100 trees)
├── notebooks/
│   └── trial-bertlstm (3).ipynb        # Model training, FGSM adversarial learning, XGBoost & evaluation
├── paper/
│   └── 124-ICTIS 2026.pdf              # Published ICTIS 2026 conference paper
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes large model binaries (>100 MB) and sensitive files
└── README.md
```

---

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generating the Model Files

Pre-trained model binaries (`.pth` and `.pkl`) are **intentionally excluded** from this repository (and ignored via `.gitignore`) because each training run of the notebook generates its own model checkpoints:
- `best_adversarial_model.pth` — Adversarial `BertLSTMWithSubjectAdv` PyTorch checkpoint
- `final_factcheck_pipeline.pkl` — Serialized `ImprovedHybridFactChecker` pipeline loaded by `app.py`

Before running `app.py`, execute `notebooks/trial-bertlstm (3).ipynb` on the Kaggle Fake and Real News dataset to train and export `best_adversarial_model.pth` and `final_factcheck_pipeline.pkl` into the repository root.

### 3. Run the Flask Application

```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

---

## Future Work: Multimodal Extension (Video, Image, and Voice Analysis)

While the current TruthNet pipeline verifies **text-based news articles**, modern disinformation increasingly spreads across rich multimedia formats. This project can be extended into a **multimodal fact-checking platform** by adding:

1. **Image Analysis**
   - Detect manipulated, AI-generated, or out-of-context images using vision encoders (e.g., CLIP / ViT) and ELA/deepfake artifact detectors.
   - Extract embedded text from screenshots, memes, and infographics via **OCR**, then feed the extracted claims directly into TruthNet's claim verification and web-grounding pipeline.
   - Perform reverse-image/metadata consistency checks against trusted news archives.
2. **Video Analysis**
   - Sample keyframes and inspect spatiotemporal consistency to detect deepfake faces, lip-sync tampering, and spliced footage.
   - Extract captions, on-screen chyrons, and spoken transcripts to cross-check video narratives against external trusted sources.
3. **Voice & Audio Analysis**
   - Transcribe spoken news clips, podcasts, and viral voice notes using Automatic Speech Recognition (ASR, e.g., Whisper) so spoken claims can be verified by the existing BERT–BiLSTM + XGBoost + web-verification pipeline.
   - Add synthetic speech / voice-cloning detection (e.g., spectrogram CNNs or self-supervised audio models like Wav2Vec 2.0) to flag AI-generated audio impersonations.
4. **Cross-Modal Fusion**
   - Extend the XGBoost meta-classifier feature vector with image, video, and audio authenticity scores plus text–media semantic alignment scores (detecting mismatches between a real image/clip and a fabricated caption or voiceover).

---

## Citation

If you use this codebase or reference this work, please cite the ICTIS 2026 paper:

```bibtex
@inproceedings{balakrishna2026truthnet,
  title     = {Enhanced Hybrid Fact-Checking for Believable Fake News Detection},
  author    = {Balakrishna, Tanay and Rahul, Vishal Kumar and Yugabharathi, E and Samanvi, P and Joshi, Vinay},
  booktitle = {Proceedings of the 11th International Conference on Information and Communication Technology for Intelligent Systems (ICTIS 2026)},
  series    = {Lecture Notes in Networks and Systems},
  publisher = {Springer},
  year      = {2026}
}
```
