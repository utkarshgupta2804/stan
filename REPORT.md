# Multilingual Speech-to-Text Pipeline — Final Report

**Languages:** Hindi · English · Kannada · Tamil  **Primary model:** OpenAI Whisper large-v3 (open-source, base model, no fine-tuning) via `faster-whisper`
**Notebook:** `Multilingual_STT_Pipeline.ipynb` (Google Colab, T4 GPU)  **Colab link:** _<paste shared link>_

> **How to read the numbers.** Every metric in this report comes from the notebook run. Section 21 of the notebook writes them to `outputs/report_results.md`, and the tables marked **[from notebook]** below are filled from that file. Prices are labelled assumptions with their sources, so they can be checked again before a decision is made.

---

## 1. Steps followed

1. **Model research and selection** (notebook §01): compared six open-source ASR families on language coverage, language detection, timestamps, licence and hardware needs.
2. **Data collection** (§04): Google FLEURS (CC-BY-4.0), with **dev** clips (5 per language) used for tuning and **test** clips (15 per language) used for reporting. Every clip also has a **noisy** copy (white noise, 10 dB SNR), and §14 adds an SNR sweep (20/10/5/0 dB) and roughly 1–2 minute long-form recordings.
3. **Preprocessing** (§06): decode any format (soundfile / FFmpeg), mono, 16 kHz `soxr_hq` resampling, validation (empty / corrupt / silent / too short), quality report, peak normalisation, and optional denoising.
4. **Pipeline** (§07–§11): model loading with a GPU→CPU fallback chain, automatic language detection with an explicit unsupported-language policy, decoding with Silero VAD and word timestamps, timestamp validation, confidence flags, and JSON/TXT/SRT/CSV export. There is also an upload widget.
5. **Evaluation** (§12): language-aware normalisation (NFC, native digits, punctuation, ZWJ), WER/CER (pooled and macro), sentence accuracy, LID accuracy, script fidelity, latency and RTF.
6. **Configuration experiments** (§13): one factor at a time on dev (beam size, VAD, denoise, temperature fallback, LID policy, normalisation, INT8, large-v3-turbo, and an oracle-language upper bound). The best configuration was then confirmed on test.
7. **Robustness, benchmarking and Gemini comparison** (§14–§16), followed by the dashboard, error analysis and the production design (§17–§20).

## 2. Models tested and why Whisper large-v3 was selected

| | Whisper large-v3 | large-v3-turbo | IndicWhisper | IndicConformer | SeamlessM4T v2 | MMS-1b-all |
|---|---|---|---|---|---|---|
| hi/en/kn/ta in one model | ✅ | ✅ | ❌ per-language | ❌ no English | ✅ | via adapters |
| Automatic LID | ✅ built in | ✅ | ❌ | ❌ | ❌ | separate model |
| Word timestamps | ✅ | ✅ | segment | extra work | ❌ | forced alignment |
| Size | 1.55 B | 0.81 B | Whisper-sized | ~0.6 B | ~2.3 B | ~1 B |
| Licence | MIT | MIT | check repo | check card | CC-BY-NC | CC-BY-NC |
| Tested in notebook | ✅ primary | ✅ dev (Exp. G) | — | — | — | — |

**Justification.**
- **Accuracy:** Indic-specific models probably beat Whisper on Kannada and Tamil. Whisper's training data for those languages is small. We measured this weakness instead of assuming it (see §3).
- **Language support:** Whisper is the only candidate that covers all four languages with automatic LID and timestamps in one permissively licensed model.
- **Inference speed:** CTranslate2 FP16 keeps a T4 well below real time. Turbo is faster but loses accuracy on low-resource languages (Exp. G).
- **Size:** it fits a free Colab T4.

The trade-off is that one model covers every requirement, and Indic accuracy is left to routing or fine-tuning (§5, §7).

## 3. Evaluation results **[from notebook]**

**Definition of "best":** the lowest **macro-averaged CER** across languages, with WER, LID accuracy and latency reported alongside it. CER is the primary metric because whitespace WER over-penalises agglutinative Kannada and Tamil.

| Language | Samples | WER % | CER % | LID acc % | Avg latency (s) | RTF |
|---|---:|---:|---:|---:|---:|---:|
| Hindi | | | | | | |
| English | | | | | | |
| Kannada | | | | | | |
| Tamil | | | | | | |
| Overall (pooled) | | | | | | |
| Macro avg | | | | | | |

**Configuration experiments (dev):** _paste table_. **Selected configuration:** _name and why_.
**Where the model struggles:** use the error categories, the LID confusion matrix, the clean-vs-noisy and SNR-sweep results, and the worst-example table from notebook §14/§18. Typical failure modes to check for are:
- Hindi detected as Urdu (written in Urdu script),
- higher error on Kannada and Tamil,
- hallucinated or repeated text at 0–5 dB SNR,
- errors with numbers and proper nouns.

**Not measurable with this data, stated openly:**
- **Accent:** FLEURS has no accent labels.
- **Code-mixing:** FLEURS has no code-mixed speech. The notebook has a hook for user-supplied Hinglish clips.

## 4. Platform / cost comparison: Gemini vs self-hosted

**Method.**
- **Self-hosted cost per audio minute** = measured effective RTF × 60/3600 × GPU $/hour ÷ utilisation (assumed 60%).
- **Gemini cost** = measured tokens × the published per-token price. If no API key is available, the notebook shows a clearly labelled estimate (32 audio tokens per second).
- **The fine-tuned model has the same inference cost as the base model.** Fine-tuning does not change the architecture. It only adds a one-off training cost (assumed 40 A100-hours), shown amortised over 12 months.

| Metric | Open-source (Whisper large-v3, self-hosted) | Gemini (`gemini-2.5-flash`) |
|---|---|---|
| Hindi / English / Kannada / Tamil WER | | |
| Macro CER | | |
| LID accuracy | | |
| Avg latency per clip | | |
| Cost per audio minute | | |
| Deployment control | Full; data stays in-house | Managed; provider sets versions and prices |
| Infrastructure | GPU workers to operate | None; quotas and network latency |

**At scale [from notebook §16]:** _paste the cost-at-scale table (10k / 100k / 1M / 10M min/month; Gemini vs self-hosted autoscaled vs always-on vs fine-tuned)_.
*The comparison excludes engineering and ops time, storage, egress and redundancy.*

Prices assumed in the notebook (verify before quoting):
- **Gemini 2.5 Flash:** $1.00 per 1M audio input tokens and $2.50 per 1M output tokens ([pricing](https://ai.google.dev/gemini-api/docs/pricing)).
- **Cloud GPUs:** T4 about $0.35/h, L4 about $0.71/h, A100-40GB about $3.67/h (approximate on-demand list prices).

## 5. Fine-tuning plan (report only, not run in the notebook)

**Which parameters matter most, and why**

| Component | Fine-tune? | Reason |
|---|---|---|
| **Decoder self- and cross-attention + feed-forward** | ✅ main target | Most Kannada and Tamil errors are in spelling, morphology and script (the language-model side). Whisper's byte-level BPE splits Indic words into many tokens, and the decoder has to learn these sequences. |
| **Upper encoder layers (last ~8 of 32)** | ✅ (LoRA) | Adapt the acoustics to Indian accents, recording channels and noise. Lower layers learn general acoustic features and should stay frozen. |
| **Lower encoder layers + convolutional front-end** | ❄️ freeze | They are general-purpose, and freezing them keeps robustness and saves memory. |
| **Token embeddings / output projection** | ❄️ freeze (tied) | The vocabulary stays the same, and changing it would break other languages. |
| **Language and timestamp tokens** | keep in the training targets | Train with the correct `<|hi|>/<|kn|>/<|ta|>/<|en|>` token, so LID and timestamp prediction don't degrade. Keep timestamps on in about 50% of samples. |

**Recommended strategy: LoRA** (rank 32, alpha 64, dropout 0.05) on the `q, k, v, out` projections of decoder self- and cross-attention and of the upper encoder layers. That trains about 1–2% of the parameters and gets close to full fine-tuning quality at a fraction of the memory.

Suggested training settings:
- Learning rate around 1e-4 for LoRA, or 1e-5 for full fine-tuning.
- 500 warm-up steps and an effective batch of 64.
- bf16 with gradient checkpointing.
- SpecAugment, plus noise and reverb augmentation.
- 5–10k steps, with early stopping on **per-language dev CER**.

**Mix in about 20% English and general multilingual data** to prevent catastrophic forgetting (watch English WER as a regression check).

**Alternatives:**
- **Full fine-tune:** highest ceiling, but it needs a high-memory GPU and carries a forgetting risk.
- **Decoder-only fine-tune:** cheaper, and helps spelling and script, but adapts less to accent and noise.
- **Per-language LoRA adapters:** swapped in after LID, which combines routing and fine-tuning.
- **Fine-tuning turbo:** cheaper and faster inference, but it starts from a weaker base.

**Sample datasets**
1. **AI4Bharat IndicVoices:** large, natural and conversational, collected across many Indian districts. It covers Hindi, Kannada and Tamil, among others. This makes it the best data for accent and conversational robustness.
2. **AI4Bharat Kathbath:** read speech in 12 Indian languages, including Hindi, Kannada and Tamil, with a clean and noisy test split.
For **English**, use Indian-accented English (for example AI4Bharat **Svarah** for evaluation, and the Indian-accent portion of Mozilla Common Voice English for training).

**Platform**

| Platform | GPU availability | Cost | Ease | Verdict |
|---|---|---|---|---|
| Google Colab Pro/Pro+ | A100/L4 sometimes, not guaranteed; sessions time out | Low (subscription + compute units) | Easiest | Fine for prototyping LoRA, risky for long runs |
| Kaggle | Free 2×T4 / P100, weekly quota | Free | Easy | Too little memory and time for large-v3 |
| **GPU clouds (RunPod / Lambda / similar)** | A100-80GB / H100 on demand | Low per hour, pay as you go | Moderate (Docker + SSH) | **Recommended**: one A100-80GB is enough for LoRA on large-v3 |
| GCP Vertex AI / AWS SageMaker | Reliable, enterprise | Higher | Managed pipelines, IAM, data governance | Best for a team or regulated production |

## 6. Alternative approaches explored

| Alternative | Why it could beat the baseline | Trade-off |
|---|---|---|
| **Language routing** (Whisper LID → Indic model for hi/kn/ta) | Indic models are trained on far more Indian speech. The oracle-LID experiment measures how much error remains once LID is perfect. | Two or more models to host. A wrong LID decision now sends audio to a model that can't output the right language. |
| **Ensemble / ROVER** | Whisper (seq2seq) and CTC models make uncorrelated errors, so voting or agreement improves reliability. Agreement also gives a free confidence signal. | N× compute and latency. ROVER needs three or more systems. |
| **Pre-processing** (VAD, denoise, normalisation, chunking, per-segment LID) | VAD cuts hallucinations on silence. Per-segment LID handles code-mixing. | Denoising can *remove* speech cues. Measured in Exp. D. |
| **Post-processing** (punctuation, inverse text normalisation, hotwords, confidence-based review) | Fixes formatting and domain terms. `needs_review` sends hard cases to people. | Extra components. Over-biasing with hotwords causes insertions. |
| **Fine-tuning variants** | See §5 | Cost versus accuracy versus forgetting |
| **Deployment**: queue + GPU workers, batched long-form inference, serverless GPU, CPU INT8 | Batching raises throughput (measured in §15). Serverless removes idle cost. | Cold starts, operational complexity |

Notebook §19–§20 has the details, including a Mermaid architecture diagram: API gateway, then FastAPI upload, object storage, queue, autoscaled GPU workers, result store, and monitoring with retries and a dead-letter queue.

## 7. Final recommendation

_Fill in from the measured results:_
- **Accuracy:** if Kannada/Tamil CER ≫ Hindi/English CER, keep Whisper large-v3 for LID and English, and move to **LoRA fine-tuning on IndicVoices + Kathbath**, or route to an Indic model, for hi/kn/ta.
- **Platform:** choose using the cost-at-scale table. At low or spiky volume, Gemini avoids paying for idle GPUs. At sustained high volume, or when data control matters, self-hosted faster-whisper on queue-based GPU workers is cheaper per minute.

## 8. Known limitations
- The noise is synthetic white noise, not real far-field or babble noise.
- There are no accent labels and no code-mixed data in FLEURS.
- Speaker leakage between dev and test can't be checked, because FLEURS has no speaker IDs.
- FLEURS is read Wikipedia-style speech, so conversational speech is under-represented.
- The test set has 25 clips per language per condition, so differences of a few CER points are within noise.
- Costs depend on the assumed prices listed above.
