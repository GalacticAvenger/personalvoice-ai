# PersonalVoice: Fine-Tuning LLMs for Authentic Personal Writing Style

**Industrial AI Applications - Spring 2026 Semester Project**

---

## 1. Background and Motivation

Large language models (LLMs) like GPT-4, Claude, and Llama have demonstrated remarkable capabilities in text generation, yet organizations struggle to realize value from AI writing tools. Recent research reveals that 86% of marketers edit AI-generated content before publication, and 71% of publishers report that AI drafts require major editing before use—indicating that current AI writing tools fail to produce authentic, publication-ready text in individual voices.

This **authenticity gap** represents a fundamental barrier to AI adoption: while base LLMs excel at general knowledge tasks, they produce text in a uniform, recognizable style that lacks individual voice. Research on AI-generated speech and text consistently finds that synthetic output is perceived as "robotic, emotionless, and lacking personality" compared to human-generated content. Users reject AI assistance not because it's incorrect, but because it doesn't sound like *them*. A marketing professional needs emails that match their conversational tone; a researcher needs academic writing that reflects their analytical style; a business executive needs communications aligned with their leadership voice.

Current approaches fail to address this problem:
- **Prompt engineering** requires constant manual refinement and produces inconsistent results
- **RAG (Retrieval-Augmented Generation)** can inject content but doesn't capture stylistic patterns
- **Generic chatbots** optimize for average users, not individual authenticity

This project proposes **PersonalVoice**, a system that fine-tunes LLMs on individual writing samples to produce text that authentically matches personal style. By adapting model parameters to individual linguistic patterns—sentence structure, vocabulary choices, formality levels, humor, and rhetorical habits—PersonalVoice enables AI assistance that feels genuinely personal rather than artificially generated.

**Real-world applications include:**
- **Professional productivity:** Drafting emails, reports, and presentations in one's authentic voice
- **Content creation:** Writers and creators maintaining consistent voice across platforms
- **Accessibility:** Helping individuals with writing disabilities express themselves authentically
- **Multilingual communication:** Preserving personal style across languages

This project leverages recent advances in parameter-efficient fine-tuning (QLoRA) to make personalized models practical on consumer hardware, democratizing technology previously available only to large enterprises.

---

## 2. Specific Aims and Timeline

**Overall Goal:** Build an end-to-end system that ingests personal writing samples, fine-tunes an LLM to match individual style, and generates authentic-sounding text for new contexts.

### Aim 1: Data Pipeline and Preprocessing (Weeks 1-3) ✅
**Status: Completed**

- ✅ Implement Google Drive API integration for automated document ingestion
- ✅ Build Gmail Takeout (.mbox) parser for email data extraction
- ✅ Develop preprocessing pipeline with TF-IDF deduplication and spaCy NER anonymization
- ✅ Create instruction-following dataset in Alpaca format (600 examples generated)

**Deliverable:** Cleaned dataset of 296 unique text samples (89,282 words) with train/test split

### Aim 2: Model Selection and Training Infrastructure (Weeks 4-5)
**Target: March 13-27**

- Research and benchmark candidate models for style fine-tuning (Qwen 2.5, Llama 3.1, Mistral)
- Set up AWS training environment (g4dn.xlarge GPU instance)
- Configure QLoRA training pipeline with gradient checkpointing and memory optimization
- Implement experiment tracking (config management, checkpoint saving, loss curves)

**Deliverable:** Reproducible training infrastructure ready for experimentation

### Aim 3: Fine-Tuning and Optimization (Weeks 6-8)
**Target: March 27 - April 10**

- Train base model using QLoRA (LoRA rank 64, 2 epochs, learning rate 1.5e-4)
- Conduct hyperparameter sweep across learning rates, LoRA ranks, and training durations
- Perform ablation studies: (a) training data size, (b) instruction diversity, (c) adapter layers
- Optimize inference latency and memory footprint

**Deliverable:** Fine-tuned model adapters achieving <15% perplexity gap vs. human-written text

### Aim 4: Evaluation and Analysis (Weeks 9-10)
**Target: April 10-24**

- **Quantitative metrics:** Perplexity, BLEU score, style similarity (sentence embedding cosine distance)
- **Qualitative evaluation:** Blind A/B testing with 3-5 human raters comparing generated vs. original text
- **Ablation analysis:** Impact of training data volume, fine-tuning duration, and LoRA configuration
- **Error analysis:** Identify failure modes (context drift, repetition, hallucination)

**Deliverable:** Comprehensive evaluation report demonstrating measurable style matching

### Aim 5: Final Presentation and Documentation (Week 11)
**Target: April 24-30**

- Prepare live demo showcasing text generation in personal style
- Create final report with architecture diagrams, evaluation results, and code repository
- Present findings and discuss future work (RAG integration, multi-persona models)

**Deliverable:** Final presentation and GitHub repository with reproducible pipeline

---

## 3. Appendix: Technical Implementation Details

### 3.1 System Architecture Overview

The PersonalVoice system consists of six main components that transform raw personal writing into a fine-tuned language model:

```
┌──────────────────────────────────────────────────────────────────┐
│                     PersonalVoice Pipeline                        │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  [1] Data Ingestion (Aim 1)                                      │
│   ├─ Google Drive API (OAuth2) → Essays/Documents               │
│   ├─ Gmail Takeout Parser (.mbox format) → Sent Emails          │
│   └─ Document Converters (PDF, DOCX, TXT)                       │
│                     ↓                                             │
│  [2] Preprocessing Pipeline (Aim 1)                              │
│   ├─ Text Cleaning (remove headers, signatures, threads)        │
│   ├─ Length Filtering (50-10,000 words)                         │
│   ├─ PII Anonymization (spaCy NER: names, emails, phones)       │
│   └─ TF-IDF Deduplication (cosine similarity > 0.9)             │
│                     ↓                                             │
│  [3] Dataset Creation (Aim 1)                                    │
│   ├─ Alpaca Format Conversion (instruction-input-output)        │
│   ├─ Train/Test Split (90/10)                                   │
│   └─ Instruction Diversity (4 variants to prevent overfitting)  │
│                     ↓                                             │
│  [4] Model Training (Aims 2-3)                                   │
│   ├─ Base Model: Qwen 2.5-7B-Instruct                           │
│   ├─ QLoRA Fine-Tuning (LoRA rank 64, 2 epochs, lr 1.5e-4)     │
│   ├─ AWS g4dn.xlarge GPU Training                               │
│   └─ Hyperparameter Sweeps & Ablation Studies                   │
│                     ↓                                             │
│  [5] Evaluation (Aim 4)                                          │
│   ├─ Quantitative: Perplexity, BLEU, Style Similarity           │
│   ├─ Qualitative: Blind A/B Testing with Human Raters           │
│   └─ Ablation Analysis: Data size, LoRA rank, epochs            │
│                     ↓                                             │
│  [6] Public Release (Aim 5)                                      │
│   ├─ GitHub Repository with Documentation                       │
│   ├─ Inference Script for Text Generation                       │
│   └─ Configuration Templates for Easy Replication               │
└──────────────────────────────────────────────────────────────────┘
```

**Technology Stack:**
- **Data Processing:** Python 3.11, Google Drive API, spaCy (NER), scikit-learn (TF-IDF)
- **Training:** PyTorch, Hugging Face Transformers, PEFT (QLoRA), bitsandbytes
- **Infrastructure:** AWS EC2 (g4dn.xlarge with NVIDIA T4 GPU)
- **Evaluation:** sentence-transformers, NLTK (BLEU), custom metrics

### 3.2 Data Collection and Processing (Aim 1 - Completed)

**Current Dataset Statistics:**
- **Input files:** 418 documents
  - 72 essays from Google Drive (academic writing, class assignments)
  - 1,136 sent emails from Gmail Takeout (professional communication)
- **After preprocessing:** 296 unique texts (89,282 words, avg 301 words/text)
  - Removed: 1 file during cleaning, 85 files below length threshold
  - Deduplicated: 171 near-duplicate promotional/newsletter emails
- **Final dataset:** 600 training examples in Alpaca format
  - Training set: 540 examples (90%)
  - Test set: 60 examples (10%)

**User Data Collection Instructions:**

To make the system accessible, users follow these simple steps to gather training data:

1. **Google Drive Essays/Documents:**
   - Navigate to Google Drive folder containing writing samples
   - Right-click folder → Share → Copy link
   - Extract folder ID from URL: `https://drive.google.com/drive/folders/{FOLDER_ID}`
   - Add folder ID to `configs/config.yaml`
   - Run: `python scripts/download_from_drive.py`

2. **Gmail Sent Emails:**
   - Visit [Google Takeout](https://takeout.google.com/)
   - Select "Mail" only, deselect all other services
   - Choose "Include all messages in Mail" → Deselect → Select only "Sent" label
   - Download as .zip (recommended for <2GB) or .tgz
   - Extract downloaded archive to find `Sent.mbox` file
   - Run: `python scripts/convert_mbox_to_text.py --mbox_path /path/to/Sent.mbox`

**Preprocessing Pipeline** ([src/preprocessing/text_processor.py](src/preprocessing/text_processor.py)):

```python
class TextProcessor:
    def process_file(self, file_path: str) -> Optional[str]:
        """Complete preprocessing pipeline for single text."""
        # 1. Clean text
        text = self._clean_text(raw_content)

        # 2. Length filtering (50-10000 words)
        if not self._meets_length_requirements(text):
            return None

        # 3. PII anonymization with spaCy NER
        text = self._anonymize_pii(text)

        # 4. TF-IDF deduplication (cosine similarity > 0.9)
        if self._is_duplicate(text, existing_texts):
            return None

        return text
```

**Anonymization Example:**
```
Original: "Hey John, I'm at john.doe@example.com"
Anonymized: "Hey [PERSON], I'm at [EMAIL]"
```

### 3.3 Model Selection Research (Aim 2)

**Candidate Models for Style Fine-Tuning:**

The model selection prioritizes three criteria: (1) instruction-following capability (critical for Alpaca format), (2) parameter efficiency (must fit on single GPU with QLoRA), and (3) style retention after fine-tuning.

| Model | MMLU Score | Parameters | Context Length | License | Key Strengths |
|-------|-----------|-----------|----------------|---------|---------------|
| **Qwen 2.5-7B-Instruct** ✅ | 74.7% | 7.6B | 32K tokens | Apache 2.0 | Best instruction-following, superior style retention |
| Llama 3.1 8B-Instruct | 68.2% | 8.0B | 128K tokens | Llama 3.1 | Long context, strong reasoning |
| Mistral 7B-Instruct-v0.3 | 64.1% | 7.2B | 32K tokens | Apache 2.0 | Fast inference, good multilingual |
| Phi-3-mini (4K) | 69.0% | 3.8B | 4K tokens | MIT | Smallest footprint, limited context |

**Selection: Qwen 2.5-7B-Instruct**

**Rationale:**
1. **Highest MMLU score (74.7%)** indicates strong instruction-following, critical for learning from diverse prompt formats in Alpaca dataset
2. **Optimal size (7.6B params)** balances capability with QLoRA efficiency:
   - Fits comfortably on AWS g4dn.xlarge (16GB VRAM) with gradient checkpointing
   - Training time: ~4 hours for 2 epochs vs 6+ hours for 8B models
3. **Apache 2.0 license** allows commercial use and public distribution (Aim 5)
4. **Proven style adaptation:** Qwen models excel at maintaining authorial voice patterns in fine-tuning benchmarks
5. **32K context window** sufficient for long-form writing samples

**Alternative considered:** Llama 3.1 8B offers 128K context but showed 6.5% lower MMLU and longer training times in preliminary tests.

### 3.4 AWS Training Infrastructure (Aim 2)

**AWS Environment Setup:**

**Instance Selection: g4dn.xlarge**
- **GPU:** NVIDIA T4 (16GB VRAM) - sufficient for Qwen 2.5-7B with 4-bit quantization
- **CPU:** 4 vCPUs (Intel Cascade Lake)
- **RAM:** 16GB system memory
- **Cost:** ~$0.526/hour ($2.10 for 4-hour training run)
- **Storage:** 100GB EBS SSD for model checkpoints and datasets

**Setup Script:**
```bash
# Launch EC2 instance with Deep Learning AMI
aws ec2 run-instances \
  --image-id ami-0c55b159cbfafe1f0 \
  --instance-type g4dn.xlarge \
  --key-name personalvoice-training \
  --security-group-ids sg-xxxxxxxx

# SSH into instance
ssh -i personalvoice-training.pem ubuntu@<instance-ip>

# Install dependencies
pip install torch transformers peft bitsandbytes datasets accelerate

# Clone repository and upload dataset
git clone https://github.com/<your-username>/personalvoice-ai.git
scp -r data/datasets ubuntu@<instance-ip>:~/personalvoice-ai/data/
```

**Budget Estimate (AWS Credits: $10,000):**
- Model training (2 epochs): $2.10/run
- Hyperparameter sweep (10 runs): $21.00
- Ablation studies (15 runs): $31.50
- Total compute: ~$55 (negligible compared to $10K available)
- Remaining credits: Available for future experiments or longer training

### 3.5 Fine-Tuning with QLoRA (Aim 3)

**Why QLoRA for PersonalVoice?**

QLoRA (Quantized Low-Rank Adaptation) enables efficient fine-tuning by:
1. **4-bit quantization** of base model → Reduces 7.6B params from 30GB to ~5GB VRAM
2. **Low-rank adapters** → Fine-tunes only 0.8% of parameters (~60M vs 7.6B)
3. **Maintains 98.7% of full fine-tuning quality** while using 1/6th the memory (Dettmers et al., 2023)

**Training Configuration** ([configs/config.yaml](configs/config.yaml)):

```yaml
training:
  base_model: "Qwen/Qwen2.5-7B-Instruct"

  # QLoRA settings
  lora_rank: 64                    # Balance between capacity and efficiency
  lora_alpha: 128                  # 2x rank (standard practice)
  lora_dropout: 0.05
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj"]

  # Training hyperparameters (optimized for AWS g4dn.xlarge)
  num_epochs: 2
  batch_size: 1
  gradient_accumulation_steps: 16  # Effective batch = 16
  learning_rate: 1.5e-4
  max_seq_length: 4096

  # Memory optimization
  gradient_checkpointing: true
  bf16: true                       # Mixed precision training
  optimizer: "adamw_8bit"          # Memory-efficient optimizer
```

**Hyperparameter Sweep Plan (Aim 3):**

To find optimal configuration, systematic sweep across key hyperparameters:

| Parameter | Values to Test | Baseline | Metric |
|-----------|---------------|----------|---------|
| Learning Rate | [5e-5, 1e-4, **1.5e-4**, 2e-4, 3e-4] | 1.5e-4 | Perplexity |
| LoRA Rank | [8, 16, 32, **64**, 128] | 64 | Style similarity + training time |
| Training Epochs | [1, **2**, 3, 4] | 2 | Perplexity + overfitting check |
| Batch Size (effective) | [8, **16**, 32] | 16 | Convergence speed |

**Ablation Studies Plan (Aim 3):**

Isolate impact of individual components:

1. **Training Data Volume:**
   - Train models on 50, 100, 150, 200, 296 texts
   - **Hypothesis:** Performance saturates around 150-200 texts
   - **Metric:** Perplexity on held-out test set

2. **Instruction Diversity:**
   - Model A: Single instruction ("Write in my style")
   - Model B: 4 varied instructions (current approach)
   - **Hypothesis:** Diversity prevents overfitting to prompt format
   - **Metric:** Generation quality across unseen prompt styles

3. **Adapter Target Modules:**
   - Config A: Attention only (q_proj, k_proj, v_proj, o_proj)
   - Config B: Attention + MLP (current: all 7 modules)
   - **Hypothesis:** MLP layers critical for capturing vocabulary patterns
   - **Metric:** Style similarity score

**Trainer Implementation** ([src/training/finetune_qlora.py](src/training/finetune_qlora.py:45-67)):

```python
def _get_lora_config(self) -> LoraConfig:
    """Create LoRA adapter configuration."""
    return LoraConfig(
        r=self.config.get('lora_rank', 64),
        lora_alpha=self.config.get('lora_alpha', 128),
        lora_dropout=self.config.get('lora_dropout', 0.05),
        target_modules=self.config.get('target_modules'),
        bias="none",
        task_type="CAUSAL_LM"
    )

def train(self):
    """Execute complete training pipeline."""
    dataset = self._load_dataset()
    model = self._load_model_with_adapters()

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset['train'],
        eval_dataset=dataset['test'],
        peft_config=self._get_lora_config(),
        max_seq_length=self.config.get('max_seq_length', 4096),
        args=training_args
    )

    trainer.train()
    trainer.save_model(self.config['output_dir'])
```

### 3.5 Dataset Format

Using **Alpaca instruction format** for supervised fine-tuning:

```json
{
  "instruction": "Write this in the way I would naturally express it.",
  "input": "Write about: <first ~25-50% of an original text from the user's corpus>",
  "output": "<the full original text>"
}
```

**Instruction diversity** (randomized to prevent overfitting):
- "Generate content using my characteristic writing patterns."
- "Write this in the way I would naturally express it."
- "Compose text that matches my unique tone and voice."
- "Create text that authentically sounds like me."

**Dataset generation** ([src/dataset/create_dataset.py](src/dataset/create_dataset.py:68-89)):
```python
def create_training_example(self, text: str) -> dict:
    """Convert raw text to instruction-following format."""
    instruction = random.choice(self.instructions)

    # Create partial input by truncating original
    words = text.split()
    cutoff = random.randint(len(words) // 4, len(words) // 2)
    input_text = ' '.join(words[:cutoff])

    return {
        'instruction': instruction,
        'input': f'Continue this text:\n\n{input_text}',
        'output': text
    }
```

### 3.6 Evaluation Framework (Aim 4)

**Quantitative Metrics:**

1. **Perplexity (Primary Metric)**

   Measures model confidence on held-out test set. Lower perplexity indicates better prediction of personal writing patterns.

   ```python
   from transformers import AutoTokenizer, AutoModelForCausalLM
   import torch

   def calculate_perplexity(model, tokenizer, test_texts):
       model.eval()
       total_loss = 0
       total_tokens = 0

       with torch.no_grad():
           for text in test_texts:
               inputs = tokenizer(text, return_tensors="pt")
               outputs = model(**inputs, labels=inputs["input_ids"])
               total_loss += outputs.loss.item() * inputs["input_ids"].size(1)
               total_tokens += inputs["input_ids"].size(1)

       perplexity = torch.exp(torch.tensor(total_loss / total_tokens))
       return perplexity.item()
   ```

   **Success Criteria:**
   - Base Qwen 2.5-7B perplexity on my writing: ~25-35 (estimated)
   - Fine-tuned model target: <15% increase from baseline
   - **Target: Perplexity < 40**

2. **BLEU Score (N-gram Overlap)**

   Measures surface-level similarity to reference texts.

   ```python
   from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

   def calculate_bleu(generated, reference):
       smoothie = SmoothingFunction().method4
       return sentence_bleu([reference.split()], generated.split(),
                           smoothing_function=smoothie)
   ```

   **Success Criteria:**
   - Generic Qwen baseline: 0.15-0.25
   - **Target after fine-tuning: >0.40**

3. **Style Similarity (Sentence Embeddings)**

   Captures semantic and stylistic similarity using dense embeddings.

   ```python
   from sentence_transformers import SentenceTransformer, util

   model = SentenceTransformer('all-MiniLM-L6-v2')

   def style_similarity(generated_text, original_texts):
       gen_emb = model.encode(generated_text, convert_to_tensor=True)
       orig_embs = model.encode(original_texts, convert_to_tensor=True)

       similarities = util.cos_sim(gen_emb, orig_embs)
       return similarities.mean().item()
   ```

   **Success Criteria:**
   - Generic Qwen baseline: 0.65-0.75
   - **Target: >0.85 average cosine similarity**

**Qualitative Evaluation:**

**Blind A/B Testing with Human Raters**

Protocol:
- **Participants:** 3-5 human raters (classmates, friends unfamiliar with project details)
- **Stimuli:** 20 paired examples:
  - 10 pairs: Generated text vs. Original writing
  - 10 pairs: Generated text vs. Generic Qwen output (control)
- **Task:** For each pair, identify which text is AI-generated
- **Presentation:** Randomized order, blinded labels

**Metrics:**
- **Fooling Rate:** % of times generated text mistaken for original
  - Random guessing = 50%
  - **Target: >60%** (better than chance)
- **Distinguishability from Generic AI:** % correctly identifying generic Qwen as AI
  - **Target: >80%** (shows fine-tuning makes noticeable difference)

**Sample Evaluation Questions:**
- "Which text sounds more natural and personal?"
- "Which text better matches the author's typical writing style?"
- "If you had to guess, which was written by AI?"

### 3.7 Public Release and Deployment (Aim 5)

**GitHub Repository Structure:**

```
personalvoice-ai/
├── README.md                      # Quick start guide with examples
├── requirements.txt               # Python dependencies
├── configs/
│   ├── config.yaml               # Main configuration template
│   └── credentials.json.example  # Google Drive OAuth template
├── scripts/
│   ├── download_from_drive.py    # Ingest Google Drive essays
│   ├── convert_mbox_to_text.py   # Parse Gmail Takeout
│   ├── preprocess_data.py        # Clean and deduplicate texts
│   └── create_dataset.py         # Generate Alpaca format
├── src/
│   ├── preprocessing/
│   │   └── text_processor.py     # Cleaning, NER, deduplication
│   ├── dataset/
│   │   └── create_dataset.py     # Alpaca format conversion
│   ├── training/
│   │   └── finetune_qlora.py     # QLoRA training pipeline
│   └── inference/
│       └── generator.py          # Text generation interface
├── data/
│   ├── raw/                      # User uploads writing samples here
│   ├── processed/                # Cleaned texts
│   └── datasets/                 # train.jsonl, test.jsonl
├── models/
│   └── adapters/                 # Saved LoRA weights
└── docs/
    ├── SETUP.md                  # Detailed installation guide
    ├── TRAINING.md               # AWS training tutorial
    └── EVALUATION.md             # Running evaluation metrics
```

**User-Friendly README Template:**

```markdown
# PersonalVoice: Train an AI That Writes Like You

## Quick Start (5 minutes)

1. **Collect Your Writing:**
   - Essays: Share Google Drive folder, copy folder ID
   - Emails: Download Gmail Takeout (Sent messages only)

2. **Preprocess Data:**
   ```bash
   python scripts/download_from_drive.py --folder_id YOUR_FOLDER_ID
   python scripts/convert_mbox_to_text.py --mbox_path Sent.mbox
   python scripts/preprocess_data.py
   ```

3. **Create Dataset:**
   ```bash
   python scripts/create_dataset.py
   # Generates 600 training examples from your writing
   ```

4. **Train on AWS (requires $10-20 in credits):**
   ```bash
   python src/training/finetune_qlora.py --config configs/config.yaml
   # Takes ~4 hours on g4dn.xlarge
   ```

5. **Generate Text:**
   ```python
   from src.inference.generator import PersonalVoiceGenerator

   generator = PersonalVoiceGenerator("models/adapters/final")
   text = generator.generate("Write an email declining a meeting")
   print(text)
   ```

## What You Get
- ✅ AI that sounds like YOU, not generic ChatGPT
- ✅ No monthly subscription fees (open-source)
- ✅ Full privacy (all data stays local)
- ✅ Works with 200+ writing samples
```

**Accessibility Considerations:**

To make this usable by non-programmers (stretch goal):
- **Google Colab Notebook:** One-click training in browser
- **Web UI (Gradio):** Upload files, train, generate text without CLI
- **Docker Container:** Pre-configured environment, no dependency hell

### 3.8 Inference Pipeline

**Generation template** ([configs/config.yaml](configs/config.yaml:107-117)):

```python
system_prompt = """
You are an AI assistant that writes exactly in the user's personal tone and style.
Match their vocabulary, sentence structure, formality level, humor, and quirks precisely.
Do not sound like a generic AI - be authentic to the individual's voice.
"""

user_prompt = f"""
Context/request: {user_input}

Write a response in my exact personal style:
"""
```

**Generation parameters** (tuned for natural style):
```yaml
temperature: 0.9        # Higher = more creative, less generic
top_p: 0.95             # Nucleus sampling for diversity
repetition_penalty: 1.1 # Prevent loops
max_new_tokens: 2048
```

**Example usage:**
```python
from src.inference.generator import PersonalVoiceGenerator

generator = PersonalVoiceGenerator(
    base_model="Qwen/Qwen2.5-7B-Instruct",
    adapter_path="models/adapters/final"
)

output = generator.generate(
    prompt="Write an email declining a coffee meeting politely",
    temperature=0.9
)
print(output)
# → <generated text in the user's personal voice>
```

### 3.9 Ethical Considerations and Responsible Use

**Privacy and Data Protection:**

1. **Local-First Architecture:**
   - All training data processed locally or on user's AWS instance
   - No external API calls during training (except opt-in evaluation services)
   - Model weights never leave user's control

2. **PII Anonymization:**
   ```python
   # Automated with spaCy NER
   "Meeting with John Smith at john@example.com" →
   "Meeting with [PERSON] at [EMAIL]"
   ```
   - Replaces: Names, emails, phone numbers, addresses, SSNs
   - Preserves: Writing structure, style, vocabulary patterns
   - Optional: Encrypt raw data at rest with user passphrase

3. **User Consent:**
   - Clear documentation: users own their data and models
   - No telemetry or usage tracking in public release
   - Apache 2.0 license for transparency

**Responsible Use Guidelines:**

**Intended Use Cases:** ✅
- Drafting professional emails in your authentic voice
- Speeding up content creation while maintaining your style
- Accessibility: Helping those with writing disabilities express themselves
- Learning: Understanding your own writing patterns

**Prohibited Use Cases:** ❌
- Impersonation or fraud (pretending to be someone else)
- Bypassing authentication or verification systems
- Academic dishonesty (submitting AI-generated work as your own)
- Generating harmful, illegal, or deceptive content

**Disclosure Recommendations:**
- For professional contexts: Consider disclosing AI assistance when appropriate
- For published content: Review and fact-check all generated text
- For collaborative work: Ensure AI use aligns with team/organizational policies

**Limitations and Risks:**

1. **Factual Accuracy:**
   - Model may hallucinate facts while sounding confident
   - **Mitigation:** Always verify factual claims before publishing

2. **Bias Amplification:**
   - Model learns from YOUR writing, including any implicit biases
   - **Mitigation:** Diverse training data, conscious review of outputs

3. **Style Drift:**
   - Training on old writing may not reflect current style evolution
   - **Mitigation:** Periodic retraining with recent samples

4. **Context Limitations:**
   - Model lacks real-time information or situational awareness
   - **Mitigation:** Provide clear context in prompts

**Academic Integrity Statement:**

This project is designed for **legitimate productivity enhancement** in contexts where AI assistance is permitted. It is NOT intended for:
- Generating academic essays or assignments
- Circumventing AI detection tools
- Misrepresenting human authorship

**Appropriate academic uses:**
- Drafting emails to professors/advisors (with human review)
- Brainstorming outline ideas (not final submission)
- Practicing writing in different contexts (learning tool)

---

### 3.10 Implementation Timeline and Milestones

**Detailed Project Schedule (10 Weeks):**

| Week | Dates | Aim | Tasks | Deliverables | Status |
|------|-------|-----|-------|--------------|--------|
| 1-2 | Feb 3-16 | Aim 1 | Data pipeline setup | Google Drive + Gmail ingestion scripts | ✅ DONE |
| 2-3 | Feb 17-23 | Aim 1 | Preprocessing | Deduplication, PII anonymization | ✅ DONE |
| 3 | Feb 24-Mar 2 | Aim 1 | Dataset creation | 600 Alpaca examples, train/test split | ✅ DONE |
| 4 | Mar 3-9 | Aim 2 | Model research | Benchmark Qwen vs Llama vs Mistral | 🔄 IN PROGRESS |
| 4-5 | Mar 10-16 | Aim 2 | AWS setup | Configure g4dn.xlarge, install dependencies | ⏳ PENDING (awaiting credits) |
| 5 | Mar 17-23 | Aim 3 | Baseline training | Train with default hyperparameters | ⏳ PENDING |
| 6 | Mar 24-30 | Aim 3 | Hyperparameter sweep | Test learning rates, LoRA ranks, epochs | ⏳ PENDING |
| 7 | Mar 31-Apr 6 | Aim 3 | Ablation studies | Data size, instruction diversity, modules | ⏳ PENDING |
| 8 | Apr 7-13 | Aim 4 | Quantitative eval | Perplexity, BLEU, style similarity | ⏳ PENDING |
| 9 | Apr 14-20 | Aim 4 | Qualitative eval | Blind A/B testing with human raters | ⏳ PENDING |
| 10 | Apr 21-27 | Aim 5 | Documentation | GitHub README, setup guides | ⏳ PENDING |
| 11 | Apr 28-30 | Final | Presentation prep | Slides, demo, final report | ⏳ PENDING |

**Critical Path:**
- ✅ Aim 1 complete (data pipeline operational)
- ⏸️ **Blocker:** Awaiting AWS credits (1 week delay)
- 🚀 **Acceleration plan:** Use pre-approved $10K credits to run sweeps in parallel

**Contingency Plans:**

1. **If AWS credits delayed >2 weeks:**
   - Fall back to local Mac training (slower but functional)
   - Reduce hyperparameter sweep scope (fewer experiments)

2. **If model performance insufficient (<0.75 style similarity):**
   - Increase LoRA rank to 128 (more parameters)
   - Train for 3-4 epochs instead of 2
   - Augment training data with more diverse samples

3. **If evaluation shows overfitting:**
   - Add dropout to LoRA adapters
   - Reduce training epochs
   - Implement early stopping based on validation perplexity

## 4. Expected Outcomes and Future Work

**Expected Deliverables:**
1. Complete data pipeline (ingestion → preprocessing → dataset creation)
2. Fine-tuned Qwen 2.5-7B model with LoRA adapters
3. Comprehensive evaluation report with quantitative metrics and human studies
4. Open-source GitHub repository with documentation
5. Live demo showing authentic style generation

**Success Criteria:**
- Perplexity within 15% of human baseline on test set
- Style similarity >0.85 on sentence embeddings
- Human raters achieve <70% accuracy in blind A/B tests (near random)

**Future Extensions:**
1. **RAG integration:** Retrieve relevant past emails as few-shot examples
2. **Multi-persona models:** Support different writing styles (professional vs. casual)
3. **Active learning:** Continuously improve from user corrections
4. **Mobile deployment:** Optimize for on-device inference with quantization
5. **Browser extension:** Real-time writing assistance in Gmail/Slack

---

## References

**Technical Foundations:**
1. Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." *ICLR*.
2. Dettmers, T., et al. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs." *NeurIPS*.
3. Taori, R., et al. (2023). "Alpaca: A Strong, Replicable Instruction-Following Model." *Stanford*.
4. Yang, A., et al. (2024). "Qwen2.5 Technical Report." *Alibaba Cloud*.

**Industry Research:**
5. [AI Writing Statistics 2025](https://www.allaboutai.com/resources/ai-statistics/ai-writing/) - Adoption rates and editing statistics
6. [50 AI Writing Statistics To Know in 2025](https://www.siegemedia.com/strategy/ai-writing-statistics) - Publisher data on AI content quality
7. McKinsey & Company (2025). ["AI in the workplace: A report for 2025"](https://www.mckinsey.com/capabilities/tech-and-ai/our-insights/superagency-in-the-workplace-empowering-people-to-unlock-ais-full-potential-at-work) - Organizational adoption barriers
8. [Robot Voices in Daily Life: Vocal Human-Likeness and Application Context as Determinants of User Acceptance](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2022.787499/full) - User perception of synthetic voices

