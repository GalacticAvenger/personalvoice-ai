# PersonalVoice AI - Quick Start Guide

Get your personal writing AI running in 5 steps.

## Prerequisites

- **Python 3.8+** (check: `python3 --version`)
- **GPU recommended** for training (8GB+ VRAM)
- **Google Drive account** with writing samples

## Step 1: Initial Setup (5 minutes)

```bash
# Clone/navigate to project
cd personalvoice-ai

# Run automated setup
chmod +x setup.sh
./setup.sh

# Activate virtual environment
source venv/bin/activate
```

## Step 2: Get Google Drive Credentials (10 minutes)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project: "PersonalVoice AI"
3. Enable **Google Drive API**
4. Create **OAuth 2.0 credentials** (Desktop app)
5. Download `credentials.json` → save to `configs/credentials.json`

**Detailed guide:** https://developers.google.com/drive/api/quickstart/python

## Step 3: Configure Your Settings (5 minutes)

Edit `configs/config.yaml`:

```yaml
google_drive:
  credentials_file: "configs/credentials.json"
  folder_ids:
    - "YOUR_FOLDER_ID_HERE"  # Right-click Drive folder → Share → Copy link → Extract ID
```

**Finding Folder ID:**
- Drive URL: `https://drive.google.com/drive/folders/1a2b3c4d5e6f7g8h9`
- Folder ID: `1a2b3c4d5e6f7g8h9`

## Step 4: Run the Pipeline (Variable time)

### Option A: Automated (Recommended)

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
```

Interactive script will guide you through each phase.

### Option B: Manual Steps

#### 4.1 Download your writing samples

```bash
python src/ingestion/drive_downloader.py --config configs/config.yaml
# Opens browser → authenticate → downloads files to data/raw/
```

**Expected:** 100-1000 documents (emails, notes, docs)

#### 4.2 Clean and process texts

```bash
python src/preprocessing/text_cleaner.py \
  --input data/raw \
  --output data/processed \
  --config configs/config.yaml
```

**Output:** Cleaned .txt files in `data/processed/`

#### 4.3 Create training dataset

```bash
python src/preprocessing/dataset_creator.py \
  --input data/processed \
  --output data/datasets \
  --config configs/config.yaml
```

**Output:** `train.jsonl` and `test.jsonl` in `data/datasets/`

#### 4.4 Fine-tune model (2-6 hours on GPU)

```bash
python src/training/finetune_qlora.py \
  --config configs/config.yaml \
  --train data/datasets/train.jsonl \
  --test data/datasets/test.jsonl
```

**Output:** LoRA adapters in `models/adapters/final/`

## Step 5: Generate Text! (2 minutes)

### Option A: Web UI (Easiest)

```bash
streamlit run ui/app.py
# Opens browser at http://localhost:8501
```

### Option B: CLI

```bash
python src/inference/generator.py --config configs/config.yaml
# Interactive prompt
```

### Option C: API Server

```bash
# Terminal 1: Start server
python src/inference/server.py

# Terminal 2: Test API
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a thank you email to my colleague", "temperature": 0.9}'
```

## Troubleshooting

### "No module named 'unsloth'"

Unsloth requires specific GPU setup. If installation fails:
1. Training will fallback to standard PEFT (slightly slower)
2. No action needed - it works automatically

### "CUDA out of memory"

**Solution 1:** Reduce batch size in `configs/config.yaml`:
```yaml
training:
  batch_size: 1  # Down from 2
  gradient_accumulation_steps: 16  # Up from 8
```

**Solution 2:** Use CPU (very slow):
```yaml
inference:
  device: "cpu"
```

### "Credentials not found"

Make sure `configs/credentials.json` exists and is valid OAuth2 Desktop credentials.

### "Found 0 files in Drive folder"

- Check folder ID is correct
- Ensure folder contains supported files (.txt, .docx, .pdf)
- Try `recursive: true` in config

## Optional Enhancements

### Enable RAG (Retrieval-Augmented Generation)

```bash
# Build vector index
python src/inference/rag_retriever.py --input data/processed

# Enable in config
# configs/config.yaml
rag:
  enabled: true
```

### Enable WandB Experiment Tracking

```bash
pip install wandb
wandb login

# In configs/config.yaml
training:
  wandb:
    enabled: true
    project: "personalvoice-ai"
```

### Test AI Detectors

```bash
python src/evaluation/detector_test.py \
  --input generated_samples.jsonl \
  --samples 20 \
  --gptzero-key YOUR_API_KEY
```

## What's Next?

✅ **Retrain periodically:** Add new writing samples every 1-3 months
✅ **Experiment:** Adjust temperature, top_p for different styles
✅ **Share:** Export adapters (they're tiny, ~100MB)
✅ **Privacy:** All data stays local - no telemetry

## Getting Help

- 📖 Full docs: [README.md](README.md)
- 🐛 Issues: Check error messages carefully
- 💡 Config reference: [config.example.yaml](configs/config.example.yaml)

---

**Total setup time:** ~30 mins (excluding training)
**Training time:** 2-6 hours (one-time)
**Generation:** Instant! ⚡
