# PersonalVoice AI - Next Steps

## ✅ Installation Complete!

Your PersonalVoice AI system is now ready. Follow these steps to start using it:

## 1. Set Up Google Drive API (15 minutes)

### Get OAuth2 Credentials

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project: "PersonalVoice AI"
3. Enable the **Google Drive API**:
   - Click "Enable APIs and Services"
   - Search for "Google Drive API"
   - Click "Enable"
4. Create OAuth 2.0 Credentials:
   - Go to "Credentials" → "Create Credentials" → "OAuth client ID"
   - Application type: **Desktop app**
   - Name: "PersonalVoice AI"
   - Download the JSON file
5. Save as `configs/credentials.json`:
   ```bash
   # From your project directory
   mv ~/Downloads/client_secret_*.json configs/credentials.json
   ```

**Detailed guide:** https://developers.google.com/drive/api/quickstart/python

## 2. Configure Your Settings (5 minutes)

```bash
# Activate venv
cd /path/to/personalvoice-ai
source venv/bin/activate

# Create config from example
cp configs/config.example.yaml configs/config.yaml

# Edit with your settings
nano configs/config.yaml
# or
open -a TextEdit configs/config.yaml
```

### Find Your Google Drive Folder ID

1. Go to Google Drive in your browser
2. Navigate to the folder with your writing samples
3. Look at the URL: `https://drive.google.com/drive/folders/FOLDER_ID_HERE`
4. Copy the `FOLDER_ID_HERE` part
5. Add it to your config:

```yaml
google_drive:
  credentials_file: "configs/credentials.json"
  folder_ids:
    - "YOUR_FOLDER_ID_HERE"  # Paste your folder ID
    - "ANOTHER_FOLDER_ID"     # Add more if needed
```

## 3. Test the Installation

```bash
# Activate venv
source venv/bin/activate

# Quick test
python -c "import torch, transformers, spacy; print('✓ All working!')"
```

## 4. Run the Data Pipeline

### Option A: Automated (Recommended)

```bash
./run_pipeline.sh
```

This will guide you through each step interactively.

### Option B: Manual Steps

#### Step 1: Download Your Writing

```bash
python src/ingestion/drive_downloader.py --config configs/config.yaml
```

This will:
- Open your browser for Google authentication
- Download files from your Drive folders to `data/raw/`

**Expected:** 100-1000 files (emails, notes, docs)

#### Step 2: Clean the Text

```bash
python src/preprocessing/text_cleaner.py \
  --input data/raw \
  --output data/processed \
  --config configs/config.yaml
```

Output: Cleaned `.txt` files in `data/processed/`

#### Step 3: Create Training Dataset

```bash
python src/preprocessing/dataset_creator.py \
  --input data/processed \
  --output data/datasets \
  --config configs/config.yaml
```

Output: `train.jsonl` and `test.jsonl` in `data/datasets/`

#### Step 4: Fine-Tune the Model (2-6 hours on CPU, 1-2 hours on GPU)

**Important:** For CPU training, use a smaller model!

Edit `configs/config.yaml`:

```yaml
training:
  # Use a smaller model for CPU
  base_model: "meta-llama/Llama-3.2-3B-Instruct"  # Instead of 8B

  batch_size: 1
  gradient_accumulation_steps: 16
  num_epochs: 1  # Reduce epochs for faster training
```

Then train:

```bash
python src/training/finetune_qlora.py \
  --config configs/config.yaml \
  --train data/datasets/train.jsonl \
  --test data/datasets/test.jsonl
```

Output: LoRA adapters in `models/adapters/final/`

**Note:** CPU training is slow but works. Consider using:
- Google Colab (free GPU): https://colab.research.google.com/
- RunPod (cheap GPU rental): https://www.runpod.io/
- Vast.ai (GPU marketplace): https://vast.ai/

## 5. Generate Text!

### Option A: Web UI (Easiest)

```bash
streamlit run ui/app.py
```

Opens browser at http://localhost:8501

### Option B: CLI

```bash
python src/inference/generator.py --config configs/config.yaml

# Interactive mode
[You] Write a thank you email to my colleague
[AI] <generates in your style>
```

### Option C: API Server

```bash
# Terminal 1: Start server
python src/inference/server.py

# Terminal 2: Test API
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a status update", "temperature": 0.9}'
```

## 6. Optional: Enable RAG

If you want to use RAG (retrieval-augmented generation):

```bash
# Build vector index
python src/inference/rag_retriever.py --input data/processed

# Enable in config
# Edit configs/config.yaml
rag:
  enabled: true
```

## Troubleshooting

### "No credentials.json found"

Make sure you downloaded OAuth2 credentials from Google Cloud Console and saved them to `configs/credentials.json`.

### "No files found in Drive folder"

- Check folder ID is correct
- Ensure folder has supported files (.txt, .docx, .pdf)
- Try setting `recursive: true` in config

### Training is too slow on CPU

Options:
1. Use a smaller model (3B instead of 8B)
2. Reduce dataset size in config: `max_samples: 500`
3. Use a cloud GPU (Colab, RunPod, Vast.ai)

### Generation is slow

- CPU generation is ~5-15 tokens/sec (totally normal)
- For faster generation, use a cloud GPU for inference
- Or reduce `max_new_tokens` in config

## Performance Tips

1. **For CPU users:**
   - Use 3B models instead of 8B
   - Reduce batch size to 1
   - Limit dataset to 500-1000 samples

2. **For faster training:**
   - Reduce epochs to 1-2
   - Use fewer samples (500-1000)
   - Consider cloud GPU

3. **For better quality:**
   - More diverse writing samples (different contexts)
   - Longer training (3 epochs)
   - Larger dataset (2000+ samples)

## What's Next?

- **Experiment:** Try different generation parameters (temperature, top_p)
- **Iterate:** Add new writing samples every few months and retrain
- **Evaluate:** Test against AI detectors (see evaluation module)
- **Share:** Export your LoRA adapters (tiny, ~100MB)

## Getting Help

- 📖 Full documentation: [README.md](README.md)
- 🚀 Quick guide: [QUICKSTART.md](QUICKSTART.md)
- 💻 Mac-specific: [INSTALL_MAC.md](INSTALL_MAC.md)
- 🐛 Issues: Check error messages and config carefully

---

**You're all set! 🎉**

The installation was successful. Just follow steps 1-2 above to set up Google Drive, then you can start using PersonalVoice AI!
