# Installation Guide for macOS (Apple Silicon)

## ⚠️ Important: Python Version Compatibility

PersonalVoice AI works best with **Python 3.10 or 3.11** on macOS. **Python 3.13 has compatibility issues** with several ML packages (like vllm, bitsandbytes).

## Recommended: Use Python 3.11

### Step 1: Install Python 3.11

```bash
# Using Homebrew (recommended)
brew install python@3.11

# Verify installation
python3.11 --version
```

### Step 2: Create Virtual Environment with Python 3.11

```bash
cd personalvoice-ai

# Create venv with Python 3.11
python3.11 -m venv venv

# Activate
source venv/bin/activate

# Verify version (should show Python 3.11.x)
python --version
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install Mac-optimized requirements
pip install -r requirements-mac.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

## Alternative: Use Conda

```bash
# Install Miniconda if not already installed
# https://docs.conda.io/en/latest/miniconda.html

# Create environment with Python 3.11
conda create -n personalvoice python=3.11
conda activate personalvoice

# Install dependencies
pip install -r requirements-mac.txt
python -m spacy download en_core_web_sm
```

## If You Have Python 3.13

### Option 1: Install Python 3.11 alongside (Recommended)

Follow steps above to install Python 3.11 via Homebrew.

### Option 2: Use Python 3.13 with Minimal Installation

```bash
# Activate your venv
source venv/bin/activate

# Install core dependencies (may have warnings/errors - ignore if installation succeeds)
pip install torch transformers accelerate peft datasets trl
pip install fastapi uvicorn streamlit gradio
pip install google-api-python-client google-auth-oauthlib PyDrive2
pip install python-docx PyPDF2 nltk spacy pandas numpy tqdm scikit-learn
pip install sentence-transformers chromadb faiss-cpu
pip install pyyaml rich python-dotenv bert-score rouge-score

# Download spaCy model
python -m spacy download en_core_web_sm
```

**Note:** With Python 3.13, some packages (like bitsandbytes) may not install. The system will still work but without 4-bit/8-bit quantization.

## Apple Silicon Features

### Metal Performance Shaders (MPS) Acceleration

Your Mac M1/M2/M3 chip supports GPU acceleration:

```yaml
# configs/config.yaml
inference:
  device: "mps"  # Use Metal GPU acceleration
```

The code will automatically detect and use MPS when available.

### Memory Recommendations

- **8GB RAM:** Use smaller models (3B parameters) or quantization
- **16GB RAM:** Comfortable for 8B models with 4-bit quantization
- **32GB+ RAM:** Can handle 13B models

## Troubleshooting

### Error: "No module named 'bitsandbytes'"

**Solution 1:** Skip bitsandbytes (use standard precision)

```yaml
# configs/config.yaml
training:
  load_in_4bit: false

inference:
  load_in_8bit: false
```

**Solution 2:** Try installing anyway (may work)

```bash
pip install bitsandbytes || echo "Skipping bitsandbytes"
```

### Error: "MPS backend not available"

**Solution:** Update macOS and PyTorch

```bash
pip install --upgrade torch torchvision torchaudio
```

Requires macOS 12.3+ for MPS support.

### Error: Installation takes forever

**Solution:** Use pre-built wheels

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements-mac.txt --prefer-binary
```

### Error: "Command 'clang' failed"

**Solution:** Install Xcode Command Line Tools

```bash
xcode-select --install
```

### Error: "vllm" or "xformers" installation fails

**Solution:** These packages are now optional and commented out in requirements.txt. The project works fine without them using standard transformers inference.

## Verify Installation

```bash
# Test PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'MPS Available: {torch.backends.mps.is_available()}')"

# Test Transformers
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"

# Test spaCy
python -c "import spacy; nlp = spacy.load('en_core_web_sm'); print('✓ All imports successful!')"
```

**Expected output:**
```
PyTorch: 2.x.x
MPS Available: True
Transformers: 4.x.x
✓ All imports successful!
```

## Performance Tips for Mac

1. **Enable MPS:**
   ```yaml
   inference:
     device: "mps"
   ```

2. **Use smaller models:**
   ```yaml
   training:
     base_model: "meta-llama/Llama-3.2-3B-Instruct"
   ```

3. **Adjust batch sizes:**
   ```yaml
   training:
     batch_size: 1
     gradient_accumulation_steps: 16
   ```

## Next Steps

1. ✅ Verify installation (commands above)
2. 📖 Read [QUICKSTART.md](QUICKSTART.md)
3. 🔑 Set up Google Drive API credentials
4. ⚙️ Edit `configs/config.yaml`
5. 🚀 Run: `./run_pipeline.sh`

## Support

If issues persist:
1. Try Python 3.11 instead of 3.13
2. Check error messages carefully
3. Report issues with:
   ```bash
   python --version
   pip list | grep -E "torch|transformers"
   uname -a
   ```
