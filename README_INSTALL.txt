===================================
PersonalVoice AI - Quick Install Fix
===================================

You encountered a Python version compatibility issue!

PROBLEM: Python 3.13 is not compatible with some ML packages (vllm, bitsandbytes).

SOLUTION: Use Python 3.11 instead

QUICK FIX:
----------

1. Install Python 3.11:
   brew install python@3.11

2. Create new venv with Python 3.11:
   python3.11 -m venv venv
   source venv/bin/activate

3. Install dependencies:
   pip install --upgrade pip
   pip install -r requirements-mac.txt
   python -m spacy download en_core_web_sm

4. Verify:
   python --version  # Should show 3.11.x

For detailed instructions, see INSTALL_MAC.md

