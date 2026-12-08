# MoodOracle Chatbot

An emotional companion chatbot that listens to your feelings and provides gentle divination-style guidance. MoodOracle supports both English and Chinese conversations.

## Features

- **Emotional Support:** Share your feelings and receive empathetic responses
- **Divination Guidance:** Get symbolic guidance inspired by I Ching and traditional wisdom
- **Bilingual:** Supports both English and Chinese conversations
- **Mood Detection:** Automatically detects your emotional state
- **Two Interfaces:** Choose between command-line or web-based interface

## Prerequisites

- **Python 3.10** (recommended)
- **conda** (for environment management)
- **4GB+ free disk space** (for AI models)
- **Internet connection** (for first-time model download)

### Installation & Setup

1. **Create and activate the conda environment:**
   ```bash
   conda create -n conint python=3.10
   conda activate conint
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Model Download (First-Time Setup)

**Important:** The first time you run the chatbot, it will automatically download the required models from HuggingFace:
- **LLM Model:** `Qwen/Qwen2.5-1.5B-Instruct` (~3GB)
- **Embedding Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (~470MB)

**Requirements for model download:**
- Active internet connection
- Sufficient disk space (~4GB free space recommended)
- First run may take 5-15 minutes depending on your internet speed

The models will be cached locally, so subsequent runs will be much faster.

### Running the Chatbot

#### Option 1: Command Line Interface (CLI)
To run the chatbot in your terminal:
```bash
python moodmate.py
```

#### Option 2: Web Interface (Gradio)
To launch the chatbot with a web-based interface:
```bash
python app.py
```
This will open a browser window with an interactive chat interface.

### Exiting the Chatbot

To exit the chatbot, you can say:
- `quit`, `exit`, or `bye` (in English)
- `退出`, `再见`, or `拜拜` (in Chinese)

---

## Project Structure

```
├── moodmate.py              # Main chatbot implementation (CLI & core logic)
├── app.py                   # Web interface (Gradio)
├── config.py                # Configuration settings
├── requirements.txt         # Python dependencies
├── knowledge_cn.csv         # Divination knowledge base
├── emotional_knowledge.csv  # Emotional support responses
└── README.md               # This file
```

## Troubleshooting

### Issue: "ModuleNotFoundError"
**Solution:** Make sure you activated the conda environment and installed all dependencies:
```bash
conda activate conint
pip install -r requirements.txt
```

### Issue: "FileNotFoundError: knowledge_cn.csv"
**Solution:** Ensure you have downloaded all project files, including the CSV data files.

### Issue: Model download is slow or fails
**Solution:**
- Check your internet connection
- The model files are large (~3.5GB total), be patient on first run
- If download fails, try running again - it will resume from where it stopped

### Issue: Out of memory error
**Solution:**
- The chatbot is optimized for CPU, but requires at least 4GB RAM
- Close other applications to free up memory
- On low-memory systems, you may experience slower response times

### Issue: Web interface doesn't open automatically
**Solution:**
- Check the terminal output for the local URL (usually `http://127.0.0.1:7860`)
- Manually open this URL in your web browser

---

## Notes

- All divinations are symbolic and for entertainment/reflection purposes only
- The chatbot is not a substitute for professional mental health support
- For crisis situations, please contact appropriate professional services



