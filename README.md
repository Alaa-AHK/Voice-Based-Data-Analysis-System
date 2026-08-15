# Voice-Based Data Analysis System 🎙️📊

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green)](https://fastapi.tiangolo.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A fully functional voice-based data analysis system that allows users to analyze their datasets using **natural voice commands** — in **English or Arabic** — without writing a single SQL query.

---

## 🔄 Pipeline

```
🎤 Voice Input
     ↓
🤖 Faster-Whisper (Speech-to-Text)  ← supports English & Arabic
     ↓
📝 Transcribed Text
     ↓
🧠 LLM (HuggingFace: google/flan-t5-large)  ← Text → SQL
     ↓
🔍 SQL Query
     ↓
🗄️ SQLite3 Engine (Validation + Execution)
     ↓
📊 Data Analysis Result + Explanation
```

---

## 🚀 Features

- 🎙️ **Voice input** — just speak your question
- 🌍 **Multilingual** — supports English and Arabic voice commands
- 🧠 **LLM-powered SQL generation** using HuggingFace Transformers
- ⚡ **FastAPI** backend with clean REST API
- 🗄️ **SQLite3** for in-memory query execution
- 📊 **Auto result explanation** for every query
- 📁 **CSV/Excel dataset upload** support
- 📓 **Kaggle notebook** for easy experimentation

---

## 📁 Project Structure

```
week5/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── voice_data_analysis.ipynb    # Kaggle-ready notebook
├── src/
│   ├── main.py                      # FastAPI app entry point
│   ├── api/
│   │   ├── routes.py                # API endpoints
│   │   └── models.py                # Pydantic request/response models
│   ├── core/
│   │   ├── speech_to_text.py        # Faster-Whisper STT
│   │   ├── text_to_sql.py           # LLM SQL generation
│   │   ├── sql_executor.py          # SQLite3 query runner
│   │   └── pipeline.py              # Full pipeline orchestrator
│   └── utils/
│       └── helpers.py               # Utility functions
└── data/
    └── sample.csv                   # Sample dataset for testing
```

---

## ⚙️ Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Voice-Based-Data-Analysis-System.git
cd Voice-Based-Data-Analysis-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the FastAPI Server

```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Open API Docs

Navigate to: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Upload a CSV/Excel dataset |
| `POST` | `/transcribe` | Convert audio file to text |
| `POST` | `/query/text` | Ask a question via text |
| `POST` | `/query/voice` | Ask a question via audio (full pipeline) |
| `GET`  | `/schema` | Get the current dataset schema |
| `GET`  | `/health` | Health check |

---

## 🧪 Quick Test (Text Mode)

```bash
curl -X POST "http://localhost:8000/query/text" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the average salary by department?", "language": "en"}'
```

---

## 🌍 Arabic Support

The system supports Arabic voice commands thanks to Faster-Whisper's multilingual model:

```bash
curl -X POST "http://localhost:8000/query/text" \
  -H "Content-Type: application/json" \
  -d '{"question": "ما هو متوسط الراتب لكل قسم؟", "language": "ar"}'
```

---

## 📓 Kaggle Notebook

The notebook `notebooks/voice_data_analysis.ipynb` demonstrates the complete pipeline:
1. Install dependencies
2. Load a sample dataset
3. Run the STT pipeline (Faster-Whisper)
4. Generate SQL with LLM
5. Execute and visualize results

---

## 🛠️ Technologies

| Component | Technology |
|-----------|-----------|
| Speech-to-Text | `faster-whisper` (HuggingFace) |
| LLM | `google/flan-t5-large` (HuggingFace Transformers) |
| Database | Python `sqlite3` |
| API Framework | FastAPI |
| Data Handling | pandas |
| Audio Processing | `soundfile`, `librosa` |

---

## 📜 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

- NLP Week 5 Project — Voice-Based Data Analysis System
