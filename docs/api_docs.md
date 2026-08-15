# API Documentation

## Voice-Based Data Analysis System — REST API

Base URL: `http://localhost:8000`

---

## Endpoints

### `GET /`
Welcome message and pipeline overview.

---

### `GET /health`
Health check.

**Response:**
```json
{"status": "healthy", "service": "voice-data-analysis"}
```

---

### `POST /upload`
Upload a CSV or Excel dataset for analysis.

**Form Data:**
- `file` (required): CSV or Excel file

**Response:**
```json
{
  "message": "Dataset uploaded and loaded into SQLite successfully.",
  "table_name": "sample",
  "columns": ["name", "age", "department", "salary"],
  "row_count": 30,
  "file_name": "sample.csv"
}
```

---

### `GET /schema`
Get the schema of the currently loaded dataset.

**Response:**
```json
{
  "table_name": "sample",
  "columns": [
    {"name": "name", "type": "TEXT"},
    {"name": "salary", "type": "REAL"}
  ],
  "row_count": 30,
  "sample_data": [{"name": "Alice", "salary": 92000}]
}
```

---

### `POST /transcribe`
Convert an audio file to text using Faster-Whisper.

**Form Data:**
- `audio` (required): Audio file (WAV, MP3, M4A, OGG, FLAC)

**Response:**
```json
{
  "transcribed_text": "What is the average salary by department?",
  "detected_language": "en",
  "confidence": 0.99
}
```

---

### `POST /query/text`
Ask a natural language question (text input).

**Request Body:**
```json
{
  "question": "What is the average salary by department?",
  "language": "en"
}
```

**Response:**
```json
{
  "question": "What is the average salary by department?",
  "sql_query": "SELECT department, AVG(salary) as avg_salary FROM sample GROUP BY department;",
  "columns": ["department", "avg_salary"],
  "data": [["Engineering", 106857.14], ["Marketing", 66400.0]],
  "row_count": 5,
  "explanation": "The Engineering department has the highest average salary at ~$106,857.",
  "language": "en"
}
```

---

### `POST /query/voice`
Full pipeline: audio → transcription → SQL → results.

**Form Data:**
- `audio` (required): Audio file with your spoken question

**Response:**
```json
{
  "transcribed_text": "What is the average salary by department?",
  "detected_language": "en",
  "sql_query": "SELECT department, AVG(salary) FROM sample GROUP BY department;",
  "columns": ["department", "AVG(salary)"],
  "data": [["Engineering", 106857.14]],
  "row_count": 5,
  "explanation": "Engineering has the highest average salary."
}
```

---

## Arabic Support

The system fully supports Arabic. Example:

```bash
curl -X POST "http://localhost:8000/query/text" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "ما هو متوسط الراتب لكل قسم؟",
    "language": "ar"
  }'
```

---

## Error Codes

| Status | Meaning |
|--------|---------|
| 400 | Bad request (no dataset loaded, invalid file type) |
| 422 | Unprocessable entity (dataset parse error) |
| 500 | Internal server error (model failure, SQL error) |

---

## Running the API

```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

Then open: http://localhost:8000/docs (Swagger UI)
