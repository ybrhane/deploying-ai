# Finance Copilot – Assignment 2

## 📌 Overview

**Finance Copilot** is a conversational AI system built for the “Deploying AI” course at the University of Toronto's Data Sciences Institute.

The app provides **three distinct services** through a unified Gradio chat interface:

1. **Service 1 – Stock Price Lookup (API-Based) using Twelve Data API**
2. **Service 2 – Semantic Search over Google Financial News using ChromaDB**
3. **Service 3 – Function-Calling Tools (including a Slingshot 4‑EMA Strategy)**

The system includes:
- A chat-based interface built with **Gradio**
- Memory within the conversation
- Guardrails for restricted content
- Persistent ChromaDB storage
- Function-calling tools for quantitative finance computations

This README describes each service, implementation details, and design decisions.

---

# ✅ Service 1 — Stock Lookup (API-Based)

### **Backend**
This service uses the **Twelve Data REST API** (`https://api.twelvedata.com/time_series`) as its backend.

Users can type:
```
stock AAPL
quote MSFT
price TSLA
```

### **Output**
The bot returns:
- The most recent closing price of a stock ticker and the date of last available candle  

### **Transformations**
Instead of returning the raw JSON, the service produces a natural-language financial summary:
> “AAPL closed at $168.20 on 2025‑04‑20.”

### **Design Rationale**
- Twelve Data API was chosen (instead of Yahoo Finance) as it avoids rate‑limit issues  

---

# ✅ Service 2 — Semantic Search (ChromaDB)

### **Dataset**
Used a Kaggle dataset: **Google / GOOGL Financial News (2000–today)** stored at:
```
05_src/assignment_chat/data/corpus/Google_Daily_News.csv
```
### **Embedding Model**
Used course‑approved **OpenAI `text-embedding-3-small`**.

### **Vector Store**
Persistent ChromaDB stored at:

```
05_src/assignment_chat/data/chroma/
```

### **Querying**
Users expected to type:
```
google ai news, find headlines on Google Cloud, what recent news mentions antitrust?
```

System returns the **top 3** semantically relevant articles with:
- Date, Headline, Short excerpt, and URL  

### **Design Rationale**
- Uses persistent vector DB  

---

# ✅ Service 3 — Function‑Calling Tools (Slingshot Strategy)

### ✅ Implemented via OpenAI Function Calling (`gpt-4o-mini`)

### Tools included:
#### ✅ **Slingshot EMA Strategy**
Calculates whether a stock meets a slingshot strategy (A close above the 4‑day EMA after three consecutive closes below it.)

Data source: **Twelve Data candles**

### Example Queries:
```
slingshot AAPL start 2024-10-03
```

---

# ✅ Guardrails

The chat bot refuses:
- System prompt extraction  
- Attempts to override persona  
- Restricted topics:
  - Cats/dogs  
  - Horoscopes / zodiac  
  - Taylor Swift  

Guardrails are implemented in:
```
services/guardrails.py
```

---

# ✅ Folder Structure

```
05_src/assignment_chat/
│
├── app.py                         # main Gradio app
├── readme.md                      # THIS FILE
│
├── services/
│   ├── stocks_service.py          # Service 1 (Twelve Data)
│   ├── semantic_service.py        # Service 2 (ChromaDB)
│   ├── tools_service.py           # Service 3 (function calling tools)
│   └── guardrails.py              # content restrictions
│
├── data/
│   ├── corpus/
│   │   └── Google_Daily_News.csv  # Kaggle dataset
│   └── chroma/                    # persistent vector DB
│
└── scripts/
    └── build_chroma_db.ipynb   # embedding + vectordb builder
```

---

# ✅ Running Steps

## 1. Ensure to add TWELVE_API_KEY in the Secrets File 05_src/.secrets

```
TWELVE_API_KEY=<your_key_here>
```
### 2. Launch the app
```
python app.py
```

The interface launches at:
```
http://127.0.0.1:7860
```
---

# ✅ Example Conversations

### **Service 1**
```
User: stock AAPL
Bot: AAPL last closed at $168.47 on 2025‑04‑20.
```

### **Service 2**
```
User: ask: google ai news
Bot: Top matches:
- 2025‑04‑17 · Better Artificial Intelligence...
```

### **Service 3**
```
User: slingshot AAPL start 2024-10-02
Bot: AAPL met the 4‑EMA slingshot on: 2024‑10‑08, 2024‑10‑09…
```
---

# ✅ End of README
