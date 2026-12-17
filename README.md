# Gemini AI Chat Application (Module 03)

A professional, responsive AI chat web application built with **Python**, **Streamlit**, and the official **Google GenAI Python SDK (`google-genai`)**.

## Key Features

- **Official `google-genai` Integration**: Supports multi-turn conversations, live response streaming, and system instructions (`GenerateContentConfig`).
- **Secure API Key Management**: Reads `GEMINI_API_KEY` from `.env` via `python-dotenv`; `.env` is excluded in `.gitignore` and `.env.example` provides a safe template.
- **Conversation History & Sidebar Navigation**: Create new chats (`+ New Chat`), switch between previous conversations, auto-title threads, clear history, and export conversations as JSON.
- **Configurable Model Parameters**: Choose between supported Gemini models (`gemini-3.7-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-pro-preview`, `gemini-2.5-flash`, `gemini-2.5-pro`), tune `temperature`, `top_p`, `max_output_tokens`, context window turns, and select or customize system prompt presets.
- **Structured Response Mode**: Enforces a Pydantic `StructuredResponse` JSON schema (`summary`, `detailed_answer`, `key_points`, `category`, `confidence`, `follow_up_questions`) rendered as interactive UI cards with clickable follow-up prompts.
- **Error Handling & Cost Awareness**: Maps Gemini `APIError` codes (`401`/`403`, `404`, `429`, `5xx`), timeouts, and missing-key states to friendly messages; tracks token usage, latency, estimated USD cost, and session budget warnings.

## Project Structure

```text
LLM-Chat-Application/
├── app.py                      # Streamlit entry point & chat orchestration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes .env, .venv, caches, exports
├── README.md                   # Project documentation
├── assets/
│   └── styles.css              # Theme-adaptive responsive CSS
├── src/
│   ├── __init__.py
│   ├── config.py               # Env loading, model catalog & reference pricing
│   ├── models.py               # ChatMessage, ModelParameters, TokenUsage, LLMResult
│   ├── schemas.py              # Pydantic StructuredResponse schema & parser
│   ├── cost_tracker.py         # Per-turn & session cost calculation
│   ├── history_manager.py      # HistoryManager, context trimming & ConversationStore
│   ├── llm_client.py           # google-genai client wrapper & error mapping
│   └── ui/
│       ├── __init__.py
│       ├── sidebar.py          # New Chat, conversation list, model & parameter controls
│       └── chat_view.py        # Metrics bar, message bubbles & structured cards
└── tests/
    ├── test_cost_tracker.py
    ├── test_history_manager.py
    ├── test_llm_client.py
    ├── test_schemas.py
    └── test_stage1.py
```

## Setup & Running Locally

### 1. Create and activate the virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` (if not already present) and add your Gemini API key from Google AI Studio:

```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_DEFAULT_MODEL=gemini-3.7-flash
SESSION_BUDGET_USD=1.00
```

> Never commit `.env` to version control.

### 3. Run the unit tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Launch the Streamlit application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
