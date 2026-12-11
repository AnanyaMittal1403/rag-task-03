# Task 03: Retrieval-Augmented Generation (RAG) Grounded Q&A

A lightweight, source-grounded Question-Answering script built with Python and the official Google GenAI SDK (`google-genai`). It answers questions strictly from a local knowledge base (`document.txt`), displays retrieved source passages with similarity scores, and refuses to answer when information is missing from the document.

## Features
- **Chunking & Embeddings:** Splits `document.txt` into semantic paragraph chunks with overlap fallback and embeds them using `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types).
- **Transparent Source Retrieval:** Computes cosine similarity via NumPy and displays the top matching passages before generating an answer.
- **Grounded Generation & Hallucination Guardrails:** Uses `gemini-2.5-flash` at `temperature=0.0` with strict system instructions and a similarity threshold (`0.45`) so out-of-scope questions return `"Not in the documents."`.

## Setup & How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Gemini API key:**
   - **Linux/macOS:**
     ```bash
     export GEMINI_API_KEY="your_api_key_here"
     ```
   - **Windows (Command Prompt):**
     ```cmd
     set GEMINI_API_KEY=your_api_key_here
     ```
   - **Windows (PowerShell):**
     ```powershell
     \$env:GEMINI_API_KEY="your_api_key_here"
     ```

4. **Run the script:**
   ```bash
   python main.py
   ```
   The script automatically runs 3 demo queries (2 answerable from the policy and 1 out-of-scope query) and then opens an interactive Q&A prompt.

## Design Decisions
- **Pure NumPy Vector Search:** Used NumPy cosine similarity instead of heavy external vector databases to keep setup fast, portable, and easy for reviewers to run.
- **Dual Guardrails:** Combined a minimum cosine similarity threshold with `temperature=0.0` prompt constraints to guarantee an honest `"Not in the documents."` response when asked about topics not covered in `document.txt`.
