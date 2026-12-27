# MemoryChain

Small, runnable Python examples for learning how conversational context can be
managed with LangChain. The examples progress from a chat with no memory to
checkpointed agent state, summarized history, a fixed-size message window, and
approximate token-budget trimming.

## Getting started

This project requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
From the repository root, install the locked dependencies:

```powershell
uv sync
```

Choose a provider in `config.json` (`ollama`, `openai`, or `gemini`). The shared
loader in `src/memorychain/utility/loadllm.py` reads that configuration. For
OpenAI or Gemini, put the corresponding `OPENAI_API_KEY` or `GOOGLE_API_KEY` in
a local `.env` file; do not commit credentials. For Ollama, run Ollama locally
and make the configured model available.

Run an example from the repository root in an interactive terminal:

```powershell
uv run python src/memorychain/00_no_memory.py
uv run python src/memorychain/01_basic_memory.py
uv run python src/memorychain/02_summary_memory.py
uv run python src/memorychain/03_buffer_window_memory.py
uv run python src/memorychain/04_token_buffer_memory.py
```

Each program prompts for messages until you enter `exit` or `quit`. It needs
the selected model provider to be configured and reachable. The examples keep
memory in process only: it is not written to a database and is lost when the
program exits.

## Example files and what they teach

| File | Method and behavior |
| --- | --- |
| `src/memorychain/00_no_memory.py` | Builds a prompt → model → string-output chain and invokes it independently for each user message. Earlier turns are not supplied to the model. |
| `src/memorychain/01_basic_memory.py` | Uses LangChain's `create_agent` with no tools and a LangGraph `InMemorySaver` checkpointer. Each invocation passes a `thread_id`, so the agent can continue that thread's messages; the script prints the saved state at the end. This is the agent/checkpoint approach, not a vector database. |
| `src/memorychain/02_summary_memory.py` | Wraps a prompt/model/parser chain with `RunnableWithMessageHistory`. A per-session `InMemoryChatMessageHistory` stores turns. After more than eight messages, the script asks the model for a short summary and replaces the stored history with that summary. This is a simple threshold-based demonstration, not automatic LangChain summarizing memory. |
| `src/memorychain/03_buffer_window_memory.py` | Uses `RunnableWithMessageHistory` and trims stored history to the last four messages when history is retrieved. A message is one user or assistant message, so four messages are normally two exchanges. |
| `src/memorychain/04_token_buffer_memory.py` | Uses the same runnable/history pattern and `tiktoken`'s `cl100k_base` encoding to estimate stored-history size. While the estimate is over 250 tokens, it removes the oldest two messages. This is approximate trimming, not the provider's exact context-window accounting. |
| `src/memorychain/utility/loadllm.py` | Loads `.env`, reads `config.json` relative to the repository, and creates the configured Ollama, OpenAI, or Gemini chat model. Unsupported provider names raise `ValueError`. |
| `src/memorychain/__init__.py` | Defines the package's `main()` entry point, which currently prints a greeting; it does not launch a memory example. |
| `src/memorychain/utility/__init__.py` | Empty package marker for the shared utility module. |

### Repository configuration and support files

- `config.json` selects the model provider and contains its model and generation
  options. Keep secrets in `.env`, not in this file.
- `pyproject.toml` declares Python 3.12+, the package dependencies, and the
  `memorychain` console entry point.
- `uv.lock` pins the resolved dependency versions used by `uv sync`.
- `.python-version` records the project's Python version preference.
- `.env` is a local environment-variable file consumed by `load_dotenv`; keep
  its contents private.
- `.gitignore` excludes local/generated files from version control.
- `LICENSE` contains the project's license.
- `README.md` documents setup and the learning examples.

## Agent/checkpointer vs. runnable/history

`01_basic_memory.py` demonstrates the newer agent-style API:

- `create_agent(...)` creates the agent; the empty `tools` list means this
  particular example does not call tools.
- `InMemorySaver` checkpoints state in memory. The `thread_id` in
  `configurable` identifies which conversation state to resume.
- The agent API is useful when building an agent that may use tools and needs
  graph/thread state. Here it is used only for conversational continuity.

Examples `02`–`04` demonstrate `RunnableWithMessageHistory` instead. It wraps a
normal runnable chain, calls a history getter using a `session_id`, provides
that history to the prompt, and records the new turn. The application code
controls the storage and pruning policy (summary, message count, or token
estimate). These examples do not create an agent/tool loop.

The `warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)`
lines in examples `02`, `03`, and `04` ask Python to ignore subsequent warnings
of that specific LangChain deprecation-warning category in those processes.
They do not fix or replace deprecated APIs, suppress every warning or error, or
enable the runnable-history behavior. `RunnableWithMessageHistory` and the
agent API are chosen explicitly by the code. Example `01` does not install this
warning filter.

## How the data is processed

### Chat message and response

```mermaid
flowchart LR
    U[User text] --> H{Example}
    H -->|00: no history| P[Build prompt for this turn]
    H -->|01: agent| A[Agent receives user message]
    H -->|02-04: runnable| R[Load session history]
    R --> T[Apply summary, window, or token trimming]
    T --> P
    P --> M[Configured chat model]
    A --> M
    M --> O[Assistant response]
    O -->|01| C[Checkpoint thread state]
    O -->|02-04| S[Append turn to session history]
    O -->|00| D[Print response; no history saved]
```

The model response is text in these examples. The agent stores messages in its
checkpoint; runnable examples store messages in
`InMemoryChatMessageHistory`. In all cases those stores are in-memory only.

### Token-counted memory (example `04`)

```mermaid
flowchart TD
    X[Stored message text] --> E[tiktoken cl100k_base encode]
    E --> I[Integer token IDs]
    I --> N[Count IDs across stored message text]
    N --> Q{Estimate above 250 and more than 2 messages?}
    Q -->|Yes| Z[Remove oldest 2 messages]
    Z --> E
    Q -->|No| P[Format retained history with current user input]
    P --> L[Chat model generates response]
    L --> O[Display response and save turn]
```

Here the integer IDs are used to count tokens; the script does not send those
IDs directly to the model. The configured chat-model integration handles
provider-specific request encoding. The estimate counts message text only: it
does not include role/format overhead, the new prompt/input before invocation,
or model-specific tokenization. Trimming happens when the history is loaded,
so a turn can temporarily push the stored history above the printed estimate
until the next history lookup.

### Integer-vector distinction

Token IDs are integers produced by a tokenizer, not semantic embedding vectors.
The repository uses token IDs only for approximate counting in example `04`.
It has no embedding model, vector store, similarity search, or retrieval flow.
For contrast, a typical embedding-based retrieval flow would look like this,
but it is **not implemented or runnable in this project**:

```mermaid
flowchart LR
    D[Documents] --> E[Embedding model]
    E --> V[Store document embedding vectors]
    U[User query] --> Q[Embedding model]
    Q --> QV[Query vector]
    QV --> S[Similarity search over stored vectors]
    V --> S
    S --> C[Relevant text chunks]
    C --> L[Chat model with query and retrieved context]
    L --> R[Text response]
```

An embedding vector represents semantic features and is compared with other
vectors to retrieve related text. It is distinct from a list of token IDs, which
represents tokenizer pieces and is used here only for counting.
