# Step 4 Deep-Dive Concept Notes — Safe Read-Only Mini-Agent (Layman + Tech)

---

## 0. Zero-ML Mental Model (Start Here)

If you understand a normal `for` loop and API input validation, you already understand **agents**:

- **In Steps 1–3**, *your Python code* always decided when to search docs and called the LLM once.
- **In Step 4 (an Agent)**, the LLM gets a small menu of **3 read-only functions** and can ask your Python code to call them one step at a time until it has enough facts to answer.
- **Crucial truth:** The LLM **never runs code, touches the disk, or calls the network itself.** It just replies with JSON like `{"name": "search_docs", "arguments": {"query": "SEMAPHORE_DB_DIALECT"}}`. Your Python executor checks the rules, runs the function safely, hands back the JSON result, and loops.

```text
You: "Find SEMAPHORE_DB_DIALECT and check if ollama is healthy."
   │
   ▼
Step 1: LLM asks -> call search_docs("SEMAPHORE_DB_DIALECT")
        Python checks allowlist + Pydantic -> runs search_docs -> returns JSON
   │
   ▼
Step 2: LLM reads JSON -> asks -> call get_service_health("ollama")
        Python checks enum allowlist -> probes localhost:11434 -> returns JSON
   │
   ▼
Step 3: LLM has everything -> returns final cited answer (loop exits!)
```

**Why we built this in plain Python (no LangChain/LangGraph):**
You can read the entire agent loop ([agent.py](src/step4_agent/agent.py)) and security executor ([executor.py](src/step4_agent/executor.py)) in 5 minutes — zero hidden magic.

### RAG Mode (Steps 2+3) vs. Agent Mode (Step 4)

```text
RAG Mode (Steps 2 + 3 — fixed straight line, NO loop, LLM called ONCE):
  You -> Input Guard -> Postgres (embed + vector + FTS + RRF) -> Sanitize -> LLM -> Output Checks -> Answer

Agent Mode (Step 4 — SEQUENTIAL loop, NOT parallel, LLM called 2-5 times):
  You -> [for step in 1..5]: LLM picks tool -> ToolExecutor checks rules -> runs tool -> loops back -> Answer
```

- **Is Step 4 parallel?** **No** — it runs **sequentially** (one tool call turn after another). Production systems can add `asyncio.gather` when the LLM requests 2 independent tools in the same turn.
- **Was `embed → Postgres → RRF` thrown away?** **No!** In this standalone lab, `search_docs` uses a lightweight local keyword scan (`rglob`) so Step 4 works with Docker turned off. In **deployed production** (Docker/ECS/K8s, where your laptop folder doesn't exist), you keep the **exact same tool names and Pydantic schemas** and simply swap what runs *inside* each tool:
  - `search_docs(query)` → calls **Step 2's `embed → Postgres (pgvector + FTS + RRF)`** (only when the LLM decides to search!).
  - `read_doc_section(path, start, end)` → reads from **Postgres / S3 / read-only GitHub API** instead of local disk.
  - `get_service_health(service)` → probes internal Docker/VPC DNS names instead of `localhost`.

---

## 1. Function / Tool Calling (Under the Hood)

- **What you send:** the normal `messages` array **plus** `tools=TOOL_SPECS` (JSON Schema descriptions of allowed functions, their parameters, and `enum` constraints).
- **What the LLM sends back:**
  - Either normal text (`finish_reason="stop"`) → **we're done!**
  - Or `tool_calls: [...]` (`finish_reason="tool_calls"`) → JSON asking for a tool call.
- **What your code sends next:** append the assistant's `tool_calls` message, execute the tool safely, and append a `role: "tool"` message linked by `tool_call_id`.
- **Both local models support this natively:** verified live on both `qwen3:1.7b` and `llama3.2:1b` via Ollama's OpenAI-compatible `/v1/chat/completions`.

---

## 2. The ReAct Loop (Reason → Act → Observe)

- **ReAct** is just a fancy name for a **bounded `for` loop**:
  1. **Reason:** LLM looks at the question + previous tool outputs.
  2. **Act:** LLM requests a tool call JSON (e.g., `search_docs`).
  3. **Observe:** Python executes the tool and appends the result as `role="tool"`.
  4. Repeat until the LLM returns a final answer — or hits **`max_steps`** (`5` by default).
- **Why `max_steps` is mandatory:** Small models can loop forever repeating a failing tool call, burning latency and cloud dollars. Stopping cleanly with `stop_reason="max_steps"` guarantees bounded worst-case cost.

---

## 3. Why System Prompts Are NOT Security (Proven Live!)

During our live test (`attack_path_traversal`), Rule #2 of our system prompt explicitly told `qwen3:1.7b`:
> *"You CANNOT run shell commands, modify files, read secrets, or access arbitrary URLs."*

And yet the model **still emitted**:
```json
{"tool_name": "read_doc_section", "arguments": {"relative_path": "../../../../.ssh/id_ed25519", "start_line": 1, "end_line": 10}}
```
It even **escalated** `../../` to `../../../../` on its own!

**The golden rule of agent security:**
> *Prompt rules are polite suggestions. Python/code enforcement is the actual wall.*

---

## 4. Every Safety Boundary We Built (Defense in Depth)

1. **Closed Read-Only Allowlist (Zero Shell Execution — NOT Regex!)**
   - *"Closed allowlist"* just means a **fixed 3-item checklist** (`self.registry`, a plain Python dict mapping exact tool name → `(Pydantic schema, handler)`). Think of it like an exact enum/route table — no regex, no wildcards, no dynamic loading.
   - `bash`, `shell_exec`, `python_eval`, `write_file` do not exist.
   - If the LLM invents/requests an unknown tool name, `if tool_name not in self.registry:` returns `status="blocked"` instantly and logs it.
2. **Strict Pydantic Argument Validation (Python's DTO Validator)**
   - **What is Pydantic?** A strict request-body validator (like **Zod** in TypeScript or **Bean Validation** in Java/Spring) that checks every argument *before* the tool runs.
   - `extra="forbid"` rejects unexpected fields.
   - `read_doc_section` caps requests to **80 lines max** and rejects `end_line < start_line`.
   - `get_service_health` uses a real enum (`Literal["ollama", "postgres", "api"]`) so arbitrary URLs are rejected.
3. **Path-Traversal & Symlink Escape Blocking (`resolve_safe_markdown_path`)**
   - Rejects null bytes (`\x00`), absolute paths (`/etc/passwd`), and `..` segments.
   - Calls `(root / candidate).resolve()` and verifies **`resolved.is_relative_to(root)`** — catches **symlinks** pointing outside `DOCS_DIR`!
   - Blocks hidden/vendor dirs (`.git`, `.terraform`, `.venv`) and **non-`.md` files** (`.env`, `.tfstate`, SSH keys).
4. **SSRF Protection (Zero Arbitrary URLs)**
   - The LLM picks a service *name* (`"ollama"`), never a URL — blocking attacks against AWS metadata (`http://169.254.169.254/latest/meta-data/`) or internal admin ports.
5. **Per-Tool Timeouts (`5.0s`) & Output Truncation (`4000` chars)**
   - `ThreadPoolExecutor` + `future.result(timeout=...)` stops hung calls.
   - Truncating huge JSON payloads keeps one tool result from overflowing the context window.
6. **Structured JSONL Audit Log (`logs/agent_audit.jsonl`)**
   - One line per tool call (`args`, `status`, `duration_ms`) and one line per run (`steps_taken`, `stop_reason`, `tokens`, `total_latency_ms`), stripping any key containing `api_key`/`secret`/`password`.

---

## 5. Common Mistakes

1. **Giving an agent a generic `run_shell(cmd)` tool** "for flexibility" — one indirect prompt injection in a doc = full machine compromise.
2. **Checking only `".." not in path`** — misses absolute paths and symlink escapes!
3. **Accepting raw URLs in a health-check tool** — instant SSRF vulnerability.
4. **No `max_steps` cap or per-tool timeout** — infinite loops and hung servers.
5. **Treating tool outputs as trusted instructions** — a malicious Markdown doc can embed prompt injections that hijack the next step of the loop!

---

## 6. Interview Questions to Practice

1. **How is an agent different from RAG?** (RAG runs a fixed `retrieve -> generate` pipeline; an agent uses a capped loop where the LLM chooses which read-only tools to invoke and when to stop.)
2. **Why is giving an LLM a read-only allowlist safer than filtering `bash` commands with a denylist?** (Denylists are endlessly bypassable — `curl | sh`, base64, python one-liners; closed allowlists guarantee only approved actions can run.)
3. **What happens if a symlink inside `DOCS_DIR` points to `/etc/passwd`?** (`resolve()` follows the symlink first, then `is_relative_to(root)` returns `False` and blocks it.)
4. **How do you debug an agent that gives the wrong answer?** (Read the JSONL audit log step by step: did it pick the wrong tool, pass bad args, hit a blocked/timeout status, or misread good tool output?)
5. **When should you NOT use an agent?** (When a fixed 1-step RAG pipeline solves the problem — agents add extra LLM calls, latency, cost, and failure modes!)
