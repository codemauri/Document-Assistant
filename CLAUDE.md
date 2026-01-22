# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Then add OPENAI_API_KEY

# Run
python main.py
```

No test suite is configured. Verify changes by running `python main.py` and testing with interactive queries.

## Architecture

This is a **multi-agent LangGraph document assistant** that routes user queries to specialized agents (Q&A, Summarization, Calculation) based on intent classification.

### Workflow (LangGraph StateGraph)

```
START → classify_intent → [qa_agent | summarization_agent | calculation_agent] → update_memory → END
```

- **classify_intent**: Uses `llm.with_structured_output(UserIntent)` to route to the correct agent node via `next_step` field
- **Agent nodes**: Use `invoke_react_agent()` helper which runs a ReAct loop with bound tools and enforces structured output (AnswerResponse, SummarizationResponse, CalculationResponse)
- **update_memory**: Summarizes conversation and tracks active documents
- **State persistence**: `InMemorySaver` checkpointer keyed by `thread_id` (= session_id)

### Key Patterns

- **AgentState** (TypedDict): Flows through all nodes. Uses `Annotated[List, add_messages]` for message accumulation and `Annotated[List[str], operator.add]` for `actions_taken` reducer.
- **Structured Output**: All LLM calls use `llm.with_structured_output(PydanticModel)` — never parse free text.
- **Tools**: Created with `@tool` decorator. Available: `document_search`, `document_reader`, `document_statistics`, `calculator`. Tools are bound to agents via `llm.bind_tools()`.
- **Prompts**: `get_chat_prompt_template(intent_type)` returns the correct ChatPromptTemplate based on intent. System prompts defined as constants in `prompts.py`.
- **Sessions**: Persisted to `./sessions/{session_id}.json`. Tool usage logged to `./logs/`.

### Module Responsibilities

| File | Role |
|------|------|
| `main.py` | CLI entry point, session management, result display |
| `src/schemas.py` | Pydantic models (responses, intent, session state) |
| `src/agent.py` | LangGraph graph definition, node functions |
| `src/assistant.py` | `DocumentAssistant` class orchestrating workflow invocation |
| `src/prompts.py` | Prompt templates per agent type |
| `src/tools.py` | LangChain tool definitions + `ToolLogger` |
| `src/retrieval.py` | `SimulatedRetriever` with in-memory sample documents |

### Config Propagation

The `config` dict passed to `workflow.invoke()` carries:
- `config["configurable"]["thread_id"]` — session ID for checkpointer
- `config["configurable"]["llm"]` — the ChatOpenAI instance
- `config["configurable"]["tools"]` — list of bound tools

Node functions extract these via `config["configurable"]["llm"]` etc.

### Sample Documents

5 hardcoded documents in `SimulatedRetriever._load_sample_documents()`:
- INV-001, INV-002, INV-003 (invoices, $20K–$214.5K)
- CON-001 (service agreement, $180K)
- CLM-001 (insurance claim, $2,450)

### Environment Variables (.env)

- `OPENAI_API_KEY` — required
- `MODEL_NAME` — defaults to `gpt-4o`
- `TEMPERATURE` — defaults to `0.1`
- `SESSION_STORAGE_PATH` — defaults to `./sessions`
