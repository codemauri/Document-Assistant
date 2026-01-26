# Document Assistant

A multi-agent document processing system built with LangChain and LangGraph that can answer questions, summarize documents, and perform calculations on financial and healthcare documents.

## Getting Started

Instructions for how to get a copy of the project running on your local machine.

### Dependencies

```
langchain>=0.2.0
langgraph>=0.6.7
langchain-openai>=0.1.0
langchain-core>=0.2.0
pydantic>=2.0.0
python-dotenv>=1.0.0
openai>=1.0.0
print-color>=0.4.6
```

### Installation

1. Clone the repository and navigate to the project:
```bash
cd project/starter
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

5. Run the assistant:
```bash
python main.py
```

## Implementation Decisions

### Multi-Agent Architecture

The system uses a router-based architecture where a single intent classifier directs user requests to one of three specialized agents. This approach was chosen over a single monolithic agent because:

- Each agent has a focused system prompt tailored to its task, improving response quality
- Tools can be shared across agents while prompts remain specialized
- The routing logic is explicit and testable via the `classify_intent` node

### Pydantic Schemas for Structured Output

All LLM responses are enforced through Pydantic models using `llm.with_structured_output(Schema)`. This ensures:

- **Type safety**: Fields like `confidence` are constrained to floats between 0 and 1 using `Field(ge=0, le=1)`
- **Intent restriction**: `UserIntent.intent_type` uses `Literal` types to restrict values to valid options only
- **Consistent response format**: Every agent returns a predictable structure that downstream code can rely on

The key schemas are:
- `UserIntent` - Classifies user requests with intent_type, confidence, and reasoning
- `AnswerResponse` - Q&A responses with question, answer, sources, confidence, and timestamp
- `SummarizationResponse` - Summaries with key points and document references
- `CalculationResponse` - Math results with expression, result, explanation, and units

### Tool Design

Tools use the `@tool` decorator pattern with input validation. The calculator tool validates expressions against a whitelist of safe characters before calling `eval()` to prevent code injection. All tools log their usage via `ToolLogger` for debugging and audit purposes.

### Tool API Reference

**document_search**

| Parameter     | Type    | Required | Description                                                        |
|---------------|---------|----------|--------------------------------------------------------------------|
| `query`       | str     | Yes      | Search query (e.g., "invoices over $50,000")                       |
| `search_type` | Literal | No       | One of: "keyword", "type", "amount", "amount_range", "all"         |
| `doc_type`    | str     | No       | Filter by document type (e.g., "invoice", "contract", "claim")     |
| `min_amount`  | float   | No       | Minimum amount for range queries                                   |
| `max_amount`  | float   | No       | Maximum amount for range queries                                   |
| `comparison`  | Literal | No       | One of: "over", "under", "between", "exact", "approximate"         |
| `amount`      | float   | No       | Target amount for comparison queries                               |

**document_reader**

| Parameter | Type | Required | Description                                              |
|-----------|------|----------|----------------------------------------------------------|
| `doc_id`  | str  | Yes      | The document ID to retrieve (e.g., "INV-001", "CON-001") |

**calculator_tool**

| Parameter    | Type | Required | Description                                                              |
|--------------|------|----------|--------------------------------------------------------------------------|
| `expression` | str  | Yes      | Mathematical expression using only digits and +-*/().  (e.g., "20000 + 69300") |

**document_statistics**

| Parameter | Type | Required | Description                                            |
|-----------|------|----------|--------------------------------------------------------|
| (none)    | -    | -        | Returns aggregate statistics about the document collection |

## How State and Memory Works

### AgentState

The workflow uses a `TypedDict` called `AgentState` that flows through every node in the graph. Key fields include:

- `messages` - Uses LangGraph's `add_messages` annotation to automatically accumulate conversation messages across nodes
- `actions_taken` - Uses `operator.add` reducer to accumulate the names of each node that executes (e.g., `["classify_intent", "qa_agent", "update_memory"]`)
- `intent` - Stores the classified `UserIntent` for routing decisions
- `next_step` - Controls which node executes next via conditional edges
- `conversation_summary` - Updated by `update_memory` to maintain context across turns
- `active_documents` - Tracks which document IDs are relevant to the current conversation

### State Reducers

Two fields use reducers for accumulation rather than replacement:
- `Annotated[List[BaseMessage], add_messages]` - Messages from all nodes are merged into a single history
- `Annotated[List[str], operator.add]` - Each node appends its name to `actions_taken`, producing a full execution trace

### Persistent Memory with InMemorySaver

The workflow is compiled with `InMemorySaver` as its checkpointer. This means:
- State persists across multiple `workflow.invoke()` calls using a `thread_id`
- The `thread_id` is set to the session's `session_id`, linking conversation persistence to user sessions
- The LLM receives prior conversation context on subsequent turns without re-processing

### Session Persistence

Sessions are serialized to JSON files in `./sessions/` containing conversation history and document context. Tool usage is logged separately to `./logs/` with timestamps and input/output data for each tool call.

## How Structured Outputs Are Enforced

The system uses LangChain's `with_structured_output()` method to force LLM responses into Pydantic models:

1. **Intent Classification**: `llm.with_structured_output(UserIntent)` ensures the classifier returns a valid intent_type, confidence score, and reasoning.

2. **Agent Responses**: Each agent uses `invoke_react_agent()` which passes a response schema (e.g., `AnswerResponse`) to the ReAct agent's `response_format` parameter. The agent uses tools iteratively, then formats its final answer according to the schema.

3. **Memory Updates**: `llm.with_structured_output(UpdateMemoryResponse)` extracts a conversation summary and list of active document IDs from the message history.

This approach eliminates string parsing and ensures every response is validated against type constraints before being used downstream.

## Testing

### Running the Assistant

```bash
python main.py
```

Use the interactive CLI to test different intent types. Available commands:
- `/docs` - List available documents
- `/help` - Show help information
- `/quit` - Exit the assistant

### Integration Tests

Run the automated integration test script to verify end-to-end functionality:

```bash
python test_integration.py
```

This script tests:
1. **Q&A Intent** - Queries a specific invoice and verifies intent classification, tool usage, and response generation
2. **Summarization Intent** - Requests a document summary and verifies correct routing and structured output
3. **Calculation Intent** - Asks for a sum of invoice amounts, verifying calculator tool usage
4. **Memory Persistence** - Asks a follow-up question referencing prior context to verify conversation state is maintained across turns
5. **Output Verification** - Confirms that `./sessions/` and `./logs/` directories are populated with session and tool usage data

Each test asserts:
- The query succeeds (`success: True`)
- The intent is classified correctly
- Actions are recorded in `actions_taken`

### Example Conversations

**Q&A Intent:**
```
You: What is invoice INV-001 about?
Intent: qa (confidence: 0.85)
Actions: ['classify_intent', 'qa_agent', 'update_memory']
Tools Used: ['document_reader']
Response: Invoice INV-001 is for services rendered to Acme Corporation. It includes
Consulting Services ($5,000), Software Development ($12,500), and
Support & Maintenance ($2,500).
```

**Summarization Intent:**
```
You: Summarize the service agreement CON-001
Intent: summarization (confidence: 0.95)
Actions: ['classify_intent', 'summarization_agent', 'update_memory']
Tools Used: ['document_reader']
Response: The service agreement CON-001 is a contract between DocDacity Solutions Inc.
(Provider) and Healthcare Partners LLC (Client), effective from January 1, 2024.
The agreement includes services, terms, and pricing totaling $180,000.
```

**Calculation Intent:**
```
You: What is the sum of invoice INV-001 and INV-002?
Intent: calculation (confidence: 0.95)
Actions: ['classify_intent', 'calculation_agent', 'update_memory']
Tools Used: ['document_reader', 'document_reader', 'calculator_tool']
Response: The sum of invoice INV-001 and INV-002 is $91,300.
```

**Memory Persistence (follow-up question):**
```
You: What was the total I just calculated?
Response: The total you just calculated is $91,300.
Summary: The user inquired about the sum of two invoices, INV-001 and INV-002.
Invoice INV-001 totals $22,000 including tax. Invoice INV-002 totals $69,300
after discounts and tax. The sum was calculated to be $91,300.
```

### Verifying Outputs

After running conversations:
- Check `./sessions/` for saved session JSON files with conversation history
- Check `./logs/` for tool usage logs showing each tool call with inputs and outputs

## Troubleshooting

### Common Issues

**ModuleNotFoundError: No module named 'langchain'**
- Ensure your virtual environment is activated: `source venv/bin/activate`
- Reinstall dependencies: `pip install -r requirements.txt`

**OPENAI_API_KEY not set**
- Copy the example env file: `cp .env.example .env`
- Edit `.env` and add your API key

**Intent classification returning "unknown"**
- Ensure your query is clear and relates to documents
- Try rephrasing with keywords like "summarize", "calculate", or "what is"

**Calculator tool returning validation error**
- Only use digits and basic operators: `+ - * / ( ) .`
- Avoid letters, special characters, or functions like `sqrt`

**Sessions or logs not being created**
- Ensure the directories exist and are writable
- Check that the assistant completed at least one successful query

**Workflow graph errors**
- Verify all node names in `add_edge` match those in `add_node`
- Ensure `next_step` values in agent functions match the conditional edge mappings

## Built With

* [LangChain](https://python.langchain.com/) - Framework for building LLM-powered applications
* [LangGraph](https://langchain-ai.github.io/langgraph/) - Library for building stateful multi-agent workflows
* [OpenAI GPT-4o](https://openai.com/index/hello-gpt-4o/) - Large language model powering the agents
* [Pydantic](https://docs.pydantic.dev/) - Data validation and schema enforcement

## License

[License](../LICENSE.md)
