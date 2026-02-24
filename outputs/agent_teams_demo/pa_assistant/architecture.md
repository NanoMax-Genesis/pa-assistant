# PA Assistant -- Architecture

Comprehensive technical architecture documentation for the PA Assistant
project, a multi-channel AI personal assistant built for Prompt Advisers.

---

## 1. System Overview

PA Assistant is an asynchronous, multi-channel AI personal assistant that
combines large language model capabilities with persistent memory, a
human-in-the-loop approval system, and a library of business-specific skills.
It is designed to run as a single Python process that simultaneously serves
a terminal CLI, WhatsApp, and Telegram.

### Design Principles

- **Gateway-centric**: All messages flow through a single central hub.
- **Offline-first**: Fully functional with a local Ollama instance; cloud
  providers are optional.
- **Memory-augmented**: Business context and learned facts are injected into
  every LLM call via layered prompt composition.
- **Human-in-the-loop**: Write, execute, send, and social actions require
  explicit user approval before execution.
- **Pluggable**: Channels, providers, skills, and agents can be added or
  removed without modifying the core framework.

### Technology Stack

| Layer       | Technology                                           |
|-------------|------------------------------------------------------|
| Language    | Python 3.11+                                         |
| Async       | asyncio (single event loop)                          |
| LLM         | Anthropic Claude API, Ollama (local)                 |
| Storage     | SQLite (WAL mode) + FTS5 via aiosqlite               |
| CLI         | Rich (panels, tables, Markdown, spinners)            |
| WhatsApp    | Neonize (Python bindings for Whatsmeow / Go)         |
| Telegram    | python-telegram-bot v22.6+ (async-first)             |
| Config      | python-dotenv + frozen dataclass Settings            |
| Testing     | pytest + pytest-asyncio                              |

---

## 2. Data Flow

The following text diagram traces the path of a user message from channel
ingestion through processing to response delivery.

```
                         +------------------+
                         |   User Message   |
                         +--------+---------+
                                  |
                 +----------------+----------------+
                 |                |                 |
           +-----+----+   +------+------+   +------+------+
           |   CLI    |   |  WhatsApp   |   |  Telegram   |
           | channel  |   |  channel    |   |  channel    |
           +-----+----+   +------+------+   +------+------+
                 |                |                 |
                 |   InboundMessage (normalised)    |
                 +----------------+----------------+
                                  |
                        +---------+---------+
                        |                   |
                        |     Gateway       |
                        |                   |
                        | 1. Save to memory |
                        | 2. Slash command? |
                        | 3. Classify skill |
                        | 4. Execute skill  |
                        |    or agent       |
                        | 5. Create reply   |
                        |                   |
                        +---------+---------+
                                  |
              +-------------------+-------------------+
              |                   |                    |
     +--------+------+  +--------+-------+  +---------+-------+
     | Skill         |  | Agent Pipeline |  | Direct LLM      |
     | Registry      |  | (Swarm/Single) |  | Fallback         |
     +--------+------+  +--------+-------+  +---------+-------+
              |                   |                    |
              +-------------------+-------------------+
                                  |
                     +------------+-------------+
                     |                          |
               +-----+------+           +------+-------+
               | MemoryStore |           | Approval     |
               | (persist)   |           | Gate (HITL)  |
               +-----+------+           +------+-------+
                     |                          |
                     +------------+-------------+
                                  |
                        +---------+---------+
                        |                   |
                        |  OutboundMessage  |
                        |                   |
                        +---------+---------+
                                  |
                 +----------------+----------------+
                 |                |                 |
           +-----+----+   +------+------+   +------+------+
           |   CLI    |   |  WhatsApp   |   |  Telegram   |
           | .send()  |   |  .send()    |   |  .send()    |
           +----------+   +-------------+   +-------------+
```

---

## 3. Component Descriptions

### 3.1 Gateway (`src/gateway/router.py`)

The **Gateway** is the central message hub. Every inbound message -- from any
channel -- enters the system through `gateway.ingest()` and is placed onto an
`asyncio.Queue`. A background processing loop dequeues messages and runs them
through a five-step pipeline:

1. **Persist** -- Save the message to `MemoryStore` and `ShortTermMemory`.
2. **Slash commands** -- Check for built-in commands (`/help`, `/learn`,
   `/memory`, `/skills`, `/agents`) and handle them immediately.
3. **Skill classification** -- Ask the `SkillRegistry` to classify intent.
4. **Skill execution** -- If a skill matches with confidence > 0.7, execute
   it and return the result.
5. **Agent fallback** -- If no skill matches, route to the `AgentManager` or
   fall back to a direct LLM completion.

The gateway also manages channel registration and wires each channel's
approval callback into the `ApprovalGate`.

**Key types:**

| Type              | Role                                        |
|-------------------|---------------------------------------------|
| `InboundMessage`  | Normalised incoming message from any channel |
| `OutboundMessage` | Response to be delivered to a channel        |
| `Channel`         | Protocol that every channel must implement    |
| `SkillRegistry`   | Protocol for the skill subsystem              |
| `AgentManager`    | Protocol for the agent pipeline               |

### 3.2 Channels

Channels are adapters that translate platform-specific messaging APIs into
the gateway's canonical `InboundMessage` / `OutboundMessage` types.

#### CLI (`src/cli/interface.py`, `src/cli/display.py`)

- Reads user input via `asyncio.run_in_executor` to avoid blocking the event
  loop.
- Renders responses using the Rich library (panels, Markdown, tables).
- Approval prompts are presented as interactive terminal questions.
- Session ID: `"main"` (single-user).

#### WhatsApp (`src/channels/whatsapp.py`)

- Uses the **Neonize** library (Python bindings for the Go-based Whatsmeow
  library) to connect to WhatsApp via the multi-device protocol.
- Handles QR code pairing on first connection.
- Supports text messages; media messages (images, video, audio, documents,
  stickers) are logged but not currently processed.
- Rate-limited: configurable minimum interval between outbound sends
  (default 1 second) to minimise account suspension risk.
- Approval prompts are sent as text messages; the user replies "yes" or "no".
- Session ID format: `"whatsapp:<chat_jid>"`.

#### Telegram (`src/channels/telegram.py`)

- Uses **python-telegram-bot** v22.6+ (async-first architecture).
- Registers command handlers (`/start`, `/help`, `/skills`, `/learn`,
  `/memory`) plus a general text message handler.
- Filters messages against a configurable allow-list of Telegram user IDs.
- Supports MarkdownV2 formatting with automatic fallback to plain text.
- Long messages are chunked to fit Telegram's 4096-character limit.
- Approval prompts use inline keyboards (Approve / Deny buttons) with
  callback query handlers.
- Session ID format: `"telegram:<chat_id>"`.

### 3.3 Providers (`src/providers/`)

Providers abstract over LLM backends. Every provider implements the
`LLMProvider` abstract base class.

#### Abstract Interface (`src/providers/base.py`)

Defines the canonical data structures used throughout the system:

| Type             | Purpose                                         |
|------------------|-------------------------------------------------|
| `LLMMessage`     | A single conversation message (user/assistant/tool) |
| `ToolCall`       | A tool invocation requested by the model         |
| `ToolResult`     | The result of executing a tool                   |
| `ToolDefinition` | JSON Schema describing a tool the model may call |
| `LLMResponse`    | A non-streaming completion response              |
| `StreamChunk`    | One piece of a streaming response                |

Required methods:

- `complete()` -- Synchronous (single-response) completion.
- `stream()` -- Token-by-token streaming completion.
- `health_check()` -- Lightweight reachability test.

Required properties:

- `name` -- Human-readable identifier (e.g. `"claude"`, `"ollama"`).
- `supports_tools` -- Whether the provider natively supports tool/function
  calling.

#### Claude Provider (`src/providers/claude_provider.py`)

- Connects to the Anthropic Messages API.
- Requires `ANTHROPIC_API_KEY` in the environment.
- Full tool-use support via the Anthropic API's native tool calling.

#### Ollama Provider (`src/providers/ollama_provider.py`)

- Connects to a locally running Ollama instance (default
  `http://localhost:11434`).
- Configurable model (default `llama3.2`).
- No API key required; fully offline.
- Tool support depends on the specific model loaded.

### 3.4 Memory System (`src/memory/`)

Memory is divided into four collaborating components that together provide
persistent storage, ephemeral buffers, and dynamic prompt enrichment.

#### MemoryStore (`src/memory/store.py`)

The foundational persistence layer. A single SQLite database (WAL mode for
concurrent read performance) with four objects:

| Object        | Type                | Purpose                            |
|---------------|---------------------|------------------------------------|
| `sessions`    | Table               | Session metadata (id, created_at)  |
| `messages`    | Table               | Chat messages (role, content, ts)  |
| `facts`       | Table               | Key-value facts (category, key, value) |
| `facts_fts`   | FTS5 Virtual Table  | Full-text search index over facts  |

The FTS5 index is kept in sync via three SQLite triggers (`AFTER INSERT`,
`AFTER DELETE`, `AFTER UPDATE`). Facts are upserted on the composite unique
key `(category, key)`.

Key operations:

- `save_message()` -- Persist a chat message (auto-creates the session).
- `save_fact()` -- Insert or update a fact (upsert).
- `search_facts()` -- Full-text search via FTS5 with relevance ranking.
- `get_facts_by_category()` -- Retrieve all facts in a category.

#### ShortTermMemory (`src/memory/short_term.py`)

An in-memory rolling buffer of recent conversation messages. Each session
gets its own `collections.deque` with a configurable maximum length (default
50 messages). When the deque is full, the oldest messages are silently
discarded.

- **Not persisted** -- this is a volatile cache for the current conversation
  window.
- Provides `get_recent()` which returns `LLMMessage` objects suitable for
  direct inclusion in a provider call.
- Used by the gateway's direct LLM fallback path and available to agents via
  the context dict.

#### LongTermMemory (`src/memory/long_term.py`)

A high-level facade over `MemoryStore` that provides domain-oriented helpers:

- `search(query)` -- Full-text search across all facts.
- `learn(key, value, category)` -- Store or update a single fact.
- `get_business_context()` -- Retrieve all facts in the "business" category.
- `get_client_info(client_name)` -- Search facts filtered to the "clients"
  category.
- `load_business_context(json_path)` -- Bulk import from a JSON file into
  the "business" fact category.

#### ContextBuilder (`src/memory/context.py`)

Assembles the system prompt dynamically from five layers before each LLM
call:

| Layer | Source                     | Content                           |
|-------|----------------------------|-----------------------------------|
| 1     | Static string              | Base persona and communication style |
| 2     | `LongTermMemory.get_business_context()` | Company info, services, team |
| 3     | `LongTermMemory.search(user_message)` | FTS5 results relevant to the user's current message |
| 4     | Skill handler (optional)   | Per-skill instructions and constraints |
| 5     | `datetime.now()`           | Current date and time (UTC)       |

Layers are separated by `---` delimiters. JSON values in facts are pretty-
printed for readability in the prompt.

### 3.5 Skills (`src/skills/`)

The skill system provides intent detection and domain-specific task execution.

#### Skill Registry (`src/skills/registry.py`)

- **`BaseSkill`** -- Abstract base class. Each skill declares `name`,
  `description`, `triggers`, and an `execute()` method.
- **`@skill` decorator** -- Class decorator that injects the metadata
  properties, instantiates the class, and registers it in the global
  `_SKILL_REGISTRY` dict.
- **`SkillRegistry`** -- Public interface. `auto_discover()` imports every
  module in the `src.skills` package, triggering decorator registration.
  Provides `get_skill()`, `list_skills()`, and `get_skill_descriptions()`.
- **`SkillResult`** -- Canonical return type with `content`, `metadata`,
  `requires_approval`, and `approval_description` fields.

#### Intent Detection (`src/skills/intent.py`)

- **`IntentDetector`** -- Sends the user's message, together with a formatted
  catalogue of available skills (names, descriptions, trigger phrases), to the
  LLM and asks for a JSON classification.
- Returns `skill_name`, `confidence` (0.0--1.0), `parameters` (extracted
  entities), and `reasoning`.
- Confidence threshold: **0.7**. Below this, the message is routed to the
  general agent pipeline instead.
- Low temperature (0.1) is used for deterministic classification.

#### Registered Skills (8 total)

| Module               | Skill Name         | Description                                    |
|----------------------|--------------------|------------------------------------------------|
| `draft_email.py`     | `draft_email`      | Draft professional emails with business context |
| `content_repurpose.py` | `content_repurpose` | Repurpose content for LinkedIn, Twitter, blog |
| `meeting_prep.py`    | `meeting_prep`     | Generate agendas, briefing docs, talking points |
| `proposal_writer.py` | `proposal_writer`  | Write client proposals with company capabilities |
| `schedule_check.py`  | `schedule_check`   | Review and summarise schedule and commitments  |
| `community_pulse.py` | `community_pulse`  | Monitor and summarise community activity       |
| `invoice_reminder.py`| `invoice_reminder` | Draft payment reminders and follow-ups         |
| `research.py`        | `research`         | Research topics and produce structured summaries |

### 3.6 Agents (`src/agents/`)

Agents are autonomous processing units that use LLM tool-calling loops to
accomplish complex tasks.

#### BaseAgent (`src/agents/base.py`)

Abstract base class that defines the tool-calling loop:

1. Build messages with the agent's system prompt.
2. Call `provider.complete()` with the agent's tool definitions.
3. If the response contains tool calls, request approval (when needed),
   execute each tool, and append the results.
4. Loop until no more tool calls or `max_steps` is reached.
5. Return the final text content.

Subclasses implement four abstract members:

- `name` (property) -- Unique identifier.
- `get_system_prompt()` -- Role-specific system prompt.
- `get_tools()` -- List of `ToolDefinition` objects.
- `_execute_tool(tool_call)` -- Route a `ToolCall` to the right handler.

Supports an optional `on_step` callback for progress reporting.

#### CodingAgent (`src/agents/coding.py`)

- Specialises in software development: reading/writing files, running shell
  commands, searching codebases.
- Tools: `read_file`, `write_file`, `list_directory`, `search_files`,
  `search_code`, `execute_shell`.
- Approval policy: reads are auto-approved; `write_file` requires
  `FILE_WRITE` approval; `execute_shell` requires `SHELL_COMMAND` approval.

#### BrowserAgent (`src/agents/browser.py`)

- Web browsing and research via headless browser automation.
- Can navigate to URLs, extract content, take screenshots, and fill forms.

#### CLIAgent (`src/agents/cli_agent.py`)

- General-purpose command-line task execution.
- Wraps `ShellTool` with a system prompt tailored for system administration
  and automation tasks.

#### SocialMediaAgent (`src/agents/social_media.py`)

- Manages social media posting and monitoring.
- Actions classified as `SOCIAL_POST` require approval before execution.

#### SwarmCoordinator (`src/agents/swarm.py`)

See section 7 (Agent Orchestration) below.

### 3.7 Tools (`src/tools/`)

Low-level capability modules that agents invoke through tool calling.

#### FileSystemTool (`src/tools/file_system.py`)

- `read_file(path)` -- Read file contents (unrestricted).
- `write_file(path, content)` -- Write to a file. Enforces an *allowed
  directories* boundary (`data`, `outputs`, `workspace`, `tmp` by default).
  Writes outside these directories are rejected.
- `list_directory(path)` -- List files and subdirectories with sizes.
- `search_files(directory, pattern)` -- Glob-based file search with
  recursive support. Results capped at 100 entries.

#### ShellTool (`src/tools/shell.py`)

- `execute(command, timeout)` -- Run a shell command via
  `asyncio.create_subprocess_shell`.
- **Safety filter**: Commands are checked against a list of dangerous regex
  patterns before execution (e.g. `rm -rf /`, `sudo`, `mkfs`, `dd`, fork
  bombs, piped remote execution). Matching commands are blocked immediately.
- **Timeout enforcement**: Default 30 seconds. Processes that exceed the
  timeout are killed.
- **Output management**: stdout and stderr are captured separately. Output
  exceeding 10,000 characters (stdout) or 5,000 characters (stderr) is
  truncated.

### 3.8 Approval Gate (`src/gateway/approval.py`)

The human-in-the-loop safety mechanism.

**Action taxonomy:**

| ActionType      | Category   | Policy        |
|-----------------|------------|---------------|
| `READ`          | READ       | Auto-approve  |
| `WRITE`         | WRITE      | Require human |
| `EXECUTE`       | EXECUTE    | Require human |
| `SEND_MESSAGE`  | SEND       | Require human |
| `SOCIAL_POST`   | SOCIAL     | Require human |
| `FILE_WRITE`    | WRITE      | Require human |
| `SHELL_COMMAND` | EXECUTE    | Require human |

**Flow:**

1. Agent calls `approval_gate.request_approval(action_type, description,
   details, channel_id)`.
2. If the action category is READ, return `True` immediately.
3. Otherwise, create an `ApprovalRequest` with a unique UUID.
4. If the originating channel has a registered callback, invoke it and await
   the response (with timeout).
5. If no callback, wait on an `asyncio.Event` for programmatic approval.
6. On timeout (default 300s), deny the request.

Pending requests can also be resolved programmatically via `approve(id)` or
`deny(id)`.

---

## 4. Session Model

Sessions are the unit of conversation isolation. Every channel message is
tagged with a `session_id` that determines its memory scope.

### Session ID Convention

| Channel   | Session ID Format          | Example                        |
|-----------|----------------------------|--------------------------------|
| CLI       | `"main"`                   | `"main"`                       |
| WhatsApp  | `"whatsapp:<chat_jid>"`    | `"whatsapp:1234567890@s.whatsapp.net"` |
| Telegram  | `"telegram:<chat_id>"`     | `"telegram:98765432"`          |

### Session Lifecycle

1. **Creation**: Sessions are created lazily. The first message with a given
   `session_id` triggers `MemoryStore.get_or_create_session()`, which inserts
   a row into the `sessions` table.
2. **Short-term buffer**: `ShortTermMemory` creates a bounded deque for the
   session on first access. The deque holds the most recent 50 messages.
3. **Persistence**: Every message is saved to the `messages` table with its
   `session_id`, `role`, `content`, and `timestamp`.
4. **Isolation**: Sessions never share short-term buffers. Long-term facts
   (the `facts` table) are global -- they represent organisational knowledge,
   not per-conversation state.

### Cross-Channel Continuity

Because long-term facts are global, knowledge learned in one channel is
available in all others. If a user teaches the assistant a fact via WhatsApp
(`/learn business ceo = Jack`), that fact is immediately available in
Telegram and CLI conversations. However, conversation history (short-term
buffer and message log) remains scoped to the originating session.

---

## 5. Memory Architecture

```
+------------------------------------------------------------------+
|                        ContextBuilder                             |
|  Assembles system prompt from layers 1-5                         |
+--------+-----------------------+---------------------------------+
         |                       |
         v                       v
+--------+--------+    +---------+---------+
| ShortTermMemory |    |  LongTermMemory   |
| (in-memory)     |    |  (facade)         |
| deque per       |    |  search/learn/    |
| session         |    |  load business    |
| max 50 msgs     |    |  context          |
+-----------------+    +---------+---------+
                                 |
                       +---------+---------+
                       |   MemoryStore     |
                       |   (SQLite + WAL)  |
                       |                   |
                       | +- sessions ----+ |
                       | +- messages ----+ |
                       | +- facts -------+ |
                       | +- facts_fts ---+ |  <-- FTS5 virtual table
                       |                   |
                       +-------------------+
                                 |
                       +---------+---------+
                       |     pa.db         |
                       |  (single file)    |
                       +-------------------+
```

### Write Path

1. User sends a message.
2. Gateway calls `memory_store.save_message()` (persists to SQLite).
3. Gateway calls `short_term.add()` (appends to in-memory deque).
4. If the user issues `/learn`, `long_term.learn()` calls
   `memory_store.save_fact()`, which upserts the fact and updates the FTS5
   index via triggers.

### Read Path

1. Gateway (or agent) calls `context_builder.build()`.
2. Layer 2: `long_term.get_business_context()` fetches all facts where
   `category = 'business'`.
3. Layer 3: `long_term.search(user_message)` performs FTS5 search with
   tokenised query terms joined by OR. Results are ranked by FTS5's built-in
   `rank` function (BM25-based).
4. `short_term.get_recent()` returns the most recent N messages as
   `LLMMessage` objects for inclusion in the conversation history.

### FTS5 Query Strategy

User messages are tokenised into individual words, each wrapped in double
quotes for literal matching, then joined with `OR`:

```sql
-- User message: "meeting with Sarah about pricing"
SELECT ... FROM facts_fts WHERE facts_fts MATCH '"meeting" OR "with" OR "Sarah" OR "about" OR "pricing"'
ORDER BY rank LIMIT 5
```

This ensures broad recall while FTS5's BM25 ranking surfaces the most
relevant results.

---

## 6. Agent Orchestration -- The Swarm Pattern

### Overview

The `SwarmCoordinator` (`src/agents/swarm.py`) is a meta-agent that
orchestrates multiple specialised sub-agents. Unlike the other agents, which
execute tasks directly, the swarm coordinator plans and delegates.

### Architecture

```
+------------------------------------------------------+
|                 SwarmCoordinator                      |
|                                                      |
|  Tools:                                              |
|    delegate_to_agent(agent_name, task)                |
|    check_agent_status(task_id)                        |
|    synthesize_results(task_ids)                       |
|    list_agents()                                      |
|                                                      |
|  Sub-agents:                                         |
|    +----------+  +---------+  +-----+  +--------+   |
|    |  coding  |  | browser |  | cli |  | social |   |
|    +----------+  +---------+  +-----+  +--------+   |
+------------------------------------------------------+
```

### Delegation Flow

1. **Decomposition**: The swarm receives a complex user request. Using its
   system prompt (which lists all available agents and their capabilities), it
   uses the LLM to determine which agents are needed and what tasks to
   delegate.

2. **Delegation**: The swarm calls `delegate_to_agent(agent_name, task)` for
   each sub-task. This tool:
   - Creates a `SubTask` record with a short UUID.
   - Invokes `agent.run()` on the target agent.
   - Stores the result (or error) on the `SubTask`.
   - Returns a preview of the result to the swarm.

3. **Monitoring**: The swarm can call `check_agent_status(task_id)` to inspect
   the status of any delegated task (PENDING, RUNNING, COMPLETED, FAILED).

4. **Synthesis**: Once all sub-tasks are complete, the swarm calls
   `synthesize_results(task_ids)` to combine them. This tool collects the full
   results from all specified tasks and formats them for the LLM, which then
   produces a coherent final response.

### Sub-Task Tracking

Each delegated task is tracked as a `SubTask` dataclass:

```python
@dataclass
class SubTask:
    id: str                          # Short UUID (8 chars)
    agent_name: str                  # Target agent
    task: str                        # Task description
    status: SubTaskStatus            # PENDING / RUNNING / COMPLETED / FAILED
    result: Optional[str]            # Agent's response
    error: Optional[str]             # Error message (if failed)
    created_at: str                  # ISO-8601 timestamp
    completed_at: Optional[str]      # ISO-8601 timestamp
```

### Session Isolation in Swarm

Each delegated task runs in its own session (`swarm_<task_id>`). This prevents
sub-agent conversations from polluting the user's main conversation history
or each other's context windows.

---

## 7. Security Considerations

### 7.1 Approval Gate

The primary security mechanism. All non-read operations require human
confirmation. The gate supports per-channel approval callbacks so that
prompts are presented through the correct interface (terminal, Telegram
inline keyboard, WhatsApp text reply).

### 7.2 File System Boundaries

`FileSystemTool` enforces an allowed-directories boundary for write
operations. By default, agents can only write to `data/`, `outputs/`,
`workspace/`, and `tmp/` relative to the project root. Reads are unrestricted
to allow agents to examine source code and configurations.

### 7.3 Shell Command Safety

`ShellTool` validates every command against a configurable list of dangerous
regex patterns before execution. Blocked patterns include:

- Recursive destructive operations (`rm -rf /`, `rm -rf ~`)
- Privilege escalation (`sudo`, `su root`)
- Disk operations (`mkfs`, `dd`, `format`, `diskpart`)
- Remote code execution (`curl ... | sh`, `wget ... | sh`)
- System control (`shutdown`, `reboot`, `init 0/6`)
- Fork bombs

Commands that match any pattern are rejected before reaching the shell.

### 7.4 Telegram User Filtering

The Telegram channel restricts access to a configurable allow-list of user
IDs (`TELEGRAM_ALLOWED_USERS`). Unauthorised users receive a rejection
message and their messages are not processed.

### 7.5 WhatsApp Rate Limiting

Outbound WhatsApp messages are rate-limited with a configurable minimum
interval (default 1 second) between sends. This reduces the risk of account
suspension due to automated messaging behaviour.

### 7.6 API Key Management

Sensitive credentials (`ANTHROPIC_API_KEY`, `TELEGRAM_BOT_TOKEN`) are loaded
from environment variables or a `.env` file (via python-dotenv). The `.env`
file is excluded from version control via `.gitignore`. A `.env.example`
template is provided with placeholder values.

### 7.7 SQLite WAL Mode

The database uses WAL (Write-Ahead Logging) mode, which allows concurrent
readers without blocking writers. This is important because the gateway's
processing loop, agents, and channels may all access the database
simultaneously from different coroutines.

---

## 8. Deployment Notes

### 8.1 Minimal Deployment (CLI Only)

The simplest deployment requires only:

1. Python 3.11+
2. Ollama running locally with a model pulled (e.g. `ollama pull llama3.2`)
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `python src/main.py`

No API keys, no external services, no Docker.

### 8.2 Full Deployment (All Channels)

For full multi-channel deployment:

1. Copy `.env.example` to `.env` and configure:
   - `ANTHROPIC_API_KEY` (optional, for Claude provider)
   - `TELEGRAM_BOT_TOKEN` (from @BotFather)
   - `TELEGRAM_ALLOWED_USERS` (comma-separated user IDs)
   - `WHATSAPP_ENABLED=true`
   - `TELEGRAM_ENABLED=true`
2. Install optional dependencies:
   - `pip install neonize` (WhatsApp -- requires Go for CGo bindings)
   - `pip install 'python-telegram-bot>=22.6'` (Telegram)
3. First WhatsApp connection requires QR code scanning from the terminal.

### 8.3 Configuration Reference

All settings are loaded from environment variables with sensible defaults:

| Variable                 | Default                    | Description                    |
|--------------------------|----------------------------|--------------------------------|
| `DEFAULT_PROVIDER`       | `"ollama"`                 | `"ollama"` or `"claude"`       |
| `OLLAMA_BASE_URL`        | `"http://localhost:11434"` | Ollama API endpoint            |
| `OLLAMA_MODEL`           | `"llama3.2"`               | Model name for Ollama          |
| `ANTHROPIC_API_KEY`      | `None`                     | Claude API key                 |
| `SQLITE_PATH`            | `"data/pa.db"`             | Database file path             |
| `DATA_DIR`               | `"data/"`                  | Data directory                 |
| `WHATSAPP_ENABLED`       | `false`                    | Enable WhatsApp channel        |
| `TELEGRAM_ENABLED`       | `false`                    | Enable Telegram channel        |
| `TELEGRAM_BOT_TOKEN`     | `None`                     | Telegram bot token             |
| `TELEGRAM_ALLOWED_USERS` | `""`                       | Comma-separated user IDs       |
| `LOG_LEVEL`              | `"INFO"`                   | Python logging level           |
| `MAX_AGENT_STEPS`        | `10`                       | Max tool-calling iterations    |
| `APPROVAL_TIMEOUT`       | `300`                      | Seconds before auto-deny       |
| `BROWSER_HEADLESS`       | `true`                     | Run browser agent headless     |

### 8.4 Startup Sequence

The `main()` function in `src/main.py` performs a 15-step startup:

1. Load settings from `.env` / environment.
2. Initialise the LLM provider (Claude or Ollama based on `DEFAULT_PROVIDER`).
3. Initialise the SQLite memory store and run table creation.
4. Load business context from `data/business_context.json`.
5. Initialise `ShortTermMemory` and `ContextBuilder`.
6. Initialise the `SkillRegistry` and auto-discover skills.
7. Initialise the `ApprovalGate`.
8. Initialise the `Gateway` with all components.
9. Initialise the CLI interface and register it as a channel.
10. (Optional) Initialise and register the WhatsApp channel.
11. (Optional) Initialise and register the Telegram channel.
12. Run health checks (LLM provider reachability, database access).
13. Display the welcome screen.
14. Start all channels and the gateway concurrently via `asyncio.wait`.
15. Handle graceful shutdown on SIGINT / SIGTERM.

### 8.5 Graceful Shutdown

On receiving SIGINT or SIGTERM:

1. Set the shutdown event.
2. Stop Telegram and WhatsApp channels (if running).
3. Stop the CLI input loop.
4. Stop the gateway processing loop.
5. Close the SQLite database connection.
6. Cancel any remaining asyncio tasks.

### 8.6 Project Structure

```
pa_assistant/
  .env.example                 # Environment variable template
  requirements.txt             # Python dependencies
  setup.sh                     # Setup script
  README.md                    # Project README
  repo_analysis.md             # OpenClaw analysis (this companion doc)
  architecture.md              # This document
  data/
    business_context.json      # Importable business context
    pa.db                      # SQLite database (created at runtime)
  src/
    __init__.py
    config.py                  # Settings from env vars
    main.py                    # Entry point and startup orchestration
    gateway/
      __init__.py
      router.py                # Central Gateway hub
      approval.py              # Human-in-the-loop ApprovalGate
    memory/
      __init__.py
      store.py                 # SQLite MemoryStore
      short_term.py            # In-memory ShortTermMemory
      long_term.py             # LongTermMemory facade
      context.py               # ContextBuilder (layered prompts)
    providers/
      __init__.py
      base.py                  # LLMProvider ABC + data structures
      claude_provider.py       # Anthropic Claude provider
      ollama_provider.py       # Local Ollama provider
    skills/
      __init__.py
      registry.py              # BaseSkill, @skill decorator, SkillRegistry
      intent.py                # LLM-powered IntentDetector
      draft_email.py           # Email drafting skill
      content_repurpose.py     # Content repurposing skill
      meeting_prep.py          # Meeting preparation skill
      proposal_writer.py       # Proposal writing skill
      schedule_check.py        # Schedule review skill
      community_pulse.py       # Community monitoring skill
      invoice_reminder.py      # Invoice reminder skill
      research.py              # Research skill
    agents/
      __init__.py
      base.py                  # BaseAgent ABC + tool-calling loop
      coding.py                # CodingAgent
      browser.py               # BrowserAgent
      cli_agent.py             # CLIAgent
      social_media.py          # SocialMediaAgent
      swarm.py                 # SwarmCoordinator
    tools/
      __init__.py
      file_system.py           # FileSystemTool (read/write/list/search)
      shell.py                 # ShellTool (subprocess execution + safety)
    channels/
      __init__.py
      whatsapp.py              # WhatsApp via Neonize
      telegram.py              # Telegram via python-telegram-bot
    cli/
      __init__.py
      interface.py             # CLIInterface (input loop)
      display.py               # CLIDisplay (Rich rendering)
  tests/
    __init__.py
    conftest.py                # Shared pytest fixtures
    test_memory.py             # Memory system tests
    test_skills.py             # Skill registry and execution tests
    test_agents.py             # Agent tests
    test_whatsapp.py           # WhatsApp channel tests
    test_telegram.py           # Telegram channel tests
```
