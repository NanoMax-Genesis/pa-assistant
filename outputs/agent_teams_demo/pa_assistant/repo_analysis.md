# OpenClaw Repository Analysis

An analysis of the OpenClaw multi-provider AI assistant framework and how its
architectural patterns inform the design of PA Assistant.

---

## 1. What Is OpenClaw?

OpenClaw is an open-source, multi-provider AI assistant framework designed to
unify access to large language models across diverse messaging channels. It
provides a pluggable architecture where providers (Claude, GPT, Ollama, etc.),
channels (Slack, Discord, web, CLI), memory backends, and skills can be mixed
and matched to build a tailored conversational assistant.

Key characteristics of the OpenClaw project:

- **Multi-provider**: Abstracts over multiple LLM APIs so callers can switch
  between Claude, GPT-4, or local models without changing business logic.
- **Multi-channel**: A single assistant instance can be reached through
  several messaging surfaces simultaneously.
- **Plugin / skill ecosystem**: A decorator-based registry lets developers add
  capabilities without modifying the core framework.
- **Memory-augmented**: Combines vector similarity search with BM25 full-text
  search to give the LLM relevant long-term context.
- **Human-in-the-loop**: Sensitive actions require explicit user approval
  before the assistant executes them.

---

## 2. Architecture Patterns We Are Borrowing

### 2.1 Hub-and-Spoke Gateway Pattern

OpenClaw routes every message -- regardless of origin -- through a single
central *Gateway* object. The gateway is the only component that knows about
all subsystems (providers, memory, skills, agents). Channels and skills never
communicate directly; they always go through the hub.

**Why this matters:** It decouples channels from processing logic. Adding a new
channel (e.g. WhatsApp) requires only implementing the `Channel` protocol and
registering with the gateway. The message processing pipeline does not change.

In PA Assistant, the `Gateway` class in `src/gateway/router.py` is this hub.
It owns an `asyncio.Queue`, a processing loop, and references to every
subsystem. Inbound messages are normalised into `InboundMessage` dataclasses
and enqueued; responses are wrapped as `OutboundMessage` and routed back to
the originating channel.

### 2.2 Channel Adapter Pattern

Each messaging surface implements a small `Channel` protocol:

```python
class Channel(Protocol):
    channel_id: str
    async def send(self, message: OutboundMessage) -> None: ...
    async def request_approval(self, description: str, details: dict) -> bool: ...
```

This pattern -- taken directly from OpenClaw -- means the gateway never
imports Telegram or WhatsApp code. It only depends on the protocol. Channels
are responsible for translating platform-specific events into the gateway's
canonical message types and vice versa.

### 2.3 Session Isolation Model

OpenClaw assigns a unique *session ID* to every conversation stream. Sessions
are namespaced by channel (e.g. `whatsapp:<jid>`, `telegram:<chat_id>`,
`main` for CLI). This keeps conversation histories, short-term buffers, and
memory scopes isolated so that a Telegram chat does not leak into a WhatsApp
conversation.

PA Assistant follows this exactly. The `MemoryStore` persists messages keyed
by `session_id`, and `ShortTermMemory` maintains separate bounded deques per
session.

### 2.4 Approval Gates for Write Operations

OpenClaw classifies every action into categories -- READ, WRITE, EXECUTE,
SEND, SOCIAL -- and applies a policy:

| Category | Policy      |
|----------|-------------|
| READ     | Auto-approve |
| WRITE    | Require human approval |
| EXECUTE  | Require human approval |
| SEND     | Require human approval |
| SOCIAL   | Require human approval |

Only read-only operations proceed without interruption. Everything else
generates an `ApprovalRequest` that is dispatched to the originating channel.
The request is awaited with a configurable timeout (default 300 seconds); if
no response arrives, the action is denied.

PA Assistant's `ApprovalGate` in `src/gateway/approval.py` reproduces this
pattern. Each channel registers an approval callback, and the gate routes
approval prompts to the correct interface -- terminal prompt for CLI, inline
keyboard for Telegram, text reply for WhatsApp.

### 2.5 Memory Search (Vector + BM25)

OpenClaw uses a hybrid retrieval strategy for long-term memory:

- **Vector similarity search** using an embedding model and a vector store
  (e.g. ChromaDB, Qdrant) for semantic matching.
- **BM25 full-text search** for exact keyword recall.

Results from both are merged and ranked before being injected into the
system prompt. This two-pronged approach catches both semantically related
facts and exact-match keywords that vector search might miss.

### 2.6 Skill / Plugin Registry With Decorators

OpenClaw uses Python decorators to register skills at import time:

```python
@skill(name="draft_email", description="...", triggers=["..."])
class DraftEmailSkill(BaseSkill):
    async def execute(self, ...): ...
```

The `@skill` decorator instantiates the class and inserts it into a global
registry. At startup, the framework calls `auto_discover()` to import every
module in the skills package, triggering all decorators. The gateway then
queries the registry for intent classification and skill execution.

PA Assistant adopts this pattern verbatim. The `SkillRegistry` in
`src/skills/registry.py` provides auto-discovery, and each of the eight skills
is registered via the `@skill` decorator.

### 2.7 Layered Prompt Composition

Rather than using a single static system prompt, OpenClaw assembles the prompt
dynamically from several layers:

1. **Base persona** -- who the assistant is and how it should behave.
2. **Business / domain context** -- facts about the organisation loaded from
   long-term memory.
3. **Relevant memories** -- search results from the memory store based on the
   user's current message.
4. **Skill-specific instructions** -- injected by the active skill handler to
   focus the model's behaviour.
5. **Temporal context** -- current date and time so the model knows "today".

This approach keeps the prompt focused and prevents the model from being
overwhelmed by irrelevant context.

PA Assistant's `ContextBuilder` in `src/memory/context.py` implements exactly
this five-layer strategy, separating each layer with `---` delimiters.

---

## 3. What We Are Building Differently (and Why)

### 3.1 SQLite + FTS5 Instead of File-Based Memory / Vector Store

**OpenClaw approach:** File-based JSON storage for short-lived data; a
separate vector database (ChromaDB, Qdrant, etc.) for semantic search; BM25
through a dedicated library.

**PA Assistant approach:** A single SQLite database with WAL mode for all
persistence -- sessions, messages, and facts. Full-text search is handled
by SQLite's built-in FTS5 virtual table, kept in sync with the facts table
via triggers.

**Why:** Simplicity and portability. SQLite is zero-configuration, ships with
Python, and requires no external services. FTS5 provides relevance-ranked
full-text search that is "good enough" for the scale we operate at (hundreds
to low thousands of facts, not millions). A single `pa.db` file is easy to
back up, move between machines, and inspect with standard tools. This
eliminates the need to install and manage ChromaDB, Qdrant, or any other
vector database. If semantic search becomes necessary in the future, we can
add it as an additional layer without replacing the existing store.

### 3.2 Swarm Coordinator (Cooperative vs. Isolated Agents)

**OpenClaw approach:** Agents are largely independent. Each handles its own
conversation with the LLM and returns a result. There is no built-in mechanism
for agents to collaborate on a single complex task.

**PA Assistant approach:** The `SwarmCoordinator` is a meta-agent that
orchestrates multiple specialised sub-agents. It can decompose a complex
request into sub-tasks, delegate each to the most appropriate agent (coding,
browser, CLI, social media), monitor progress, and synthesise the collected
results into a unified response.

**Why:** Many real-world business tasks span multiple domains. For example,
"Research competitor pricing, draft an email summary, and post a teaser on
LinkedIn" requires the browser agent for research, the coding or CLI agent for
data processing, and the social media agent for the post. The swarm pattern
lets us handle these cross-cutting tasks without burdening a single agent with
all capabilities.

### 3.3 Business-Specific Skills

**OpenClaw approach:** Skills are generic and developer-oriented -- code
generation, web search, file manipulation.

**PA Assistant approach:** Skills are tailored to the needs of Prompt Advisers,
an AI consulting firm:

| Skill | Purpose |
|-------|---------|
| `draft_email` | Draft professional emails with business context |
| `content_repurpose` | Repurpose content across platforms (LinkedIn, Twitter, blog) |
| `meeting_prep` | Generate agendas, briefing docs, and talking points |
| `proposal_writer` | Write client proposals incorporating company capabilities |
| `schedule_check` | Review and summarise schedule and commitments |
| `community_pulse` | Monitor and summarise community activity |
| `invoice_reminder` | Draft payment reminders and follow-ups |
| `research` | Research topics and produce structured summaries |

**Why:** A personal assistant for a specific business needs domain skills, not
generic developer tools. By encoding business-specific trigger phrases and
prompt templates into each skill, the assistant can handle routine tasks with
minimal user instruction.

### 3.4 Rich CLI Instead of Web UI

**OpenClaw approach:** A web-based chat interface served via FastAPI or Flask.

**PA Assistant approach:** A terminal-first interface using the Rich library
for formatted output -- tables, panels, syntax highlighting, progress
spinners, and Markdown rendering directly in the terminal.

**Why:** The primary user is a developer / technical consultant who lives in
the terminal. A Rich-based CLI provides immediate, zero-deployment access
without opening a browser. It also integrates naturally into existing
development workflows (tmux, SSH sessions, scripting). A web UI can be added
later as an additional channel without replacing the CLI.

### 3.5 Ollama for Offline Capability

**OpenClaw approach:** Primarily cloud-provider focused (Claude API, OpenAI
API). Local inference is possible but not a first-class concern.

**PA Assistant approach:** Ollama is the *default* provider. Claude is
available when an API key is configured, but the system is fully functional
offline using a locally-running Ollama instance with models like Llama 3.2.

**Why:** Not every task justifies the cost, latency, or connectivity
requirement of a cloud API call. Quick lookups, simple email drafts, and
schedule summaries can be handled by a local 8B-parameter model in
milliseconds. Sensitive business content never leaves the machine. Cloud
providers are reserved for tasks that genuinely require frontier-level
capabilities.

### 3.6 WhatsApp via Neonize (Python) Instead of Baileys (Node.js)

**OpenClaw approach:** WhatsApp integration via Baileys, a Node.js library
that connects to WhatsApp Web via the multi-device protocol.

**PA Assistant approach:** WhatsApp integration via Neonize, a Python library
that wraps the Go-based Whatsmeow library. Neonize provides the same
multi-device WhatsApp Web protocol access but does so natively from Python.

**Why:** PA Assistant is a Python project. Using Neonize means we avoid
running a separate Node.js process, managing cross-language IPC, or
maintaining a JavaScript dependency chain alongside our Python environment.
Everything runs in a single Python process with a shared event loop. The
trade-off is that Neonize is less mature than Baileys, but it is actively
maintained and sufficient for our conversational messaging use case.

---

## 4. Key Takeaways for Our Implementation

1. **The gateway is sacred.** Every message flows through it. Resist the
   temptation to let channels or skills communicate directly -- this breaks
   session isolation, bypasses the approval gate, and makes the system harder
   to reason about.

2. **Protocols over inheritance.** The `Channel`, `SkillRegistry`, and
   `AgentManager` interfaces are `typing.Protocol` classes, not abstract base
   classes. This enables structural subtyping -- any object that has the right
   methods satisfies the protocol, regardless of its class hierarchy.

3. **Memory is layered.** Short-term memory is ephemeral (in-memory deque),
   long-term memory is persistent (SQLite facts), and the context builder
   dynamically selects what to include in the prompt. Never dump the entire
   memory into the system prompt.

4. **Approval is non-negotiable for write operations.** The approval gate is
   not optional -- it is wired into every agent and channel. Read operations
   are auto-approved for usability, but anything that modifies state must pass
   through the gate.

5. **Skills should be self-describing.** Each skill declares its name,
   description, and trigger phrases. The intent classifier uses this metadata
   to match user messages to skills without hardcoded routing rules.

6. **Keep the dependency footprint small.** SQLite over Postgres, FTS5 over
   Elasticsearch, Ollama over cloud-only. Each dependency we avoid is a
   deployment step we eliminate and a failure mode we remove.

7. **Design for offline first, cloud second.** The system must be fully
   functional with only Ollama running locally. Cloud providers (Claude) are
   an optional upgrade, not a requirement.

8. **Agents collaborate through the swarm, not through shared state.** The
   `SwarmCoordinator` is the only component that delegates to other agents.
   Sub-agents never call each other directly. This keeps the delegation graph
   predictable and debuggable.
