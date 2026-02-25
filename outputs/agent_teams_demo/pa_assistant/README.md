# PA Assistant

A multi-channel AI personal assistant for **Prompt Advisers**, an AI consulting firm. PA Assistant combines LLM-powered intelligence with a modular skill system, persistent memory, and human-in-the-loop approval to automate day-to-day business tasks across CLI, WhatsApp, and Telegram.

## Features

- **Multi-Channel Messaging** -- Interact via CLI, Telegram bot, or WhatsApp (via neonize). All channels share the same processing pipeline.
- **Skill-Based Routing** -- LLM-powered intent detection automatically routes messages to specialised skills (email drafting, meeting prep, research, etc.).
- **Agent Orchestration** -- Specialised agents (Coding, Browser, CLI, Social Media) can be combined into swarms for complex multi-step tasks.
- **Persistent Memory** -- SQLite-backed memory with FTS5 full-text search. Short-term conversation buffers and long-term fact storage.
- **Business Context** -- Loads company information, services, team, and brand voice from a JSON file so every response is contextualised.
- **Human-in-the-Loop Approval** -- Sensitive actions (file writes, shell commands, social posts, outbound messages) require explicit approval before execution.
- **Teachable** -- Use `/learn` to teach the assistant new facts that persist across sessions and inform future responses.
- **Dual LLM Support** -- Works with Anthropic Claude (API) or local Ollama models. Auto-detects the best available provider.

## Quick Start

### Prerequisites

- Python 3.11 or later
- (Optional) [Ollama](https://ollama.ai) for local LLM inference
- (Optional) Anthropic API key for Claude

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd pa_assistant

# Run the setup script
chmod +x setup.sh
./setup.sh

# Or set up manually:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Create and configure your .env file
cp .env.example .env
# Edit .env with your preferred editor
```

### Run

```bash
# Activate the virtual environment
source venv/bin/activate

# Start the assistant
python src/main.py
```

## WhatsApp Setup

PA Assistant integrates with WhatsApp via the [neonize](https://github.com/krypton-byte/neonize) library (Python bindings for the Whatsmeow Go library). This provides a direct protocol connection — no browser needed.

### Prerequisites

- **Go** (required for neonize's CGo bindings): https://go.dev/dl/
- **neonize** >= 0.3.14: `pip install neonize`

### Quick Start

```bash
# 1. Install neonize
pip install neonize

# 2. Enable WhatsApp in .env
echo "WHATSAPP_ENABLED=true" >> .env

# 3. Start the assistant
python src/main.py
# A QR code will appear in the terminal — scan it with WhatsApp
# (Settings > Linked Devices > Link a Device)
```

### Demo Script

A standalone demo script is included for verifying neonize connectivity without the full assistant:

```bash
python src/channels/whatsapp_demo.py
```

This script echoes back any received message. Use it to verify your setup before running the full assistant.

### Important Notes

- **Ban risk**: WhatsApp does not officially support third-party automation. To minimise risk:
  - Rate limiting is enforced (minimum 1 second between outbound messages)
  - Only respond to user-initiated conversations
  - Do not send bulk or unsolicited messages
- **Session persistence**: The session is stored in `data/whatsapp_session.db`. Delete this file to re-pair.
- **QR code pairing**: Required on first run. The QR code is displayed in the terminal via the `segno` library (installed with neonize).
- **Approval flow**: When the assistant needs approval for an action, it sends a message asking you to reply "YES" or "NO".

See [docs/whatsapp_setup.md](docs/whatsapp_setup.md) for detailed setup instructions and troubleshooting.

## Architecture Overview

```
                        +-------------------+
                        |    src/main.py    |
                        |   (Entry Point)   |
                        +---------+---------+
                                  |
                    +-------------+-------------+
                    |                           |
              +-----v------+           +-------v-------+
              |   Gateway   |           |   Settings    |
              |  (Router)   |           | (src/config)  |
              +--+--+--+---+           +---------------+
                 |  |  |
        +--------+  |  +--------+
        |           |           |
  +-----v---+ +----v----+ +----v------+
  |   CLI   | | Telegram| | WhatsApp  |
  | Channel | | Channel | | Channel   |
  +---------+ +---------+ +-----------+

        Gateway Processing Pipeline:

  Inbound Message
        |
        v
  [Slash Command?] --yes--> Command Handler
        | no
        v
  [Skill Match?] --yes--> Skill Registry --> Skill Execution
        | no
        v
  [Agent Manager?] --yes--> Agent Pipeline
        | no
        v
  Direct LLM Fallback
        |
        v
  Outbound Message --> Channel.send()

  Memory Layers:
  +---------------------------------------------------+
  | ShortTermMemory  | In-memory rolling buffer       |
  | LongTermMemory   | FTS5-indexed fact store        |
  | ContextBuilder   | Multi-layer system prompt      |
  | MemoryStore      | SQLite persistence (WAL mode)  |
  +---------------------------------------------------+

  Approval Gate:
  +---------------------------------------------------+
  | READ actions     -> Auto-approved                  |
  | WRITE / EXECUTE  -> Requires human confirmation    |
  | SEND / SOCIAL    -> Requires human confirmation    |
  +---------------------------------------------------+
```

## Configuration Reference

All settings are loaded from environment variables (with `.env` file support via python-dotenv).

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(none)* | Anthropic API key for Claude provider |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model to use |
| `DEFAULT_PROVIDER` | `ollama` | LLM provider: `"claude"` or `"ollama"` |
| `SQLITE_PATH` | `data/pa.db` | Path to the SQLite database |
| `DATA_DIR` | `data/` | Directory for data files |
| `WHATSAPP_ENABLED` | `false` | Enable WhatsApp channel |
| `TELEGRAM_ENABLED` | `false` | Enable Telegram channel |
| `TELEGRAM_BOT_TOKEN` | *(none)* | Telegram bot token from @BotFather |
| `TELEGRAM_ALLOWED_USERS` | *(none)* | Comma-separated Telegram user IDs |
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `MAX_AGENT_STEPS` | `10` | Max reasoning steps per agent invocation |
| `APPROVAL_TIMEOUT` | `300` | Seconds to wait for human approval |
| `BROWSER_HEADLESS` | `true` | Run Playwright browser in headless mode |

## Commands Reference

These commands work across all channels (CLI, Telegram, WhatsApp):

| Command | Description |
|---|---|
| `/help` | Show available commands |
| `/learn <category> <key> = <value>` | Teach the assistant a new fact |
| `/memory <query>` | Search long-term memory |
| `/skills` | List all registered skills |
| `/agents` | Show agent system status |

### Examples

```
/learn business office_hours = Monday-Friday 9am-5pm EST
/learn clients acme_corp = ACME Corporation, main contact: jane@acme.com
/memory meeting tools
/skills
```

## Skills Reference

Skills are automatically discovered at startup. Each skill handles a specific type of request:

| Skill | Description | Example Triggers |
|---|---|---|
| `draft_email` | Draft professional emails | "draft an email to...", "write an email about..." |
| `content_repurpose` | Repurpose content across platforms | "repurpose this for LinkedIn", "turn this into a tweet" |
| `meeting_prep` | Prepare meeting agendas and briefs | "prepare for my meeting with...", "meeting agenda for..." |
| `proposal_writer` | Write business proposals | "write a proposal for...", "draft a proposal about..." |
| `schedule_check` | Check and manage schedules | "what's on my calendar", "schedule a meeting" |
| `community_pulse` | Monitor community sentiment | "community pulse check", "how's the community doing" |
| `invoice_reminder` | Generate invoice reminders | "send invoice reminder to...", "outstanding invoices" |
| `research` | Research topics and summarise | "research about...", "find information on..." |

## Development Setup

### Project Structure

```
pa_assistant/
  data/
    business_context.json    # Company information
    pa.db                    # SQLite database (created at runtime)
  src/
    __init__.py              # Package version
    config.py                # Settings from environment
    main.py                  # Entry point
    channels/
      __init__.py
      whatsapp.py            # WhatsApp via neonize
      telegram.py            # Telegram via python-telegram-bot
    cli/
      __init__.py
      display.py             # Rich terminal rendering
      interface.py           # CLI channel implementation
    gateway/
      __init__.py
      approval.py            # Human-in-the-loop approval gate
      router.py              # Central message gateway
    memory/
      __init__.py
      context.py             # Multi-layer system prompt builder
      long_term.py           # FTS5-indexed fact storage
      short_term.py          # In-memory conversation buffer
      store.py               # SQLite persistence layer
    providers/
      __init__.py            # Provider factory
      base.py                # Abstract LLM provider interface
      claude_provider.py     # Anthropic Claude implementation
      ollama_provider.py     # Local Ollama implementation
    skills/
      __init__.py
      intent.py              # LLM-powered intent classification
      registry.py            # Skill registration and discovery
      draft_email.py
      content_repurpose.py
      meeting_prep.py
      proposal_writer.py
      schedule_check.py
      community_pulse.py
      invoice_reminder.py
      research.py
    agents/
      __init__.py
      base.py                # Abstract agent interface
      coding.py              # Code generation agent
      browser.py             # Web browsing agent (Playwright)
      cli_agent.py           # Shell command agent
      social_media.py        # Social media posting agent
      swarm.py               # Multi-agent orchestration
    tools/
      __init__.py
      file_system.py         # File read/write tools
      shell.py               # Shell command execution tool
  requirements.txt
  setup.sh
  .env.example
  README.md
```

### Adding a New Skill

1. Create a new file in `src/skills/` (e.g., `src/skills/my_skill.py`).
2. Use the `@skill` decorator to register it:

```python
from src.skills.registry import BaseSkill, SkillResult, skill

@skill(
    name="my_skill",
    description="Does something useful",
    triggers=["do something useful", "help me with something"],
)
class MySkill(BaseSkill):
    async def execute(self, message, session_id, provider, memory, approval_gate):
        # Your skill logic here
        result = await provider.complete(
            messages=[{"role": "user", "content": message}],
            system="You are a helpful assistant.",
        )
        return SkillResult(content=result.content)
```

3. The skill will be auto-discovered on the next startup.

## Testing

```bash
# Activate the virtual environment
source venv/bin/activate

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_gateway.py

# Run with coverage
pytest --cov=src
```

## License

Proprietary -- Prompt Advisers. All rights reserved.
