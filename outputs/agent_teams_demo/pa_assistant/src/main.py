"""
PA Assistant -- entry point.

Start the assistant with::

    python src/main.py

This module wires together every subsystem -- LLM providers, memory layers,
skill registry, agent pipeline, approval gate, and messaging channels -- then
runs the async event loop until interrupted.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from pathlib import Path

logger = logging.getLogger("pa_assistant")


# ---------------------------------------------------------------------------
# Health checks
# ---------------------------------------------------------------------------

async def _check_provider_health(provider) -> bool:
    """Run a lightweight health check against the LLM provider."""
    try:
        ok = await provider.health_check()
        if ok:
            logger.info("Provider health check passed: %s", provider.name)
        else:
            logger.warning("Provider health check failed: %s", provider.name)
        return ok
    except Exception:
        logger.exception("Provider health check raised an exception")
        return False


async def _check_database_health(memory_store) -> bool:
    """Verify the database is accessible by performing a trivial query."""
    try:
        await memory_store.get_or_create_session("_health_check")
        logger.info("Database health check passed")
        return True
    except Exception:
        logger.exception("Database health check failed")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    """
    Application entry point.

    Performs the following steps in order:

    1.  Load settings from ``.env`` / environment variables.
    2.  Initialise the LLM provider (Claude or Ollama).
    3.  Initialise the SQLite memory store and run migrations.
    4.  Load business context from ``data/business_context.json``.
    5.  Initialise short-term memory, long-term memory, and context builder.
    6.  Initialise the skill registry and auto-discover skills.
    7.  Initialise the human-in-the-loop approval gate.
    8.  Initialise the central gateway with all components.
    9.  Initialise the CLI interface and register it with the gateway.
    10. (Optional) Initialise WhatsApp channel if enabled.
    11. (Optional) Initialise Telegram channel if enabled.
    12. Run health checks (provider, database).
    13. Display the welcome screen.
    14. Start all channels and the gateway concurrently.
    15. Handle graceful shutdown on SIGINT / SIGTERM.
    """

    # ------------------------------------------------------------------
    # Step 1: Load settings
    # ------------------------------------------------------------------
    from src.config import get_settings

    settings = get_settings()
    settings.ensure_dirs()

    # Configure logging based on settings.
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info("Settings loaded (provider=%s)", settings.DEFAULT_PROVIDER)

    # ------------------------------------------------------------------
    # Step 2: Initialise LLM provider
    # ------------------------------------------------------------------
    from src.providers import get_provider

    provider = get_provider(settings)
    logger.info("LLM provider initialised: %s", provider.name)

    # ------------------------------------------------------------------
    # Step 3: Initialise memory store
    # ------------------------------------------------------------------
    from src.memory import MemoryStore

    memory_store = MemoryStore(db_path=settings.SQLITE_PATH)
    await memory_store.init_db()
    logger.info("Memory store initialised (db=%s)", settings.SQLITE_PATH)

    # ------------------------------------------------------------------
    # Step 4: Load business context
    # ------------------------------------------------------------------
    from src.memory import LongTermMemory

    long_term = LongTermMemory(store=memory_store)

    business_context_path = Path(settings.DATA_DIR) / "business_context.json"
    if business_context_path.exists():
        count = await long_term.load_business_context(str(business_context_path))
        logger.info("Loaded %d business-context facts", count)
    else:
        logger.warning(
            "Business context file not found: %s", business_context_path
        )

    # ------------------------------------------------------------------
    # Step 5: Initialise memory layers and context builder
    # ------------------------------------------------------------------
    from src.memory import ShortTermMemory, ContextBuilder

    short_term = ShortTermMemory(maxlen=50)
    context_builder = ContextBuilder(long_term_memory=long_term)

    logger.info("Memory layers initialised")

    # ------------------------------------------------------------------
    # Step 6: Initialise skill registry
    # ------------------------------------------------------------------
    from src.skills import SkillRegistry

    skill_registry = SkillRegistry()
    skill_registry.auto_discover()

    # ------------------------------------------------------------------
    # Step 7: Initialise approval gate
    # ------------------------------------------------------------------
    from src.gateway import ApprovalGate

    approval_gate = ApprovalGate(timeout=settings.APPROVAL_TIMEOUT)
    logger.info("Approval gate initialised (timeout=%ds)", settings.APPROVAL_TIMEOUT)

    # ------------------------------------------------------------------
    # Step 8: Initialise gateway
    # ------------------------------------------------------------------
    from src.gateway import Gateway

    gateway = Gateway(
        provider=provider,
        memory=memory_store,
        short_term=short_term,
        long_term=long_term,
        context_builder=context_builder,
        skill_registry=skill_registry,
        agent_manager=None,  # Agent manager can be wired in a future iteration.
        approval_gate=approval_gate,
    )
    logger.info("Gateway initialised")

    # ------------------------------------------------------------------
    # Step 9: Initialise CLI interface
    # ------------------------------------------------------------------
    from src.cli import CLIInterface, CLIDisplay

    cli_display = CLIDisplay()
    cli = CLIInterface(display=cli_display)
    gateway.register_channel(cli.channel_id, cli)
    logger.info("CLI channel registered")

    # ------------------------------------------------------------------
    # Step 10: Optionally initialise WhatsApp channel
    # ------------------------------------------------------------------
    whatsapp_channel = None
    if settings.WHATSAPP_ENABLED:
        try:
            # Verify neonize is available and at a compatible version.
            try:
                import neonize
                neonize_version = getattr(neonize, "__version__", "unknown")
                logger.info("neonize version: %s", neonize_version)
            except ImportError:
                raise RuntimeError(
                    "WhatsApp is enabled but neonize is not installed.\n"
                    "Install with: pip install neonize\n"
                    "Note: neonize requires Go for CGo bindings."
                )

            from src.channels import WhatsAppChannel

            whatsapp_channel = WhatsAppChannel(
                session_path=str(Path(settings.DATA_DIR) / "whatsapp_session.db"),
            )
            gateway.register_channel(whatsapp_channel.channel_id, whatsapp_channel)
            logger.info("WhatsApp channel registered")
        except RuntimeError as exc:
            logger.error("WhatsApp channel: %s", exc)
        except Exception:
            logger.exception(
                "Failed to initialise WhatsApp channel. "
                "Ensure neonize >= 0.3.14 is installed: pip install neonize"
            )

    # ------------------------------------------------------------------
    # Step 11: Optionally initialise Telegram channel
    # ------------------------------------------------------------------
    telegram_channel = None
    if settings.TELEGRAM_ENABLED:
        try:
            from src.channels import TelegramChannel

            telegram_channel = TelegramChannel(
                bot_token=settings.TELEGRAM_BOT_TOKEN,
                allowed_users=list(settings.TELEGRAM_ALLOWED_USERS),
            )
            gateway.register_channel(telegram_channel.channel_id, telegram_channel)
            logger.info("Telegram channel registered")
        except Exception:
            logger.exception(
                "Failed to initialise Telegram channel. "
                "Ensure python-telegram-bot is installed: "
                "pip install 'python-telegram-bot>=22.6'"
            )

    # ------------------------------------------------------------------
    # Step 12: Run health checks
    # ------------------------------------------------------------------
    provider_ok = await _check_provider_health(provider)
    db_ok = await _check_database_health(memory_store)

    if not db_ok:
        logger.error("Database health check failed -- aborting startup")
        await memory_store.close()
        sys.exit(1)

    if not provider_ok:
        logger.warning(
            "LLM provider is not reachable. The assistant will start but "
            "may not be able to respond to queries until the provider is "
            "available."
        )

    # WhatsApp connection health is checked after startup since connect()
    # is blocking and runs in an executor.  Log the initial state here.
    if whatsapp_channel is not None:
        logger.info(
            "WhatsApp channel initialised (connection will be established "
            "in the background). Scan the QR code when prompted."
        )

    # ------------------------------------------------------------------
    # Step 13: Display welcome screen
    # ------------------------------------------------------------------
    skills_list = skill_registry.list_skills()
    cli_display.show_welcome()

    logger.info(
        "PA Assistant ready -- %d skill(s), %d channel(s)",
        len(skills_list),
        len(gateway.channels),
    )

    # ------------------------------------------------------------------
    # Step 14 & 15: Start all channels and handle shutdown
    # ------------------------------------------------------------------
    shutdown_event = asyncio.Event()

    def _signal_handler() -> None:
        """Handle SIGINT/SIGTERM for graceful shutdown."""
        logger.info("Shutdown signal received")
        shutdown_event.set()

    # Register signal handlers (Unix-style; on Windows only SIGINT works).
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            # Windows does not support add_signal_handler for all signals.
            # Fall back to signal.signal for SIGINT.
            signal.signal(sig, lambda s, f: _signal_handler())

    # Build the list of coroutines to run concurrently.
    tasks: list[asyncio.Task] = []

    # Start the gateway processing loop.
    tasks.append(asyncio.create_task(gateway.start(), name="gateway"))

    # Start the CLI input loop.
    tasks.append(asyncio.create_task(cli.start(gateway), name="cli"))

    # Start optional channels.
    if whatsapp_channel is not None:
        tasks.append(
            asyncio.create_task(
                whatsapp_channel.start(gateway), name="whatsapp"
            )
        )

    if telegram_channel is not None:
        tasks.append(
            asyncio.create_task(
                telegram_channel.start(gateway), name="telegram"
            )
        )

    # Wait for shutdown signal or any task to complete.
    try:
        # Create a task for the shutdown event.
        shutdown_task = asyncio.create_task(
            shutdown_event.wait(), name="shutdown_wait"
        )
        done, pending = await asyncio.wait(
            [*tasks, shutdown_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
    except (KeyboardInterrupt, SystemExit):
        logger.info("Interrupted -- shutting down")

    # ------------------------------------------------------------------
    # Graceful shutdown
    # ------------------------------------------------------------------
    logger.info("Shutting down PA Assistant...")

    # Stop all channels.
    if telegram_channel is not None:
        try:
            await telegram_channel.stop()
        except Exception:
            logger.exception("Error stopping Telegram channel")

    if whatsapp_channel is not None:
        try:
            await whatsapp_channel.stop()
        except Exception:
            logger.exception("Error stopping WhatsApp channel")

    cli.stop()

    # Stop the gateway.
    await gateway.stop()

    # Close the database.
    await memory_store.close()

    # Cancel any remaining tasks.
    for task in tasks:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    logger.info("PA Assistant shut down cleanly. Goodbye!")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception as exc:
        logging.exception("Fatal error in PA Assistant: %s", exc)
        sys.exit(1)
