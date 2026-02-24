#!/bin/bash
# =============================================================================
# PA Assistant Setup Script
# =============================================================================
# Creates a virtual environment, installs dependencies, initialises the
# database directory, and sets up the .env configuration file.
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh

set -e

echo "=== PA Assistant Setup ==="
echo ""

# ---------------------------------------------------------------------------
# Virtual environment
# ---------------------------------------------------------------------------

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "  Virtual environment created."
else
    echo "  Virtual environment already exists."
fi

# Activate venv (handle both Unix and Windows Git Bash).
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f "venv/Scripts/activate" ]; then
    source venv/Scripts/activate
else
    echo "ERROR: Could not find venv activation script."
    exit 1
fi

echo "  Activated virtual environment."
echo ""

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

echo "Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt
echo "  Dependencies installed."
echo ""

# ---------------------------------------------------------------------------
# Playwright browsers
# ---------------------------------------------------------------------------

echo "Installing Playwright browsers..."
playwright install chromium
echo "  Playwright Chromium installed."
echo ""

# ---------------------------------------------------------------------------
# Data directory
# ---------------------------------------------------------------------------

mkdir -p data
echo "  Data directory ready."
echo ""

# ---------------------------------------------------------------------------
# .env configuration
# ---------------------------------------------------------------------------

if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "Created .env file from template."
    echo "Please edit .env and add your API keys."
    echo ""

    # Prompt for Anthropic API key.
    read -p "Enter your Anthropic API key (or press Enter to skip): " api_key
    if [ -n "$api_key" ]; then
        if [[ "$OSTYPE" == "darwin"* ]]; then
            # macOS sed requires an empty string argument with -i.
            sed -i '' "s|# ANTHROPIC_API_KEY=.*|ANTHROPIC_API_KEY=$api_key|" .env
        else
            sed -i "s|# ANTHROPIC_API_KEY=.*|ANTHROPIC_API_KEY=$api_key|" .env
        fi
        echo "  Anthropic API key saved to .env"
    else
        echo "  Skipped API key configuration. Edit .env manually later."
    fi

    echo ""

    # Prompt for default provider.
    read -p "Use Claude as default provider? (y/N): " use_claude
    if [[ "$use_claude" =~ ^[Yy]$ ]] && [ -n "$api_key" ]; then
        if [[ "$OSTYPE" == "darwin"* ]]; then
            sed -i '' "s|# DEFAULT_PROVIDER=ollama|DEFAULT_PROVIDER=claude|" .env
        else
            sed -i "s|# DEFAULT_PROVIDER=ollama|DEFAULT_PROVIDER=claude|" .env
        fi
        echo "  Default provider set to Claude."
    else
        echo "  Default provider remains Ollama."
    fi
else
    echo "  .env file already exists (not overwritten)."
fi

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To get started:"
echo "  1. Activate the virtual environment:"
echo "       source venv/bin/activate  (or venv/Scripts/activate on Windows)"
echo "  2. Edit .env with your configuration (if not done above)."
echo "  3. Run the assistant:"
echo "       python src/main.py"
echo ""
echo "Optional channels:"
echo "  - Telegram: Set TELEGRAM_ENABLED=true and TELEGRAM_BOT_TOKEN in .env"
echo "  - WhatsApp: Set WHATSAPP_ENABLED=true in .env (requires neonize)"
echo ""
