# WhatsApp Setup Guide

Detailed guide for setting up and running the WhatsApp channel in PA Assistant.

## Prerequisites

### 1. Install Go

neonize requires Go for its CGo bindings. Install from https://go.dev/dl/.

Verify:
```bash
go version
# Expected: go1.21+ or later
```

### 2. Install neonize

```bash
pip install neonize
```

Verify:
```bash
python -c "import neonize; print('neonize OK')"
```

If you see errors about missing Go or CGo, ensure Go is installed and `CGO_ENABLED=1` is set in your environment.

### 3. Enable WhatsApp in Configuration

Add to your `.env` file:
```
WHATSAPP_ENABLED=true
```

## First Run — QR Code Pairing

1. Start the assistant:
   ```bash
   python src/main.py
   ```

2. A QR code will appear in the terminal (rendered via the `segno` library).

3. On your phone, open WhatsApp:
   - Go to **Settings** > **Linked Devices** > **Link a Device**
   - Scan the QR code shown in the terminal

4. Once paired, the assistant will log `WhatsApp connected successfully` and begin processing messages.

5. The session is saved to `data/whatsapp_session.db`. Subsequent runs will reconnect automatically without needing to scan again.

## Demo Script

Before running the full assistant, you can verify your neonize setup with the standalone demo script:

```bash
python src/channels/whatsapp_demo.py
```

This script:
- Connects to WhatsApp and displays a QR code for pairing
- Echoes back any received text message (prefixed with "Echo: ")
- Has no dependencies on the gateway, memory, or skills subsystems
- Press Ctrl+C to stop

Use this to confirm that neonize is installed correctly and your phone can pair.

## How It Works

### Architecture

```
WhatsApp (Phone)
      |
      | (WhatsApp Web protocol via neonize/Whatsmeow)
      v
WhatsAppChannel (src/channels/whatsapp.py)
      |
      | InboundMessage
      v
Gateway (src/gateway/router.py)
      |
      v
Skills / Agents / Direct LLM
      |
      | OutboundMessage
      v
WhatsAppChannel.send()
      |
      v
WhatsApp (Phone)
```

### Event Handling

neonize uses a decorator-based event system. The channel registers handlers for:

| Event | Purpose |
|---|---|
| `ConnectedEv` | Connection established |
| `PairStatusEv` | QR pairing completed |
| `MessageEv` | Incoming message |
| `DisconnectedEv` | Connection lost |
| `LoggedOutEv` | Session invalidated |
| `TemporaryBanEv` | Temporary ban from WhatsApp |

### Message Flow

1. **Inbound**: neonize delivers a `MessageEv` with JID protobuf objects
2. The channel extracts text from `conversation` or `extendedTextMessage`
3. JIDs are converted to strings via `Jid2String()` and cached for replies
4. An `InboundMessage` is created and scheduled on the asyncio event loop
5. The message is marked as read via `mark_read()`

6. **Outbound**: The gateway sends an `OutboundMessage` to the channel
7. The channel resolves the JID string back to a JID protobuf (from cache or by building)
8. `send_message()` is called with the JID object and text content
9. Rate limiting enforces a minimum 1-second gap between sends

### Approval Flow

When the assistant needs human approval (e.g., to send an email or write a file):

1. An approval prompt is sent via WhatsApp:
   ```
   --- APPROVAL REQUIRED ---

   Send email to jane@acme.com

     subject: Meeting follow-up
     to: jane@acme.com

   Reply YES to approve or NO to deny.
   ```

2. The user replies with any of:
   - **Approve**: `yes`, `y`, `approve`, `ok`, `sure`, `confirmed`
   - **Deny**: anything else (e.g., `no`, `n`, `deny`, `nope`, `cancel`)

3. The approval future is resolved and the action proceeds or is cancelled.

## Rate Limiting

To reduce the risk of WhatsApp account bans:

- A minimum of **1 second** between outbound messages is enforced (configurable, but cannot be set below 1s)
- Messages from the assistant are natural responses to user-initiated conversations
- No broadcast or bulk messaging capabilities are included

## Troubleshooting

### "neonize is not installed"

```bash
pip install neonize
```

If installation fails, ensure Go is installed and accessible in your PATH.

### QR code not appearing

- Ensure your terminal supports Unicode characters
- Try a different terminal emulator (e.g., Windows Terminal, iTerm2, Kitty)
- The `segno` library (installed with neonize) renders the QR code

### "WhatsApp disconnected" after pairing

- Check your phone's internet connection
- Ensure WhatsApp on your phone is updated to the latest version
- Try deleting `data/whatsapp_session.db` and re-pairing

### "WhatsApp logged out"

The session was invalidated. This can happen if:
- You unlinked the device from your phone
- WhatsApp detected unusual activity
- The session expired

Fix: Delete `data/whatsapp_session.db` and restart to re-pair.

### "WhatsApp temporary ban"

WhatsApp detected behaviour that violates their Terms of Service. This is a temporary ban. Wait for it to expire and then:

1. Reduce message frequency
2. Ensure all messages are responses to user-initiated conversations
3. Review WhatsApp's Terms of Service

### Messages not being received

- Verify the phone is connected to the internet
- Check that the linked device is still listed in WhatsApp settings
- Look at the logs for error messages
- Try the demo script (`python src/channels/whatsapp_demo.py`) to isolate the issue

### Performance issues

- `connect()` runs in an executor thread to avoid blocking the asyncio loop
- If the assistant feels slow, check your network connection and LLM provider latency
- The WhatsApp channel itself adds minimal overhead

## Security Considerations

- The session database (`data/whatsapp_session.db`) contains encryption keys. **Do not share this file.**
- Add `data/whatsapp_session.db` to `.gitignore`
- The channel only processes text messages; media (images, audio, video, documents, stickers) are logged but not processed
- All state-changing actions require explicit approval via the reply-based approval flow
