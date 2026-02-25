# WhatsApp Integration — End-to-End Implementation Plan

## Problem

The current `src/channels/whatsapp.py` has critical API mismatches with the real neonize 0.3.14 library:

1. **Event registration**: Uses `.on()` which doesn't exist — must use `@client.event()` decorator
2. **Handler signatures**: Uses `(self, client, event)` — must be `(client, event)` (2 args)
3. **send_message**: Passes string for `to` — must pass JID protobuf object
4. **mark_read**: Passes list and wrong param name — must use variadic `*message_ids` and `receipt=`
5. **connect()**: Is blocking — needs `run_in_executor` to not block the asyncio loop

## Plan — 6 Tasks

### Task 1: Rewrite WhatsApp Channel (src/channels/whatsapp.py)
Fix all API mismatches with neonize 0.3.14:
- Use `@client.event(EventType)` decorator pattern for event registration
- Use closures to capture `self` since handlers must be `(client, event)` signature
- Use JID objects directly from `message.Info.MessageSource.Chat` for `send_message`
- Use `Jid2String()` for JID-to-string conversions
- Fix `mark_read()` — variadic args, `receipt=ReceiptType.READ`
- Run `client.connect()` in executor thread (it's blocking)
- Add `DisconnectedEv`, `LoggedOutEv`, `TemporaryBanEv` handlers for resilience
- Add QR code terminal display via neonize's built-in segno support
- Keep rate limiting, approval flow, and message normalization

### Task 2: Create WhatsApp Demo Script (src/channels/whatsapp_demo.py)
Standalone test script to verify neonize connectivity:
- Minimal script: connect, display QR, pair, echo messages
- No dependency on gateway/memory/skills — just raw neonize
- Used as first-pass verification before full integration
- Runnable: `python src/channels/whatsapp_demo.py`

### Task 3: Update Tests (tests/test_whatsapp.py)
Rewrite tests to match the new neonize API:
- Mock the real neonize decorator-based event registration
- Test JID handling with proper JID protobuf objects
- Test message text extraction from MessageEv protobuf
- Test rate limiting with the corrected send_message
- Test approval flow with JID-based routing
- Test error/disconnect handlers
- Add integration-style test for the full message flow

### Task 4: Update Main Entry Point (src/main.py)
- Ensure WhatsApp channel starts correctly with new API
- Add proper error messages for neonize version mismatch
- Update health check for WhatsApp connection status

### Task 5: Update Documentation
- Update README.md with WhatsApp setup guide (step by step)
- Add WhatsApp-specific section: QR pairing, rate limits, ban risks
- Document the demo script usage
- Add troubleshooting section

### Task 6: End-to-End Verification
- Run all tests: `pytest tests/ -v`
- Verify demo script imports and initializes correctly
- Verify main.py starts with WHATSAPP_ENABLED=true (up to QR stage)
- Document results

## Files Modified
- `src/channels/whatsapp.py` — full rewrite
- `tests/test_whatsapp.py` — rewrite to match new API
- `src/main.py` — minor updates
- `README.md` — add WhatsApp guide

## Files Created
- `src/channels/whatsapp_demo.py` — standalone demo script
- `docs/whatsapp_setup.md` — detailed WhatsApp setup documentation
