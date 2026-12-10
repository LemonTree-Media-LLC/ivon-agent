# Codex terminal UI attribution

Ivon adapts terminal UI components from [OpenAI Codex at revision 0f0f05d](https://github.com/openai/codex/tree/0f0f05de3775a15132e7fea4c2c2c069d6d4e47a/codex-rs/tui). Copyright 2025 OpenAI. The upstream Apache 2.0 license and NOTICE accompany this file.

The Python port adapts the session title, conversation prefixes, slash-command prefix matching and wrap-around selection, working timer, queued-follow-up preview, token display, and shortcut footer. It uses prompt_toolkit for rendering and connects to Ivon's agent loop and settings. Upstream files include `history_cell/session.rs`, `history_cell/messages.rs`, `bottom_pane/command_popup.rs`, `bottom_pane/slash_commands.rs`, `bottom_pane/scroll_state.rs`, `bottom_pane/footer.rs`, `status/helpers.rs` and `status_indicator_widget.rs`.
