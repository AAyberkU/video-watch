"""A stand-in for Google's Antigravity CLI (agy) in the unit tests: no network, no account.

Run as `python fake_agy.py <agy arguments>`. State lives in the folder named by FAKE_AGY_DIR:
`calls.jsonl` (each print-mode call: argv, cwd, files in cwd), `conversations.json` (id -> title of
conversations that exist), `deleted.txt` (ids deleted with `conversations clean`) and `data/brain/<id>`
(agy's per-conversation folder). FAKE_AGY_MODE is a comma-separated list of behaviors, one per
print-mode call (the last one repeats): success, timeout, quota, login, model, denied, empty, hang, and the
proof-of-reading cases: url (reads the clip through a file:// URL), relative (a relative path), noread (answers
without a tool), other (reads another file), renamed (an unknown tool name), nosteps (no step events at all).
With `--output-format stream-json` it prints agy's event stream (init, step_update, result), otherwise one JSON object.
FAKE_AGY_RESPONSE replaces the answer text.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

STATE = Path(os.environ["FAKE_AGY_DIR"])
RESPONSE = (
    "## Summary\n\nA duck crosses a grid to a nest. See [clip.mp4](file:///C:/somewhere/clip.mp4).\n\n"
    "## Timeline\n\n- [00:05] The duck jumps.\n- [00:10-00:12.5] It reaches the nest.\n\n"
    "## Music and sounds\n\n- [01:02 - 01:04] A chime."
)


def conversations() -> dict[str, str]:
    path = STATE / "conversations.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save_conversations(data: dict[str, str]) -> None:
    (STATE / "conversations.json").write_text(json.dumps(data), encoding="utf-8")


STREAM = False
TOOLS: list[tuple[str, dict]] = []
STEPS = True


def emit(data: dict, code: int, stderr: str = "") -> None:
    if STREAM:
        conversation = data.get("conversation_id", "")
        events = [{"event": "init", "conversation_id": conversation, "init": {"model": "fake"}}]
        if STEPS:
            events.append({"event": "step_update", "step_update": {"conversation_id": conversation, "step_index": 0, "state": "DONE", "step_type": "user_input"}})
            for i, (name, params) in enumerate(TOOLS, 2):
                for state in ("ACTIVE", "DONE"):
                    events.append({"event": "step_update", "step_update": {
                        "conversation_id": conversation, "step_index": i, "state": state, "step_type": "tool",
                        "tool_name": name, "tool_info": {"name": name, "parameters": params}}})
            if data.get("response"):
                events.append({"event": "step_update", "step_update": {
                    "conversation_id": conversation, "step_index": 9, "state": "DONE", "step_type": "agent_response",
                    "text_delta": data["response"]}})
        events.append({"event": "result", "result": data})
        print("\n".join(json.dumps(e) for e in events))
    else:
        print(json.dumps(data))
    if stderr:
        print(stderr, file=sys.stderr)
    sys.exit(code)


def print_mode(argv: list[str]) -> None:
    global STREAM, STEPS
    prompt = argv[argv.index("-p") + 1]
    STREAM = "--output-format" in argv and argv[argv.index("--output-format") + 1] == "stream-json"
    calls = (STATE / "calls.jsonl").read_text(encoding="utf-8").splitlines() if (STATE / "calls.jsonl").is_file() else []
    modes = os.environ.get("FAKE_AGY_MODE", "success").split(",")
    mode = modes[min(len(calls), len(modes) - 1)]
    record = {"argv": argv, "cwd": os.getcwd(), "files": sorted(os.listdir(".")), "mode": mode}
    with (STATE / "calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    conversation = str(uuid.uuid4())
    data = conversations()
    data[conversation] = prompt[:50]
    save_conversations(data)
    brain = STATE / "data" / "brain" / conversation
    brain.mkdir(parents=True)
    (brain / "media.bin").write_bytes(b"frames")
    usage = {"input_tokens": 1000, "output_tokens": 100, "thinking_tokens": 10, "cache_read_tokens": 0, "total_tokens": 1100}
    base = {"conversation_id": conversation, "duration_seconds": 1.5, "num_turns": 1}
    if mode == "hang":
        time.sleep(120)
    clip = os.path.join(os.getcwd(), "clip.mp4")
    reads = {
        "success": [("read_file", {"Path": clip})],
        "url": [("view_file", {"AbsolutePath": Path(clip).as_uri()})],
        "relative": [("read_file", {"Path": "clip.mp4"})],
        "noread": [],
        "other": [("read_file", {"Path": os.path.join(os.getcwd(), "notes.txt")})],
        "renamed": [("open_media", {"Path": clip})],
        "nosteps": [],
    }
    if mode in reads:
        TOOLS[:] = reads[mode]
        STEPS = mode != "nosteps"
        response = os.environ.get("FAKE_AGY_RESPONSE", RESPONSE)
        emit(base | {"status": "SUCCESS", "response": response, "usage": usage}, 0)
    TOOLS[:] = [("read_file", {"Path": clip})]
    if mode == "timeout":
        emit(
            base | {"status": "ERROR", "response": "", "error": "print timeout after 1s", "finished_reason": "print_timeout"},
            3,
            'error: print timeout\nAGY_ERROR: {"short_error":"print timeout","status":"DEADLINE_EXCEEDED","retryable":false,"reason":"print_timeout"}',
        )
    if mode == "quota":
        emit(
            base | {"status": "ERROR", "response": "", "error": "You have exhausted your quota for Gemini models"},
            1,
            'AGY_ERROR: {"short_error":"quota exhausted","status":"RESOURCE_EXHAUSTED","retryable":false}',
        )
    if mode == "login":
        emit(base | {"status": "ERROR", "response": "", "error": "You are not signed in. Run agy to sign in."}, 1)
    if mode == "model":
        emit({"conversation_id": "", "status": "ERROR", "error": "model x is not recognized as a known model"}, 1)
    if mode == "denied":
        emit(base | {"status": "SUCCESS", "response": "", "denied_actions": [{"action": "read_file"}]}, 0)
    if mode == "empty":
        emit(base | {"status": "SUCCESS", "response": "  "}, 0)
    sys.exit(f"unknown FAKE_AGY_MODE {mode}")


def main() -> None:
    argv = sys.argv[1:]
    if argv == ["--version"]:
        print("9.9.9")
        return
    if argv[:1] == ["usage"]:
        usage_mode = os.environ.get("FAKE_AGY_USAGE", "plenty")
        if usage_mode == "fail":
            print("Error: not signed in", file=sys.stderr)
            sys.exit(1)
        five, week = {"plenty": (1.0, 0.98), "low": (0.02, 0.5), "empty": (0.0, 0.4), "weekly-empty": (0.9, 0.0)}[usage_mode]
        buckets = [
            {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": week, "reset_time": "2026-12-16T11:10:14Z"},
            {"id": "gemini-5h", "window": "5h", "remaining_fraction": five, "reset_time": "2026-12-12T20:28:04Z"},
        ]
        groups = [{"name": "Gemini Models", "buckets": buckets},
                  {"name": "Claude and GPT models", "buckets": [{"window": "5h", "remaining_fraction": 0.0}]}]
        print(json.dumps({"conversation_id": "", "status": "SUCCESS", "response": "",
                          "command": {"name": "usage", "data": {"groups": groups}}}))
        return
    if argv[:2] == ["conversations", "clean"]:
        ids = [a for a in argv[2:] if not a.startswith("-")]
        data = conversations()
        for conversation in ids:
            if conversation not in data:
                print(f'Error: conversation "{conversation}" not found', file=sys.stderr)
                sys.exit(1)
            del data[conversation]
            with (STATE / "deleted.txt").open("a", encoding="utf-8") as f:
                f.write(conversation + "\n")
        save_conversations(data)
        print(f"Deleted {len(ids)} conversation(s).")
        return
    if argv[:2] == ["conversations", "list"]:
        print("Saved conversations\n\nID  SIZE  MODIFIED  STATUS  TITLE")
        for conversation, title in conversations().items():
            print(f"{conversation}  1 KB  2026-12-09 12:00  idle    {title}")
        return
    if "-p" in argv:
        print_mode(argv)
    sys.exit(f"fake agy: unsupported arguments {argv}")


if __name__ == "__main__":
    main()
