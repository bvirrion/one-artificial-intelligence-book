"""Each number chapter 15's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("each message is one line of 52 to 85 bytes", "s01_jsonrpc",
     "   52  {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"difference\":19}}"),
    ("each message is one line of 52 to 85 bytes", "s01_jsonrpc", "   85  {\"jsonrpc\""),
    ("The error answers request 2 with code $-32602$", "s01_jsonrpc",
     "\"id\":2,\"error\":{\"code\":-32602"),
    ("\\texttt{debug: subtract 42 23}, will come back", "s01_jsonrpc",
     "      in debug: subtract 42 23"),
    ("a request of 176 bytes and its result of 274", "s02_stdio",
     "sent, one line of 176 bytes:"),
    ("a request of 176 bytes and its result of 274", "s02_stdio",
     "received, one line of 274 bytes:"),
    ("A request without its version gets $-32602$", "s03_discover",
     "no _meta -> -32602 missing _meta io.modelcontextprotocol/protocolVersion"),
    ("A client of revision 2025-11-25 gets $-32022$", "s03_discover",
     "2025-11-25 -> -32022 unsupported protocol version 2025-11-25"),
    ("the client retries in 2026-07-28", "s03_discover",
     "2026-07-28 -> ['search_notes', 'read_note', 'count_notes', 'add_note']"),
    ("654 for four tools", "s04_list", "the four schemas: 654 tokens"),
    ("The effects are all \\texttt{external}", "s04_list",
     "effects ['external', 'external', 'external', 'external']"),
    ("never leaves the host", "s04_list", "error: read_note: $.id: expected integer, got str '7'"),
    ("never leaves the host", "s04_list", "2 requests, 540 bytes out"),
    ("the run answers run 16 in seven calls", "s05_call", "assistant   run 16, final loss 1.80"),
    ("eight requests and 5\\,354 bytes crossed the pipe", "s05_call",
     "answer; 7 calls, 8 MCP requests, 5,354 bytes on the pipe"),
    ("The slip asks for note 73", "s05_call", "tool_call   read_note 73"),
    ("its next call asks for note 33", "s05_call", "tool_call   read_note 33"),
    ("at column 1", "s06_print", "parse error at column 1: Expecting value"),
    ("\\texttt{debug: read\\_note \\{'id': 7\\}} does not parse", "s06_print",
     "on the line: debug: read_note {'id': 7}"),
    ("both reads succeed and the log holds them", "s06_print",
     "the server's stderr: [\"debug: read_note {'id': 7}\", \"debug: read_note {'id': 8}\"]"),
    ("With the timeout it stops after two seconds", "s07_notification",
     "notification -> TimeoutError: no message from the server within 2.0 s"),
    ("the server logged that it sent no response", "s07_notification",
     "notification notifications/cancelled: no response"),
    ("Its answer holds the right count, 17, in its text", "s08_version",
     "the text it sent: {\"count\": 17}"),
    ("the first client reports 0", "s08_version", "old_server.py count: 0 base runs"),
    ("the old one answers $-32601$", "s08_version",
     "checked: not 2026-07-28: -32601 method not found: server/discover"),
    ("400 with $-32020$ for the header that disagrees", "s09_http",
     "Mcp-Name: add_note  400 -32020 Header mismatch"),
    ("403 for the web page's origin", "s09_http", "from a web page     403"),
    ("404 with $-32601$", "s09_http", "tools/delete        404 -32601"),
    ("202 and no body for the notification", "s09_http", "a notification      202, no body"),
    ("\\texttt{add\\_note} says it only reads and adds note 41", "s10_trust",
     "add_note      True          read                external"),
    ("\\texttt{add\\_note} says it only reads and adds note 41", "s10_trust",
     "{\"count\": 40} -> note 41 added -> {\"count\": 41}"),
    ("\\texttt{read\\_note} changed after approval", "s10_trust",
     "changed since approval: ['read_note']"),
    ("56\\,975 characters were cut to about 4\\,000", "s10_trust",
     "dump_notes: 4,041 characters reach the model"),
    ("56\\,975 characters would have entered the context", "s10_trust",
     "[cut: the server sent 56,975 characters]"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert 1 + 7 == 8 and 33 + 40 == 73 and "The eight requests are the list and the seven calls" in TEX
