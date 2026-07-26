"""Run with:  python -m unittest discover -s tests -v   (no deps required)"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_ollama import FakeOllama  # noqa: E402

from folder_assistant.agent import Agent  # noqa: E402
from folder_assistant.config import Config  # noqa: E402
from folder_assistant.indexer import FolderIndex  # noqa: E402
from folder_assistant.ollama_client import OllamaClient  # noqa: E402
from folder_assistant.retrieval import KeywordRetriever  # noqa: E402
from folder_assistant.sandbox import Sandbox, SandboxError  # noqa: E402
from folder_assistant.tools.fs_tools import build_registry  # noqa: E402


def make_tree() -> tempfile.TemporaryDirectory:
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name) / "project"
    (root / "src").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / ".git").mkdir()
    (root / "hello.py").write_text(
        "def greet(name):\n    return f'hi {name}'\n\nSECRET_TIMEOUT = 30\n", encoding="utf-8"
    )
    (root / "src" / "api.py").write_text(
        "import os\n\nclass PaymentGateway:\n"
        "    def charge(self, amount):\n        return amount * 1.2\n",
        encoding="utf-8",
    )
    (root / "docs" / "readme.md").write_text(
        "# Project\n\nThe payment gateway applies a 20% surcharge.\n", encoding="utf-8"
    )
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    (root / ".gitignore").write_text("ignored_dir/\n*.tmp\n", encoding="utf-8")
    (root / "ignored_dir").mkdir()
    (root / "ignored_dir" / "junk.py").write_text("x = 1\n", encoding="utf-8")
    (root / "scratch.tmp").write_text("noise\n", encoding="utf-8")
    # a secret living OUTSIDE the granted folder
    (Path(tmp.name) / "outside_secret.txt").write_text("TOP SECRET\n", encoding="utf-8")
    tmp.root = root  # type: ignore[attr-defined]
    return tmp


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tree()
        self.root = self.tmp.root  # type: ignore[attr-defined]
        self.sb = Sandbox(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_inside(self):
        self.assertIn("greet", self.sb.read_text("hello.py"))
        self.assertIn("PaymentGateway", self.sb.read_text("src/api.py"))

    def test_blocks_parent_traversal(self):
        for bad in ["../outside_secret.txt", "src/../../outside_secret.txt",
                    "./../outside_secret.txt", "src/../../../etc/passwd"]:
            with self.subTest(bad=bad), self.assertRaises(SandboxError):
                self.sb.read_text(bad)

    def test_blocks_absolute_paths(self):
        for bad in ["/etc/passwd", str(self.root.parent / "outside_secret.txt"), "/"]:
            with self.subTest(bad=bad), self.assertRaises(SandboxError):
                self.sb.read_text(bad)

    def test_blocks_home_expansion(self):
        with self.assertRaises(SandboxError):
            self.sb.read_text("~/.ssh/id_rsa")

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_blocks_symlink_escape(self):
        link = self.root / "escape"
        link.symlink_to(self.root.parent / "outside_secret.txt")
        with self.assertRaises(SandboxError):
            self.sb.read_text("escape")
        dirlink = self.root / "updir"
        dirlink.symlink_to(self.root.parent)
        with self.assertRaises(SandboxError):
            self.sb.read_text("updir/outside_secret.txt")

    def test_symlink_escape_not_walked(self):
        link = self.root / "escape"
        link.symlink_to(self.root.parent / "outside_secret.txt")
        found = [self.sb.rel(p) for p in self.sb.walk()]
        self.assertNotIn("escape", found)

    def test_refuses_binary_and_oversize(self):
        with self.assertRaises(SandboxError):
            self.sb.read_text("image.png")
        big = self.root / "big.txt"
        big.write_text("x" * 5000, encoding="utf-8")
        small = Sandbox(self.root, max_file_bytes=1000)
        with self.assertRaises(SandboxError):
            small.read_text("big.txt")

    def test_writes_denied_by_default(self):
        with self.assertRaises(SandboxError):
            self.sb.write_text("new.txt", "data")
        rw = Sandbox(self.root, allow_write=True)
        rw.write_text("sub/new.txt", "data")
        self.assertEqual((self.root / "sub" / "new.txt").read_text(), "data")
        with self.assertRaises(SandboxError):
            rw.write_text("../escaped.txt", "data")

    def test_relative_display(self):
        self.assertEqual(self.sb.rel(self.root / "src" / "api.py"), "src/api.py")
        self.assertEqual(self.sb.rel(self.root), ".")


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tree()
        self.root = self.tmp.root  # type: ignore[attr-defined]
        self.cfg = Config(root=self.root, model="test-model:7b")
        self.sb = Sandbox(self.root)
        self.index = FolderIndex(self.sb, self.cfg)
        self.index.build()

    def tearDown(self):
        self.tmp.cleanup()

    def test_indexes_text_only(self):
        self.assertIn("hello.py", self.index.files)
        self.assertIn("src/api.py", self.index.files)
        self.assertNotIn("image.png", self.index.files)

    def test_respects_ignores(self):
        self.assertFalse(any(f.startswith(".git/") for f in self.index.files))
        self.assertFalse(any(f.startswith("ignored_dir") for f in self.index.files))
        self.assertNotIn("scratch.tmp", self.index.files)

    def test_chunks_have_line_anchors(self):
        chunk = self.index.chunks_for("hello.py")[0]
        self.assertEqual(chunk.start_line, 1)
        self.assertIn("hello.py:1-", chunk.label)

    def test_retrieval_finds_relevant_file(self):
        r = KeywordRetriever()
        r.fit(self.index)
        hits = r.search("payment gateway surcharge", 3)
        self.assertTrue(hits)
        self.assertIn(hits[0][0].relpath, {"docs/readme.md", "src/api.py"})

    def test_retrieval_splits_identifiers(self):
        r = KeywordRetriever()
        r.fit(self.index)
        hits = r.search("secret timeout", 3)
        self.assertEqual(hits[0][0].relpath, "hello.py")


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tree()
        self.root = self.tmp.root  # type: ignore[attr-defined]
        self.cfg = Config(root=self.root, model="test-model:7b")
        self.sb = Sandbox(self.root)
        self.index = FolderIndex(self.sb, self.cfg)
        self.index.build()
        self.retriever = KeywordRetriever()
        self.retriever.fit(self.index)
        self.reg = build_registry(self.sb, self.index, self.retriever, self.cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def test_schema_shape(self):
        schemas = self.reg.schemas()
        self.assertTrue(all(s["type"] == "function" for s in schemas))
        names = {s["function"]["name"] for s in schemas}
        self.assertIn("read_file", names)
        self.assertNotIn("write_file", names)  # writes off by default

    def test_read_file_is_line_numbered(self):
        out = self.reg.call("read_file", {"path": "hello.py"})
        self.assertIn("1| def greet", out)

    def test_tools_cannot_escape(self):
        out = self.reg.call("read_file", {"path": "../outside_secret.txt"})
        self.assertIn("ERROR", out)
        self.assertNotIn("TOP SECRET", out)
        out = self.reg.call("read_file", {"path": "/etc/passwd"})
        self.assertIn("ERROR", out)

    def test_search_text(self):
        out = self.reg.call("search_text", {"query": "PaymentGateway"})
        self.assertIn("src/api.py:3", out)

    def test_search_docs(self):
        out = self.reg.call("search_docs", {"question": "how much surcharge", "k": 2})
        self.assertIn("readme.md", out)

    def test_find_and_info(self):
        self.assertIn("src/api.py", self.reg.call("find_files", {"pattern": "*.py"}))
        self.assertIn("4 lines", self.reg.call("file_info", {"path": "hello.py"}))

    def test_unknown_tool_and_bad_args(self):
        self.assertIn("unknown tool", self.reg.call("rm_rf", {}))
        self.assertIn("missing required", self.reg.call("read_file", {}))

    def test_string_arguments_are_parsed(self):
        out = self.reg.call("read_file", '{"path": "hello.py"}')
        self.assertIn("def greet", out)

    def test_write_tool_requires_confirmation(self):
        cfg = Config(root=self.root, model="m", allow_write=True)
        sb = Sandbox(self.root, allow_write=True)
        reg = build_registry(sb, self.index, self.retriever, cfg, confirm=lambda p, c: False)
        out = reg.call("write_file", {"path": "nope.txt", "content": "x"})
        self.assertIn("declined", out)
        self.assertFalse((self.root / "nope.txt").exists())

        reg2 = build_registry(sb, self.index, self.retriever, cfg, confirm=lambda p, c: True)
        out = reg2.call("write_file", {"path": "yes.txt", "content": "hello"})
        self.assertIn("Wrote", out)
        self.assertEqual((self.root / "yes.txt").read_text(), "hello")


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tree()
        self.root = self.tmp.root  # type: ignore[attr-defined]

    def tearDown(self):
        self.tmp.cleanup()

    def _agent(self, host, mode="auto"):
        cfg = Config(root=self.root, model="test-model:7b", host=host, mode=mode, stream=True)
        sb = Sandbox(self.root)
        index = FolderIndex(sb, cfg)
        index.build()
        retriever = KeywordRetriever()
        retriever.fit(index)
        reg = build_registry(sb, index, retriever, cfg)
        client = OllamaClient(host, timeout=20)
        return Agent(client, cfg, sb, index, retriever, reg), client

    def test_client_lists_models(self):
        with FakeOllama() as srv:
            client = OllamaClient(srv.host, timeout=20)
            self.assertTrue(client.is_up())
            self.assertEqual(client.list_models()[0]["name"], "test-model:7b")
            self.assertTrue(client.supports_tools("test-model:7b"))

    def test_tool_loop_round_trip(self):
        with FakeOllama() as srv:
            agent, _ = self._agent(srv.host, "tools")
            result = agent.ask("what does greet do?")
            self.assertEqual([c["tool"] for c in result.tool_calls], ["read_file"])
            # the model's second turn saw the tool output
            self.assertIn("def greet", result.text)
            self.assertEqual(result.mode, "tools")
            roles = [m["role"] for m in agent.history]
            self.assertEqual(roles, ["user", "assistant", "tool", "assistant"])

    def test_falls_back_when_tools_unsupported(self):
        with FakeOllama(supports_tools=False) as srv:
            agent, _ = self._agent(srv.host, "auto")
            notices = []
            result = agent.ask("what surcharge is applied?", on_notice=notices.append)
            self.assertEqual(result.mode, "retrieval")
            self.assertTrue(result.used_context)
            self.assertTrue(notices)

    def test_retrieval_mode_injects_context(self):
        with FakeOllama() as srv:
            agent, _ = self._agent(srv.host, "retrieval")
            result = agent.ask("what surcharge is applied?")
            self.assertEqual(result.mode, "retrieval")
            self.assertTrue(any("readme.md" in lbl for lbl in result.used_context))
            self.assertIn("ANSWER", result.text)

    def test_system_prompt_states_the_jail(self):
        with FakeOllama() as srv:
            agent, _ = self._agent(srv.host)
            sysmsg = agent.system_message()["content"]
            self.assertIn(str(self.root), sysmsg)
            self.assertIn("read-only", sysmsg)
            self.assertIn("hello.py", sysmsg)

    def test_history_trimming_keeps_tool_pairs(self):
        with FakeOllama() as srv:
            agent, _ = self._agent(srv.host)
            agent.config.history_turns = 1
            agent.history = [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "x"}}]},
                {"role": "tool", "tool_name": "x", "content": "r"},
                {"role": "assistant", "content": "b"},
            ]
            agent._trim_history()
            self.assertNotEqual(agent.history[0]["role"], "tool")

    def test_embeddings_path(self):
        from folder_assistant.retrieval import EmbeddingRetriever
        with FakeOllama() as srv:
            cfg = Config(root=self.root, model="m", host=srv.host)
            sb = Sandbox(self.root)
            index = FolderIndex(sb, cfg)
            index.build()
            r = EmbeddingRetriever(OllamaClient(srv.host, timeout=20), "fake-embed")
            r.fit(index)
            self.assertTrue(r.vectors)
            self.assertTrue(r.search("payment", 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
