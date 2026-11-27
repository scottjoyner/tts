#!/usr/bin/env python3
"""Offline contract over committed tts config files (R17).

Reads only committed files in this worktree (routing.json and .env.example).
No network, no credentials, no service/model load, no DB and no runtime import
of the application. The checks are a drift guard over the committed posture,
not a claim about runtime enforcement.
"""
import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMITTED = ("routing.json", ".env.example", "README.md", "pyproject.toml")
REQUIRED_ROUTE_KEYS = frozenset(
    {"name", "provider", "base_url", "model", "max_context",
     "use_cases", "latency_weight", "quality_weight"}
)
REQUIRED_ENV_KEYS = (
    "STT_INGEST_MODE", "AUTH_STRICT", "AUTH_SCORE_MIN", "TASK_DB_PATH",
    "RALPH_MODEL_ROUTING_PATH", "TTS_ENGINE", "TTS_SAMPLE_RATE",
)
LOOPBACK_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?(/.*)?$")
CRED_KEY_RE = re.compile(r"(?i)(password|passwd|secret|api[_-]?key|token|sshpass|bearer)")
CRED_VALUE_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def is_committed(rel):
    proc = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", rel],
        cwd=ROOT, capture_output=True, text=True,
    )
    return proc.returncode == 0


def route_errors(data):
    """Contract violations in a routing.json payload (pure, no I/O)."""
    routes = data.get("routes") if isinstance(data, dict) else None
    if not isinstance(routes, list) or not routes:
        return ["routes must be a non-empty list"]
    errors = []
    names = set()
    for i, route in enumerate(routes):
        if not isinstance(route, dict):
            errors.append(f"route {i}: not an object")
            continue
        missing = REQUIRED_ROUTE_KEYS - set(route)
        if missing:
            errors.append(f"route {i}: missing keys {sorted(missing)}")
        name = route.get("name")
        if name in names:
            errors.append(f"duplicate route name: {name!r}")
        names.add(name)
        url = route.get("base_url")
        if not isinstance(url, str) or not LOOPBACK_RE.fullmatch(url):
            errors.append(f"route {name}: base_url is not loopback: {url!r}")
        if isinstance(url, str) and "@" in url:
            errors.append(f"route {name}: base_url carries userinfo")
        ctx = route.get("max_context")
        if not isinstance(ctx, int) or isinstance(ctx, bool) or ctx <= 0:
            errors.append(f"route {name}: max_context is not a positive int")
        uses = route.get("use_cases")
        if (not isinstance(uses, list) or not uses
                or not all(isinstance(u, str) and u for u in uses)):
            errors.append(f"route {name}: use_cases is not a non-empty string list")
        for key in ("latency_weight", "quality_weight"):
            value = route.get(key)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or value <= 0):
                errors.append(f"route {name}: {key} is not a positive number")
    return errors


def env_credential_hits(text):
    """Non-comment env assignments that look credential-bearing (pure)."""
    hits = []
    for line in text.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#") or "=" not in entry:
            continue
        key, _, value = entry.partition("=")
        if CRED_KEY_RE.search(key) or CRED_VALUE_RE.search(value):
            hits.append(entry)
    return hits


def env_values(text):
    values = {}
    for line in text.splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#") and "=" in entry:
            key, _, value = entry.partition("=")
            values[key.strip()] = value.strip()
    return values


class CommittedOfflineContractTest(unittest.TestCase):
    def test_committed_files_present(self):
        for rel in COMMITTED:
            self.assertTrue((ROOT / rel).is_file(), f"file missing: {rel}")
            self.assertTrue(is_committed(rel), f"not committed: {rel}")

    def test_routing_contract(self):
        data = json.loads((ROOT / "routing.json").read_text(encoding="utf-8"))
        self.assertEqual(route_errors(data), [], "committed routing.json drifted")
        self.assertGreaterEqual(len(data["routes"]), 2)

    def test_env_example_contract(self):
        text = (ROOT / ".env.example").read_text(encoding="utf-8")
        values = env_values(text)
        for key in REQUIRED_ENV_KEYS:
            self.assertIn(key, values, f"missing env key: {key}")
        self.assertEqual(values["STT_INGEST_MODE"], "ws")
        # The routing path named by the example must point at a committed file.
        self.assertTrue(is_committed(values["RALPH_MODEL_ROUTING_PATH"]))
        # Example config must not carry a live credential shape.
        self.assertEqual(env_credential_hits(text), [])

    def test_routing_negative_controls(self):
        bad = {"routes": [{
            "name": "bad", "provider": "openai_compat",
            "base_url": "https://user:pw@remote.example/v1", "model": "m",
            "max_context": 0, "use_cases": [], "latency_weight": -1,
            "quality_weight": 0,
        }]}
        errors = route_errors(bad)
        self.assertTrue(any("base_url is not loopback" in e for e in errors))
        self.assertTrue(any("userinfo" in e for e in errors))
        self.assertTrue(any("max_context" in e for e in errors))
        self.assertTrue(any("use_cases" in e for e in errors))

    def test_env_negative_control(self):
        planted = (
            "STT_INGEST_MODE=ws\n"
            "OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz012345\n"
            "AUTH_PASSWORD=hunter2\n"
        )
        hits = env_credential_hits(planted)
        self.assertTrue(any("OPENAI_API_KEY" in h for h in hits))
        self.assertTrue(any("AUTH_PASSWORD" in h for h in hits))
        self.assertEqual(env_credential_hits("STT_INGEST_MODE=ws\n# API_KEY=example\n"), [])


if __name__ == "__main__":
    unittest.main()
