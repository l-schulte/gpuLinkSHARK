"""Unit tests for gpuLinkSHARK optimal-path behavior and loud failure modes."""

from __future__ import annotations

import json
import sys
import types
import unittest
from datetime import datetime, timezone
from io import BytesIO
from unittest.mock import patch


def _ensure_test_deps() -> None:
    if "mongoengine" not in sys.modules:
        try:
            import mongoengine  # noqa: F401
        except ImportError:
            me = types.ModuleType("mongoengine")
            me.connect = lambda *args, **kwargs: None
            sys.modules["mongoengine"] = me

    if "pycoshark" not in sys.modules:
        try:
            import pycoshark  # noqa: F401
        except ImportError:
            pycoshark = types.ModuleType("pycoshark")
            mongomodels = types.ModuleType("pycoshark.mongomodels")
            utils = types.ModuleType("pycoshark.utils")
            utils.create_mongodb_uri_string = lambda *args, **kwargs: "mongodb://localhost"
            utils.get_base_argparser = lambda *args, **kwargs: None

            class _ModelStub:
                objects = None

            for name in (
                "VCSSystem",
                "Commit",
                "IssueSystem",
                "Issue",
                "Project",
                "PullRequestSystem",
                "PullRequest",
                "GpuLinkResult",
            ):
                setattr(mongomodels, name, type(name, (_ModelStub,), {}))
            mongomodels.GpuLinkCandidate = type("GpuLinkCandidate", (types.SimpleNamespace,), {})

            pycoshark.mongomodels = mongomodels
            pycoshark.utils = utils
            sys.modules["pycoshark"] = pycoshark
            sys.modules["pycoshark.mongomodels"] = mongomodels
            sys.modules["pycoshark.utils"] = utils


_ensure_test_deps()

from gpulinkshark.systemone_client import SystemOneClient, SystemOneProtocolError, SystemOneRequestError  # noqa: E402
from gpulinkshark.config import DEFAULT_MODEL, Config  # noqa: E402
from gpulinkshark.linker import CandidateMeta, GpuLinkSHARK, OptimalPathError  # noqa: E402
from gpulinkshark.slurm import (  # noqa: E402
    SlurmConfig,
    SlurmSubmissionError,
    _find_repo_root,
    _stage_gpulink_source,
    build_sbatch_command,
    monitor_slurm_job,
    parse_sbatch_job_id,
    submit_to_slurm,
)


class _FakeObj:
    def __init__(self, **kwargs: object) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object], status: int = 200) -> None:
        self.status = status
        self._body = BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._body.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_config(**overrides: object) -> Config:
    defaults: dict[str, object] = {
        "db_host": "localhost",
        "db_port": 27017,
        "db_user": "user",
        "db_password": "pw",
        "db_database": "smartshark",
        "db_authentication": "admin",
        "ssl_enabled": False,
        "project_name": "demo",
        "endpoint_url": "http://localhost:30000/v1/systemone",
        "model": DEFAULT_MODEL,
        "threshold": 0.7,
        "request_timeout_s": 10.0,
        "log_level": "INFO",
    }
    defaults.update(overrides)
    return Config(**defaults)  # type: ignore[arg-type]


class TestGpuLinkSHARK(unittest.TestCase):
    def test_extract_candidate_numbers_ignores_shas_and_code_blocks(self) -> None:
        msg = (
            "Fix crash in parser (#108), see GH-42, issue_77, and bare 99.\n"
            "Cherry-picked from 0123456789abcdef0123456789abcdef01234567.\n"
            "`#222` and ```\n333\n```\n"
            "git-svn-id: https://svn.example.org/repo/trunk@444 1234"
        )
        nums = GpuLinkSHARK.extract_candidate_numbers(msg)
        self.assertEqual(nums, ["108", "42", "77", "99"])

    def test_link_commit_optimal_path_filters_by_model_probabilities(self) -> None:
        cfg = _make_config(threshold=0.7)
        response_payload = {
            "model": "Cloudflare/clef-flash",
            "answers": {
                "ref_42": {"type": "noul", "noul": 0.10},
                "ref_108": {"type": "noul", "noul": 0.90},
            },
        }

        candidates = {
            "42": [CandidateMeta(
                external_id="42",
                issue=_FakeObj(id="obj-42"),  # type: ignore[arg-type]
                title="Add dark mode",
                is_pull_request=False,
                status="open",
                created_at_iso=datetime(2024, 1, 1, tzinfo=timezone.utc).isoformat(),
                issue_system_id="its-1",
                issue_system_name="GitHub",
            )],
            "108": [CandidateMeta(
                external_id="108",
                issue=_FakeObj(id="obj-108"),  # type: ignore[arg-type]
                title="Fix parser crash on empty payload",
                is_pull_request=True,
                status="closed",
                created_at_iso=datetime(2024, 11, 1, tzinfo=timezone.utc).isoformat(),
                issue_system_id="its-1",
                issue_system_name="GitHub",
            )],
        }

        commit = _FakeObj(
            revision_hash="abc123",
            message="Fix parser crash (cherry-picked from upstream #42, PR 108)",
        )

        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(response_payload)):
            linker = GpuLinkSHARK(cfg)
            linked = linker.link_commit(commit, "octo/repo", candidates)  # type: ignore[arg-type]

        self.assertEqual(linked, ["obj-108"])

    def test_raises_on_non_string_commit_message(self) -> None:
        linker = GpuLinkSHARK(_make_config())
        commit = _FakeObj(revision_hash="abc123", message=None)
        with self.assertRaises(OptimalPathError):
            linker.link_commit(commit, "octo/repo", {})  # type: ignore[arg-type]

    def test_chunks_when_candidates_exceed_64(self) -> None:
        seen_question_counts: list[int] = []

        class _StubClient:
            def decide_nouls(self, state: str, questions: dict) -> dict[str, float]:
                seen_question_counts.append(len(questions))
                self.last_state = state
                return {key: 0.95 for key in questions}

        client = _StubClient()
        linker = GpuLinkSHARK(_make_config(), client=client)  # type: ignore[arg-type]
        candidates = {
            str(i): [CandidateMeta(
                external_id=str(i),
                issue=_FakeObj(id=f"obj-{i}"),  # type: ignore[arg-type]
                title=f"Issue {i}",
                is_pull_request=False,
                status="open",
                created_at_iso=None,
                issue_system_id="its-1",
                issue_system_name="GitHub",
            )]
            for i in range(1, 66)
        }
        commit = _FakeObj(
            revision_hash="abc123",
            author_date=datetime(2024, 12, 1, tzinfo=timezone.utc),
            message=" ".join(f"#{i}" for i in range(1, 66)),
        )
        linked = linker.link_commit(commit, "octo/repo", candidates)  # type: ignore[arg-type]
        self.assertEqual(seen_question_counts, [64, 1])
        self.assertEqual(len(linked), 65)
        self.assertIn("Commit date: 2024-12-01T00:00:00+00:00", client.last_state)

    def test_raises_on_non_github_vcs_system(self) -> None:
        with self.assertRaises(OptimalPathError):
            GpuLinkSHARK._extract_github_slug("https://issues.apache.org/jira")

    def test_extracts_slug_from_https_and_ssh_urls(self) -> None:
        for url in ("https://github.com/octo/repo.git", "https://github.com/octo/repo/", "git@github.com:octo/repo.git"):
            self.assertEqual(GpuLinkSHARK._extract_github_slug(url), "octo/repo")

    def test_request_timeout_names_the_commit(self) -> None:
        commit = _FakeObj(id="cid-1", revision_hash="abc123", message="Fix #10", linked_issue_ids=[])
        issue = _FakeObj(id="obj-10", external_id="10", title="t", status="open")
        linker = GpuLinkSHARK(_make_config())
        candidates = {"10": [CandidateMeta("10", issue, "t", False, "open", None, "its-1", "GitHub")]}  # type: ignore[arg-type]
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaisesRegex(SystemOneRequestError, "abc123.*within 10s"):
                linker.evaluate_commit(commit, "octo/repo", candidates)  # type: ignore[arg-type]

    def test_uses_latest_issue_system_per_url(self) -> None:
        old = _FakeObj(id="its-1", url="https://api.github.com/repos/octo/a/issues", collection_date=datetime(2026, 1, 1))
        new = _FakeObj(id="its-2", url="https://api.github.com/repos/octo/a/issues", collection_date=datetime(2026, 2, 1))
        jira = _FakeObj(
            id="its-3", url="https://jira.example.org/rest/api/2/search?jql=project=ABC", collection_date=datetime(2025, 1, 1)
        )
        for systems in ([old, new, jira], [new, old, jira]):
            self.assertEqual(GpuLinkSHARK._latest_issue_systems(systems), [new, jira])

    def test_systemone_client_raises_on_malformed_response(self) -> None:
        client = SystemOneClient("http://localhost:30000/v1/systemone", "Cloudflare/clef-flash")
        questions = {"ref_1": {"type": "noul", "instructions": "test"}}
        bad_payload = {"answers": {"ref_1": {"type": "choice", "choice": "yes"}}}
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(bad_payload)):
            with self.assertRaises(SystemOneProtocolError):
                client.decide_nouls({"commit_message": "x"}, questions)
        out_of_range = {"answers": {"ref_1": {"type": "noul", "noul": 1.5}}}
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(out_of_range)):
            with self.assertRaises(SystemOneProtocolError):
                client.decide_nouls({"commit_message": "x"}, questions)

    def test_build_sbatch_command_passes_arguments_in_info_json_order(self) -> None:
        import shlex
        from pathlib import Path

        cfg = _make_config(
            db_host="db.example.org",
            db_password="p w'$x",
            project_name="bhima",
            limit=10,
            dry_run=True,
        )
        slurm = SlurmConfig(partition="gpu", gres="gpu:1", constraint="nvidiagpu&gpumem.24gib")
        words = shlex.split(build_sbatch_command(cfg, slurm))
        script = words.index("/shared/$USER/gpulinkshark_slurm/execute.sh")
        for option in (
            "--job-name=gpulinkshark-bhima",
            "--partition=gpu",
            "--chdir=/tmp",
            "--gres=gpu:1",
            "--constraint=nvidiagpu&gpumem.24gib",
            "--output=/shared/%u/slurm_logs/%x_%j.out",
        ):
            self.assertIn(option, words[1:script])

        info_json = Path(__file__).resolve().parent.parent / "plugin_packaging" / "info.json"
        arguments = [a for a in json.loads(info_json.read_text(encoding="utf-8"))["arguments"] if a["type"] == "execute"]
        names = [a["name"] for a in sorted(arguments, key=lambda a: a["position"])]
        passed = dict(zip(names, words[script + 1 :]))
        self.assertEqual(passed["plugin_path"], "/shared/$USER/gpulinkshark_slurm")
        self.assertEqual(passed["db_password"], "p w'$x")
        self.assertEqual(passed["db_hostname"], "db.example.org")
        self.assertEqual(passed["ssl_enabled"], "")
        self.assertEqual(passed["project_name"], "bhima")
        self.assertEqual(passed["model"], cfg.model)
        self.assertEqual(passed["threshold"], str(cfg.threshold))
        self.assertEqual(
            words[script + 1 + len(names) :],
            [
                "--request-timeout-s",
                str(cfg.request_timeout_s),
                "--limit",
                "10",
                "--dry-run",
                "--dry-run-jsonl",
                "/shared/$USER/slurm_logs/gpulinkshark-bhima_dry_run.jsonl",
            ],
        )

    def test_model_revision_is_pinned_and_required(self) -> None:
        from pathlib import Path

        info_json = Path(__file__).resolve().parent.parent / "plugin_packaging" / "info.json"
        arguments = json.loads(info_json.read_text(encoding="utf-8"))["arguments"]
        self.assertEqual([a["default"] for a in arguments if a["name"] == "model"], [DEFAULT_MODEL])

        slurm = SlurmConfig(partition="gpu")
        command = build_sbatch_command(_make_config(db_host="db.example.org", model="org/model@abc"), slurm)
        self.assertIn(" org/model@abc ", command)
        with self.assertRaises(ValueError):
            build_sbatch_command(_make_config(db_host="db.example.org", model="org/model"), slurm)

    def test_slurm_config_rejects_invalid_poll_interval(self) -> None:
        with self.assertRaises(ValueError):
            SlurmConfig(partition="gpu", poll_interval_s=0.0)

    def test_config_rejects_non_positive_limit(self) -> None:
        with self.assertRaises(ValueError):
            _make_config(limit=0)

    def test_prose_state_format_includes_role_and_context(self) -> None:
        captured: dict[str, object] = {}

        class _StubClient:
            def decide_nouls(self, state: str, questions: dict) -> dict[str, float]:
                captured["state"] = state
                return {key: 0.95 for key in questions}

        linker = GpuLinkSHARK(_make_config(), client=_StubClient())  # type: ignore[arg-type]
        candidates = {
            "10": [CandidateMeta(
                external_id="10",
                issue=_FakeObj(id="obj-10"),  # type: ignore[arg-type]
                title="Fix login crash",
                is_pull_request=False,
                status="closed",
                created_at_iso="2024-01-01T00:00:00+00:00",
                issue_system_id="its-1",
                issue_system_name="GitHub",
            )]
        }
        commit = _FakeObj(
            revision_hash="abc123",
            author_date=datetime(2024, 1, 2, tzinfo=timezone.utc),
            message="Fixes #10",
        )
        linked = linker.link_commit(commit, "octo/repo", candidates)  # type: ignore[arg-type]
        self.assertEqual(linked, ["obj-10"])
        state_str = captured["state"]
        self.assertIsInstance(state_str, str)
        self.assertIn("You are a researcher validating data in a software repository.", state_str)  # type: ignore[arg-type]
        self.assertIn("Commit date: 2024-01-02T00:00:00+00:00", state_str)  # type: ignore[arg-type]
        self.assertIn("Fix login crash", state_str)  # type: ignore[arg-type]

    def _run_with_mock_db(
        self,
        cfg: Config,
        commits: list,
        issues: list,
        response_payload: dict[str, object],
        issue_systems: list | None = None,
        existing_audits: list | None = None,
    ) -> int:
        self._updated: list[tuple[object, object]] = []
        self._audit_updated: list[tuple[object, object, object]] = []
        self._audit_deleted: list[tuple[object, object]] = []

        class _QueryStub(list):
            def __init__(self, items: list, on_update: object = None, on_delete: object = None) -> None:
                super().__init__(items)
                self._on_update = on_update
                self._on_delete = on_delete

            def delete(self) -> int:
                self._on_delete()  # type: ignore[misc]
                return 1

            def only(self, *args: object) -> _QueryStub:
                return self

            def limit(self, n: int) -> list:
                return list(self[:n])

            def update_one(self, **kwargs: object) -> int:
                if self._on_update is not None:
                    self._on_update(kwargs)
                return 1

        with (
            patch("gpulinkshark.linker.connect"),
            patch("gpulinkshark.linker.Project") as mock_proj,
            patch("gpulinkshark.linker.VCSSystem") as mock_vcs,
            patch("gpulinkshark.linker.IssueSystem") as mock_its,
            patch("gpulinkshark.linker.Issue") as mock_issue,
            patch("gpulinkshark.linker.Commit") as mock_commit,
            patch("gpulinkshark.linker.GpuLinkResult") as mock_audit,
            patch("urllib.request.urlopen", side_effect=lambda *args, **kwargs: _FakeHTTPResponse(response_payload)),
        ):
            mock_proj.objects.return_value = [_FakeObj(id="proj-1")]
            mock_vcs.objects.return_value = [_FakeObj(id="vcs-1", url="https://github.com/octo/repo.git")]
            mock_its.objects.return_value = issue_systems or [
                _FakeObj(id="its-1", url="https://github.com/octo/repo", type="github")
            ]
            mock_issue.objects.side_effect = (
                (lambda issue_system_ids=None: [i for i in issues if getattr(i, "issue_system_id", None) == issue_system_ids])
                if issue_systems and len(issue_systems) > 1
                else (lambda **kw: issues)
            )
            mock_commit.objects.side_effect = lambda **kw: _QueryStub(
                commits,
                on_update=lambda upd: self._updated.append((kw.get("id"), upd)),
            )
            mock_audit.objects.side_effect = lambda **kw: _QueryStub(
                (existing_audits or []) if "vcs_system_id" in kw else [],
                on_update=lambda upd: self._audit_updated.append((kw.get("commit_id"), kw.get("issue_system_id"), upd)),
                on_delete=lambda: self._audit_deleted.append((kw.get("commit_id"), kw.get("issue_system_id"))),
            )
            return GpuLinkSHARK(cfg).run()

    def test_dry_run_with_limit_does_not_save_commits(self) -> None:
        cfg = _make_config(limit=1, dry_run=True)
        save_calls = 0

        class _CommitStub:
            def __init__(self, id: str, revision_hash: str, message: str) -> None:
                self.id = id
                self.revision_hash = revision_hash
                self.message = message
                self.linked_issue_ids: list[str] = []

            def save(self) -> None:
                nonlocal save_calls
                save_calls += 1

        c1 = _CommitStub("cid-1", "c1", "Fixes #10")
        c2 = _CommitStub("cid-2", "c2", "Fixes #10")
        issue_10 = _FakeObj(id="obj-10", external_id="10", title="Bug", is_pull_request=False, status="open", created_at=None)
        response_payload = {"answers": {"ref_10": {"type": "noul", "noul": 0.95}}}

        total = self._run_with_mock_db(cfg, [c1, c2], [issue_10], response_payload)
        self.assertEqual(total, 1)
        self.assertEqual(save_calls, 0)
        self.assertEqual(c1.linked_issue_ids, [])

    def test_multi_issue_system_links_and_audits_per_issue_system(self) -> None:
        cfg = _make_config(dry_run=False)
        c1 = _FakeObj(id="cid-1", revision_hash="c1", message="Fixes #10 and #20", linked_issue_ids=[])
        issue_10 = _FakeObj(
            id="obj-10",
            issue_system_id="its-1",
            external_id="10",
            title="Bug in repo A",
            is_pull_request=False,
            status="open",
            created_at=None,
        )
        issue_20 = _FakeObj(
            id="obj-20",
            issue_system_id="its-2",
            external_id="20",
            title="Bug in repo B",
            is_pull_request=False,
            status="open",
            created_at=None,
        )
        response_payload = {
            "answers": {
                "ref_10": {"type": "noul", "noul": 0.95},
                "ref_20": {"type": "noul", "noul": 0.90},
            }
        }
        issue_systems = [
            _FakeObj(id="its-1", url="https://github.com/octo/repo-a", type="github"),
            _FakeObj(id="its-2", url="https://github.com/octo/repo-b", type="github"),
        ]

        total = self._run_with_mock_db(
            cfg,
            [c1],
            [issue_10, issue_20],
            response_payload,
            issue_systems=issue_systems,
        )
        self.assertEqual(total, 2)
        self.assertEqual(self._updated, [("cid-1", {"set__linked_issue_ids": ["obj-10", "obj-20"]})])
        self.assertEqual(len(self._audit_updated), 2)
        self.assertEqual(self._audit_updated[0][0], "cid-1")
        self.assertEqual(self._audit_updated[0][1], "its-1")
        self.assertEqual(self._audit_updated[1][0], "cid-1")
        self.assertEqual(self._audit_updated[1][1], "its-2")
        audit_1 = self._audit_updated[0][2]
        self.assertNotIn("set__linked_issue_ids", audit_1)
        self.assertEqual(
            [(c.issue_id, c.probability) for c in audit_1["set__candidates"]],
            [("obj-10", 0.95)],
        )

    def test_links_jira_and_github_issues_in_one_run(self) -> None:
        commit = _FakeObj(id="cid-1", revision_hash="c1", message="ABC-10 Fix login (#20)", linked_issue_ids=[])
        issues = [
            _FakeObj(id=f"obj-{ext}", issue_system_id=its, external_id=ext, title="t", status="open")
            for its, ext in (("jira", "ABC-10"), ("jira", "XYZ-10"), ("gh", "10"), ("gh", "20"))
        ]
        issue_systems = [
            _FakeObj(id="jira", url="https://jira.example.org/rest/api/2/search?jql=project=ABC", type="jira"),
            _FakeObj(id="gh", url="https://api.github.com/repos/octo/repo/issues", type="github"),
        ]
        probabilities = {"ref_ABC-10": 0.95, "ref_XYZ-10": 0.1, "ref_10": 0.1, "ref_20": 0.9}
        response_payload = {"answers": {key: {"type": "noul", "noul": p} for key, p in probabilities.items()}}

        self._run_with_mock_db(_make_config(), [commit], issues, response_payload, issue_systems=issue_systems)

        self.assertEqual(self._updated, [("cid-1", {"set__linked_issue_ids": ["obj-ABC-10", "obj-20"]})])
        self.assertEqual(
            [(its, [c.issue_id for c in upd["set__candidates"]]) for _, its, upd in self._audit_updated],
            [("jira", ["obj-ABC-10", "obj-XYZ-10"]), ("gh", ["obj-10", "obj-20"])],
        )

    def test_asks_about_all_issue_systems_in_one_request_in_fixed_order(self) -> None:
        issues = [
            _FakeObj(id=f"obj-{ext}", issue_system_id=its, external_id=ext, title="t", status="open")
            for its, ext in (("jira", "XYZ-10"), ("jira", "ABC-10"), ("jira", "ABC-9"), ("gh", "100"), ("gh", "10"))
        ]
        systems = [_FakeObj(id="jira", url="u1", type="jira"), _FakeObj(id="gh", url="u2", type="github")]
        commit = _FakeObj(revision_hash="c1", message="Merge #100: ABC-10, ABC-9")
        requests: list[tuple[str, dict]] = []

        class _StubClient:
            def decide_nouls(self, state: str, questions: dict) -> dict[str, float]:
                requests.append((state, questions))
                return {key: 0.95 for key in questions}

        linker = GpuLinkSHARK(_make_config(), client=_StubClient())  # type: ignore[arg-type]
        for order in (1, -1):
            with patch("gpulinkshark.linker.Issue") as mock_issue:
                mock_issue.objects.side_effect = lambda issue_system_ids: [
                    i for i in issues[::order] if i.issue_system_id == issue_system_ids
                ]
                index = linker._build_candidate_index(systems[::order])
            linker.evaluate_commit(commit, "octo/repo", index)  # type: ignore[arg-type]

        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0], requests[1])
        state, questions = requests[0]
        self.assertEqual(list(questions), ["ref_ABC-9", "ref_10", "ref_ABC-10", "ref_XYZ-10", "ref_100"])
        self.assertIn("- ABC-9 (type=Jira issue, status=open", state)
        self.assertEqual(
            questions["ref_ABC-10"]["instructions"],
            "Does the number 10 in the commit message of the repository octo/repo refer to the Jira issue "
            "with the key ABC-10?",
        )

    def test_raises_on_unknown_issue_system_type_and_shared_keys(self) -> None:
        issue = _FakeObj(id="obj-10", external_id="10", title="t", status="open")
        with patch("gpulinkshark.linker.Issue") as mock_issue:
            mock_issue.objects.return_value = [issue]
            with self.assertRaisesRegex(OptimalPathError, "u1 has type None"):
                GpuLinkSHARK._build_candidate_index([_FakeObj(id="a", url="u1", type=None)])
            with self.assertRaisesRegex(OptimalPathError, "Duplicate Issue external_id '10'"):
                GpuLinkSHARK._build_candidate_index(
                    [_FakeObj(id="a", url="u1", type="github"), _FakeObj(id="b", url="u2", type="github")]
                )

    def test_dry_run_jsonl_records_accepted_and_rejected_candidates(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_file = Path(tmpdir) / "decisions.jsonl"
            cfg = _make_config(limit=1, dry_run=True, dry_run_jsonl=str(jsonl_file))

            class _CommitStub:
                id = "cid-1"
                revision_hash = "c1"
                message = "Fixes #10, port 20"
                linked_issue_ids: list[str] = []

            issue_10 = _FakeObj(id="obj-10", external_id="10", title="Bug", is_pull_request=False, status="open", created_at=None)
            issue_20 = _FakeObj(id="obj-20", external_id="20", title="Other", is_pull_request=False, status="open", created_at=None)
            response_payload = {
                "answers": {
                    "ref_10": {"type": "noul", "noul": 0.95},
                    "ref_20": {"type": "noul", "noul": 0.05},
                }
            }

            self._run_with_mock_db(cfg, [_CommitStub()], [issue_10, issue_20], response_payload)

            lines = jsonl_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertTrue(rec["candidates"]["10"]["linked"])
            self.assertEqual(rec["candidates"]["10"]["probability"], 0.95)
            self.assertFalse(rec["candidates"]["20"]["linked"])
            self.assertEqual(rec["linked_issue_ids"], ["obj-10"])

    def test_dry_run_jsonl_ignored_when_not_dry_run(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_file = Path(tmpdir) / "decisions.jsonl"
            cfg = _make_config(limit=1, dry_run=False, dry_run_jsonl=str(jsonl_file))
            commit = _FakeObj(id="cid-1", revision_hash="c1", message="Fixes #10", linked_issue_ids=[])
            issue_10 = _FakeObj(id="obj-10", external_id="10", title="Bug", is_pull_request=False, status="open", created_at=None)
            response_payload = {"answers": {"ref_10": {"type": "noul", "noul": 0.95}}}

            self._run_with_mock_db(cfg, [commit], [issue_10], response_payload)
            self.assertFalse(jsonl_file.exists())

    def test_rerun_clears_stale_links_and_audits(self) -> None:
        cfg = _make_config(dry_run=False)
        # Linked by an earlier run; now the model rejects #10 and #30 is no longer an existing Issue.
        c1 = _FakeObj(id="cid-1", revision_hash="c1", message="Fixes #10", linked_issue_ids=["obj-10"])
        c2 = _FakeObj(id="cid-2", revision_hash="c2", message="Refs #30", linked_issue_ids=["obj-30"])
        issue_10 = _FakeObj(id="obj-10", external_id="10", title="Bug", is_pull_request=False, status="open", created_at=None)
        response_payload = {"answers": {"ref_10": {"type": "noul", "noul": 0.1}}}
        existing = [
            _FakeObj(commit_id="cid-1", issue_system_id="its-1"),
            _FakeObj(commit_id="cid-2", issue_system_id="its-1"),
        ]

        total = self._run_with_mock_db(cfg, [c1, c2], [issue_10], response_payload, existing_audits=existing)

        self.assertEqual(total, 0)
        self.assertEqual(
            self._updated,
            [("cid-1", {"set__linked_issue_ids": []}), ("cid-2", {"set__linked_issue_ids": []})],
        )
        self.assertEqual([(c, i) for c, i, _ in self._audit_updated], [("cid-1", "its-1")])
        self.assertEqual(self._audit_deleted, [("cid-2", "its-1")])

    def test_unchanged_links_are_not_rewritten(self) -> None:
        cfg = _make_config(dry_run=False)
        c1 = _FakeObj(id="cid-1", revision_hash="c1", message="Fixes #10", linked_issue_ids=["obj-10"])
        c2 = _FakeObj(id="cid-2", revision_hash="c2", message="No refs", linked_issue_ids=[])
        issue_10 = _FakeObj(id="obj-10", external_id="10", title="Bug", is_pull_request=False, status="open", created_at=None)
        response_payload = {"answers": {"ref_10": {"type": "noul", "noul": 0.95}}}

        total = self._run_with_mock_db(cfg, [c1, c2], [issue_10], response_payload)

        self.assertEqual(total, 1)
        self.assertEqual(self._updated, [])
        self.assertEqual(self._audit_deleted, [])

    def test_run_saves_linked_issues_and_pull_requests(self) -> None:
        cfg = _make_config(dry_run=False)
        commit = _FakeObj(id="cid-1", revision_hash="c1", message="Fixes #10, merged PR #20", linked_issue_ids=[])
        issue_10 = _FakeObj(id="obj-10", external_id="10", title="Bug", is_pull_request=False, status="closed", created_at=None)
        issue_20 = _FakeObj(id="obj-20", external_id="20", title="Fix bug", is_pull_request=True, status="closed", created_at=None)
        response_payload = {
            "answers": {
                "ref_10": {"type": "noul", "noul": 0.95},
                "ref_20": {"type": "noul", "noul": 0.85},
            }
        }

        total = self._run_with_mock_db(cfg, [commit], [issue_10, issue_20], response_payload)
        self.assertEqual(total, 2)
        self.assertEqual(self._updated, [("cid-1", {"set__linked_issue_ids": ["obj-10", "obj-20"]})])

    def test_wait_until_ready_succeeds_and_times_out_loudly(self) -> None:
        client = SystemOneClient("http://127.0.0.1:30000/v1/systemone", "Cloudflare/clef-flash")
        self.assertEqual(client.health_url(), "http://127.0.0.1:30000/health")

        with (
            patch("urllib.request.urlopen", side_effect=[ConnectionResetError("starting"), _FakeHTTPResponse({}, status=200)]),
            patch("time.sleep", return_value=None),
        ):
            client.wait_until_ready(timeout_s=1.0, poll_interval_s=0.0)

        with (
            patch("urllib.request.urlopen", side_effect=TimeoutError("still starting")),
            patch("time.sleep", return_value=None),
        ):
            with self.assertRaises(SystemOneRequestError):
                client.wait_until_ready(timeout_s=0.05, poll_interval_s=0.0)

    def test_build_sbatch_command_rejects_loopback_db_host(self) -> None:
        cfg = _make_config(db_host="localhost")
        slurm = SlurmConfig(partition="gpu")
        with self.assertRaises(ValueError):
            build_sbatch_command(cfg, slurm)

    def test_submit_to_slurm_raises_on_nonzero_sbatch_exit(self) -> None:
        cfg = _make_config(db_host="db.example.org")
        slurm = SlurmConfig(partition="gpu", ssh_host="slurm-login")
        stage_ok = _FakeObj(returncode=0, stdout="", stderr=b"")
        sbatch_fail = _FakeObj(returncode=1, stdout="", stderr="sbatch: error: invalid partition")
        with patch("subprocess.run", side_effect=[stage_ok, sbatch_fail]) as mock_run:
            with self.assertRaises(SlurmSubmissionError):
                submit_to_slurm(cfg, slurm)
        self.assertEqual(mock_run.call_args.args[0][:2], ["ssh", "slurm-login"])
        self.assertTrue(mock_run.call_args.args[0][2].startswith("sh -c 'sbatch "))

    def test_submit_to_slurm_returns_sbatch_output(self) -> None:
        cfg = _make_config(db_host="db.example.org")
        slurm = SlurmConfig(partition="gpu")
        fake_proc = _FakeObj(returncode=0, stdout="Submitted batch job 123456\n", stderr="")
        with (
            patch("gpulinkshark.slurm._stage_gpulink_source"),
            patch("subprocess.run", return_value=fake_proc),
        ):
            out = submit_to_slurm(cfg, slurm)
        self.assertEqual(out, "Submitted batch job 123456")
        self.assertEqual(parse_sbatch_job_id(out), "123456")

    def test_monitor_slurm_job_completes_and_fails_loudly(self) -> None:
        slurm = SlurmConfig(partition="gpu", ssh_host="slurm-login", poll_interval_s=0.01)
        responses = [
            _FakeObj(returncode=0, stdout="RUNNING\n", stderr=""),
            _FakeObj(returncode=0, stdout="[DRY-RUN] abc -> ['1']\n", stderr=""),
            _FakeObj(returncode=0, stdout="", stderr=""),
            _FakeObj(returncode=0, stdout="", stderr=""),
            _FakeObj(returncode=0, stdout="5426683|RUNNING|0:0\n", stderr=""),
            _FakeObj(returncode=0, stdout="5426683|COMPLETED|0:0\n", stderr=""),
        ]
        with (
            patch("subprocess.run", side_effect=responses),
            patch("time.sleep", return_value=None),
        ):
            self.assertEqual(monitor_slurm_job("5426683", "bhima", slurm), "COMPLETED")

        fail_responses = [
            _FakeObj(returncode=0, stdout="", stderr=""),
            _FakeObj(returncode=0, stdout="", stderr=""),
            _FakeObj(returncode=0, stdout="5426683|FAILED|1:0\n", stderr=""),
        ]
        with (
            patch("subprocess.run", side_effect=fail_responses),
            patch("time.sleep", return_value=None),
        ):
            with self.assertRaises(SlurmSubmissionError):
                monitor_slurm_job("5426683", "bhima", slurm)

    def test_stage_gpulink_source_streams_tar_over_ssh_without_pycache(self) -> None:
        import tarfile

        slurm = SlurmConfig(partition="gpu", ssh_host="slurm-login", rebuild_sif=True)
        ok_proc = _FakeObj(returncode=0, stdout=b"", stderr=b"")
        with patch("subprocess.run", return_value=ok_proc) as mock_run:
            _stage_gpulink_source(slurm)

        cmd = mock_run.call_args.args[0]
        self.assertEqual(cmd[:2], ["ssh", "slurm-login"])
        self.assertIn('rm -f "/shared/$USER/gpulinkshark_slurm/gpulinkshark.sif"', cmd[2])
        tar_bytes = mock_run.call_args.kwargs["input"]
        with tarfile.open(fileobj=BytesIO(tar_bytes), mode="r:") as tar:
            names = tar.getnames()
        self.assertIn("pyproject.toml", names)
        self.assertIn("gpuLinkSHARK.def", names)
        self.assertIn("execute.sh", names)
        self.assertIn("gpulinkshark/slurm.py", names)
        self.assertFalse(any("__pycache__" in n for n in names))

    def test_find_repo_root_raises_when_build_files_missing(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_pkg = Path(tmpdir) / "site-packages" / "gpulinkshark" / "slurm.py"
            fake_pkg.parent.mkdir(parents=True)
            fake_pkg.write_text("", encoding="utf-8")
            with (
                patch("gpulinkshark.slurm.__file__", str(fake_pkg)),
                patch("gpulinkshark.slurm.Path.cwd", return_value=Path(tmpdir)),
                patch("pathlib.Path.is_file", return_value=False),
            ):
                with self.assertRaises(SlurmSubmissionError):
                    _find_repo_root()


if __name__ == "__main__":
    unittest.main()
