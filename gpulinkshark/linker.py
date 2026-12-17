"""Core optimal-path issue/PR linking logic with a System One decision model."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mongoengine import connect
from pycoshark.mongomodels import (
    Commit,
    GpuLinkCandidate,
    GpuLinkResult,
    Issue,
    IssueSystem,
    Project,
    VCSSystem,
)
from pycoshark.utils import create_mongodb_uri_string

from gpulinkshark.config import Config
from gpulinkshark.systemone_client import SystemOneClient, SystemOneRequestError

MAX_QUESTIONS = 64

# IssueSystem.type -> name in the prompt
_ISSUE_SYSTEM_NAMES = {"github": "GitHub", "jira": "Jira", "bugzilla": "Bugzilla"}

_MD_STRIP_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`|<!--[\s\S]*?-->", re.MULTILINE)
_GH_SLUG_RE = re.compile(r"github\.com[/:](?:repos/)?(?P<slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", re.IGNORECASE)
_SHA_TOKEN_RE = re.compile(r"\b[0-9a-f]{40}\b", re.IGNORECASE)
# Expected matches (group 'num'):
#   "#123", "(#123)", "GH-123", "gh-123", "fixes 123", "PR 123", "issue_123",
#   "org/repo#123", "https://github.com/org/repo/issues/123" -> "123"
# Non-matches:
#   "v123", "foo123" (preceded by [A-Za-z0-9]), "123abc" (no trailing word boundary)
_CANDIDATE_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(?:#|GH-)?(?P<num>[0-9]+)\b", re.IGNORECASE)


class OptimalPathError(RuntimeError):
    """Raised whenever database state or input diverges from the optimal path."""


@dataclass(frozen=True, slots=True)
class CandidateMeta:
    """Metadata for an existing Issue/PR number in the target repository."""

    external_id: str
    issue: Issue
    title: str
    is_pull_request: bool
    status: str | None
    created_at_iso: str | None
    issue_system_id: Any
    issue_system_name: str

    @property
    def kind(self) -> str:
        """Name in the prompt, e.g. "Jira issue" or "GitHub pull request"."""
        return f"{self.issue_system_name} {'pull request' if self.is_pull_request else 'issue'}"


class GpuLinkSHARK:
    """Links commits to the Issues/PRs of the same project via a System One decision model."""

    def __init__(self, cfg: Config, client: SystemOneClient | None = None) -> None:
        self._cfg = cfg
        self._client = client or SystemOneClient(
            endpoint_url=cfg.endpoint_url,
            model=cfg.model_name,
            timeout_s=cfg.request_timeout_s,
        )
        self._log = logging.getLogger("gpulinkshark")

    def run(self) -> int:
        """Execute linking for the configured project and return total links created."""
        if self._cfg.wait_for_server_s > 0.0:
            self._log.info("Waiting up to %.0fs for the model server at %s", self._cfg.wait_for_server_s, self._client.health_url())
            self._client.wait_until_ready(timeout_s=self._cfg.wait_for_server_s)

        uri = create_mongodb_uri_string(
            self._cfg.db_user,
            self._cfg.db_password,
            self._cfg.db_host,
            self._cfg.db_port,
            self._cfg.db_authentication,
            self._cfg.ssl_enabled,
        )
        connect(self._cfg.db_database, host=uri)

        project = self._get_single(Project.objects(name=self._cfg.project_name), f"Project {self._cfg.project_name!r}")
        vcs_system = self._get_single(VCSSystem.objects(project_id=project.id), f"VCSSystem for {self._cfg.project_name!r}")
        issue_systems = list(IssueSystem.objects(project_id=project.id))
        if not issue_systems:
            raise OptimalPathError(f"Expected at least 1 IssueSystem for {self._cfg.project_name!r}, found 0")

        repo_slug = self._extract_github_slug(vcs_system.url)
        issue_systems = self._latest_issue_systems(issue_systems)
        candidates_by_number = self._build_candidate_index(issue_systems)
        candidates_by_id = {meta.external_id: meta for metas in candidates_by_number.values() for meta in metas}
        for issue_system in issue_systems:
            count = sum(meta.issue_system_id == issue_system.id for meta in candidates_by_id.values())
            self._log.info("Loaded %d Issue/PR candidates from %s", count, issue_system.url)

        total_links = 0
        commits_qs = Commit.objects(vcs_system_ids=vcs_system.id).only(
            "id", "revision_hash", "vcs_system_ids", "message", "author_date", "linked_issue_ids"
        )
        if self._cfg.limit is not None:
            commits_qs = commits_qs.limit(self._cfg.limit)

        # Materialize lightweight commit tuples so long-running model HTTP calls cannot hit MongoDB's cursor timeout.
        commits = list(commits_qs)
        total_commits = len(commits)
        self._log.info("Processing %d commits for %s", total_commits, repo_slug)

        # Audit documents of earlier runs; removed below when a commit no longer has candidates for an IssueSystem.
        existing_audits = {
            (audit.commit_id, audit.issue_system_id)
            for audit in GpuLinkResult.objects(vcs_system_id=vcs_system.id).only("commit_id", "issue_system_id")
        }

        write_dry_run_jsonl = bool(self._cfg.dry_run and self._cfg.dry_run_jsonl)
        dry_run_records: list[dict[str, Any]] = []

        next_progress_pct = 5
        for idx, commit in enumerate(commits, start=1):
            linked_ids, decision_record = self.evaluate_commit(commit, repo_slug, candidates_by_number)
            if decision_record is not None and write_dry_run_jsonl:
                dry_run_records.append(decision_record)
            if self._cfg.dry_run:
                if linked_ids:
                    self._log.info("[DRY-RUN] %s -> %s", commit.revision_hash, linked_ids)
            else:
                audits: dict[Any, list[GpuLinkCandidate]] = {}
                for key, info in (decision_record["candidates"] if decision_record else {}).items():
                    meta = candidates_by_id[key]
                    audits.setdefault(meta.issue_system_id, []).append(
                        GpuLinkCandidate(issue_id=meta.issue.id, probability=info["probability"])
                    )
                for issue_system in issue_systems:
                    if issue_system.id in audits:
                        GpuLinkResult.objects(commit_id=commit.id, issue_system_id=issue_system.id).update_one(
                            set__vcs_system_id=vcs_system.id,
                            set__candidates=audits[issue_system.id],
                            set__model=self._cfg.model,
                            set__threshold=self._cfg.threshold,
                            set__created_at=datetime.now(timezone.utc),
                            upsert=True,
                        )
                    elif (commit.id, issue_system.id) in existing_audits:
                        GpuLinkResult.objects(commit_id=commit.id, issue_system_id=issue_system.id).delete()
                if list(commit.linked_issue_ids) != linked_ids:
                    # gpuLinkSHARK owns Commit.linked_issue_ids: overwrite (also with []) so links from earlier runs
                    # or other linkers do not survive.
                    Commit.objects(id=commit.id).update_one(set__linked_issue_ids=linked_ids)
            total_links += len(linked_ids)
            pct = (idx * 100) // total_commits
            if pct >= next_progress_pct:
                self._log.info(
                    "Progress %s: %d/%d commits (%d%%), %d links created",
                    repo_slug,
                    idx,
                    total_commits,
                    pct,
                    total_links,
                )
                next_progress_pct = ((pct // 5) + 1) * 5

        if write_dry_run_jsonl:
            jsonl_path = Path(self._cfg.dry_run_jsonl)  # type: ignore[arg-type]
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
                for record in dry_run_records:
                    jsonl_file.write(json.dumps(record) + "\n")
            self._log.info("Wrote dry-run decisions to %s", jsonl_path)
        self._log.info("Finished linking %s: %d total links created", repo_slug, total_links)
        return total_links

    def link_commit(
        self,
        commit: Commit,
        repo_slug: str,
        candidates_by_number: dict[str, list[CandidateMeta]],
    ) -> list[Any]:
        """Evaluate candidate numbers in a single commit message with the model."""
        linked_ids, _ = self.evaluate_commit(commit, repo_slug, candidates_by_number)
        return linked_ids

    def evaluate_commit(
        self,
        commit: Commit,
        repo_slug: str,
        candidates_by_number: dict[str, list[CandidateMeta]],
    ) -> tuple[list[Any], dict[str, Any] | None]:
        """Evaluate candidate numbers in a commit and return (linked_ids, decision_record)."""
        if not isinstance(commit.message, str):
            raise OptimalPathError(f"Commit {commit.revision_hash} has non-string message: {commit.message!r}")

        # Ascending by number, so that the prompt does not depend on the order in which the database returns the issues.
        numbers = sorted(self.extract_candidate_numbers(commit.message), key=lambda num: (int(num), num))
        numbered_candidates = [(num, meta) for num in numbers for meta in candidates_by_number.get(num, [])]
        candidates = [meta for _, meta in numbered_candidates]
        if not candidates:
            return [], None

        author_date = getattr(commit, "author_date", None)
        state = self._format_prose_state(
            repo_slug=repo_slug,
            commit_hash=commit.revision_hash,
            commit_date=author_date.isoformat() if author_date is not None else "unknown",
            commit_message=commit.message,
            candidates=candidates,
        )

        answers: dict[str, float] = {}
        for start in range(0, len(candidates), MAX_QUESTIONS):
            chunk = numbered_candidates[start : start + MAX_QUESTIONS]
            questions = {
                f"ref_{meta.external_id}": {
                    "type": "noul",
                    "instructions": (
                        f"Does the number {num} in the commit message of the repository {repo_slug} refer to the "
                        f"{meta.kind} with the key {meta.external_id}?"
                    ),
                }
                for num, meta in chunk
            }
            try:
                answers.update(self._client.decide_nouls(state, questions))
            except SystemOneRequestError as exc:
                raise SystemOneRequestError(
                    f"Commit {commit.revision_hash} ({len(state)} characters, {len(chunk)} questions): {exc}"
                ) from exc

        linked_ids: list[Any] = []
        candidate_decisions: dict[str, Any] = {}
        for meta in candidates:
            prob = answers[f"ref_{meta.external_id}"]
            linked = prob >= self._cfg.threshold
            if linked:
                linked_ids.append(meta.issue.id)
            candidate_decisions[meta.external_id] = {
                "title": meta.title,
                "is_pull_request": meta.is_pull_request,
                "probability": prob,
                "linked": linked,
            }

        record = {
            "revision_hash": commit.revision_hash,
            "message": commit.message,
            "candidates": candidate_decisions,
            "linked_issue_ids": [str(obj_id) for obj_id in linked_ids],
        }
        return linked_ids, record

    @staticmethod
    def _format_prose_state(
        repo_slug: str,
        commit_hash: str,
        commit_date: str,
        commit_message: str,
        candidates: list[CandidateMeta],
    ) -> str:
        candidate_lines = []
        for meta in candidates:
            candidate_lines.append(
                f"- {meta.external_id} (type={meta.kind}, status={meta.status or 'unknown'}, "
                f"created_at={meta.created_at_iso or 'unknown'}): {meta.title}"
            )
        candidates_block = "\n".join(candidate_lines)
        return (
            "You are a researcher validating data in a software repository. "
            "Your task is to determine if a number within a commit message refers to a specific issue "
            "or pull request.\n\n"
            "As input, you are provided with the repository name, the commit date, the commit message, "
            "and for each candidate its key, type (issue or pull request, and the system it belongs to), status, "
            "creation date, and title.\n\n"
            f"Repository: {repo_slug}\n"
            f"Commit hash: {commit_hash}\n"
            f"Commit date: {commit_date}\n"
            f"Commit message:\n{commit_message}\n\n"
            f"Candidate issues/PRs:\n{candidates_block}"
        )

    @staticmethod
    def extract_candidate_numbers(message: str) -> list[str]:
        """Extract unique integer tokens from a commit message, preserving order."""
        git_svn_start = message.find("git-svn-id:")
        if git_svn_start >= 0:
            message = message[:git_svn_start]

        cleaned = _MD_STRIP_RE.sub(" ", message)
        cleaned = _SHA_TOKEN_RE.sub(" ", cleaned)

        seen: set[str] = set()
        result: list[str] = []
        for match in _CANDIDATE_NUM_RE.finditer(cleaned):
            num = match.group("num")
            if num not in seen:
                seen.add(num)
                result.append(num)
        return result

    @staticmethod
    def _extract_github_slug(url: str) -> str:
        if not url or "github" not in url.lower():
            raise OptimalPathError(f"Expected a GitHub VCSSystem URL, got: {url!r}")
        match = _GH_SLUG_RE.search(url)
        if not match:
            raise OptimalPathError(f"Could not extract owner/repo slug from URL: {url!r}")
        slug = match.group("slug")
        return slug[:-4].lower() if slug.endswith(".git") else slug.lower()

    @staticmethod
    def _latest_issue_systems(issue_systems: list[Any]) -> list[Any]:
        """Return the most recently collected IssueSystem of each URL.

        issueSHARK creates a new IssueSystem on every run and stores changed issues as new documents, so using all
        IssueSystems of a URL would link a commit to several versions of the same issue.
        """
        latest: dict[str, Any] = {}
        for issue_system in issue_systems:
            url = issue_system.url
            if url not in latest or issue_system.collection_date > latest[url].collection_date:
                latest[url] = issue_system
        return list(latest.values())

    @staticmethod
    def _get_single(queryset: Any, label: str) -> Any:
        items = list(queryset)
        if len(items) != 1:
            raise OptimalPathError(f"Expected exactly 1 {label}, found {len(items)}")
        return items[0]

    @staticmethod
    def _build_candidate_index(issue_systems: list[Any]) -> dict[str, list[CandidateMeta]]:
        """Map each issue number to its issues in all systems: "123" to "123", but also to "ABC-123" and "XYZ-123"."""
        index: dict[str, list[CandidateMeta]] = {}
        seen: set[str] = set()
        for issue_system in issue_systems:
            if issue_system.type not in _ISSUE_SYSTEM_NAMES:
                raise OptimalPathError(
                    f"IssueSystem {issue_system.url} has type {issue_system.type!r}, "
                    f"expected one of {sorted(_ISSUE_SYSTEM_NAMES)}"
                )
            for issue in Issue.objects(issue_system_ids=issue_system.id):
                if not issue.external_id:
                    raise OptimalPathError(f"Issue {issue.id} is missing external_id")
                if issue.external_id in seen:
                    raise OptimalPathError(f"Duplicate Issue external_id {issue.external_id!r}")
                seen.add(issue.external_id)
                number = issue.external_id.rpartition("-")[2]
                if not number.isdigit():
                    raise OptimalPathError(f"Issue external_id {issue.external_id!r} does not end with a number")

                created_at = issue.created_at.isoformat() if getattr(issue, "created_at", None) else None
                meta = CandidateMeta(
                    external_id=issue.external_id,
                    issue=issue,
                    title=issue.title or "",
                    is_pull_request=bool(getattr(issue, "is_pull_request", False)),
                    status=getattr(issue, "status", None),
                    created_at_iso=created_at,
                    issue_system_id=issue_system.id,
                    issue_system_name=_ISSUE_SYSTEM_NAMES[issue_system.type],
                )
                index.setdefault(number, []).append(meta)

        for metas in index.values():
            metas.sort(key=lambda meta: (meta.issue_system_name, meta.external_id))
        return index
