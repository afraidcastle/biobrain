# Contributing to BioBrain

Thanks for considering a contribution. This repository is licensed under the **GNU Affero General Public License, version 3.0 or later** (`AGPL-3.0-or-later`). Documentation, research notes and blog prose are licensed under **CC BY-SA 4.0**. By contributing, you agree that your contributions are provided under the same licenses (inbound = outbound). Participation is covered by `CODE_OF_CONDUCT.md`; report vulnerabilities privately per `SECURITY.md`.

## Developer Certificate of Origin (DCO)

Every commit must be signed off under the [Developer Certificate of Origin 1.1](https://developercertificate.org/):

```text
Signed-off-by: Your Name <you@example.com>
```

Use `git commit -s` to add the sign-off automatically. The sign-off certifies that you wrote the change or otherwise have the right to submit it under the project license. Do not contribute code or data you do not have the right to license this way.

## Before opening a pull request

- Read `README.md` and the relevant `*_protocol.md` / runbook for the experiment you are touching.
- Do not modify frozen benchmark task files or recorded results; add new results alongside them and document any protocol amendment before running.
- Keep changes scoped, include CPU tests where possible (`python3.13 -m pytest` or the relevant `tests/test_*.py`), and report honest negative results rather than tuning against frozen test sets.
- Do not add secrets, credentials, private keys, or personally identifying paths/data.
- Avoid vendoring third-party code. If a dependency is added, note its license in `THIRD_PARTY.md`.

## Research-integrity norms

- Frozen evaluation suites are never edited after the fact.
- Claims require matched controls and the pre-registered statistics convention (paired cluster/CI + exact McNemar after Holm where applicable).
- Report synthetic/exploratory results as such, and do not present a single-seed exploratory run as a generalisation claim.
- Do not train on or leak held-out evaluation books/task files; keep leakage audits current.

## Reporting issues

Open a GitHub issue using the issue templates with a minimal reproduction, the expected versus observed result, and the commit hash. Follow `CODE_OF_CONDUCT.md` in all interactions. For security reports, do not open a public issue containing exploit details; use `SECURITY.md` (GitHub private vulnerability reporting or private contact with the maintainer).
