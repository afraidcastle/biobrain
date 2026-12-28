# Security Policy

## Project status and supported versions

BioBrain is an independent research repository, not a hosted production service.
Security fixes are made on the current `main` branch; there are no long-term
support branches. The latest commit on `main` is the supported version.

This policy covers the repository's code, tests, documentation site, training and
evaluation tooling, and released bundle/run scripts. It does **not** cover
third-party dependencies, model checkpoints or corpora you obtain from elsewhere,
or the behavior of external hosting providers; report those to their maintainers.

## Reporting a vulnerability

**Please do not open a public issue containing exploit details, credentials, or
private data.**

Report privately through GitHub's vulnerability reporting for this repository
(the **Security → Advisories → Report a vulnerability** flow at
<https://github.com/afraidcastle/biobrain/security/advisories/new>), or contact
the maintainer **@afraidcastle** privately through GitHub. If GitHub private
reporting is unavailable to you, open a minimal public issue asking for a private
contact channel without disclosing the vulnerability details.

Please include, when possible:

- the affected commit hash or file path;
- a minimal reproduction or proof of concept (sanitized);
- the expected versus observed behavior and the security impact;
- the environment (OS, Python/torch versions, whether a GPU/rental is involved);
- any suggested mitigation.

Never include real API keys, SSH keys, tokens, passwords, personal data, private
dataset contents, or frozen evaluation task text in a report.

## What to expect

This is a volunteer research project: reports are reviewed on a best-effort basis,
with an initial acknowledgment when possible. Confirmed issues will be fixed on
`main` and credited in the fix commit or advisory unless you prefer otherwise.
There is no bug bounty program.

## Scope examples

In scope:

- Arbitrary code execution or unsafe deserialization in checkpoint/bundle loading
  or run scripts.
- Secret leakage or credential exposure in the repository, documentation, logs, or
  release artifacts.
- Scripts that silently read, transmit, or modify files outside their stated
  scope.
- Web vulnerabilities in the static documentation site (`docs/`) such as script
  injection or malicious external links.
- Dependency or data-pipeline issues introduced by code in this repository.

Out of scope or handled elsewhere:

- Model quality, accuracy, hallucinations, or benchmark disagreements — use the
  issue tracker or a research discussion instead.
- Vulnerabilities in PyTorch, NumPy, `tokenizers`, `transformers`, Git, or the
  hosting provider — report upstream.
- Physical/GPU safety or rental-provider account issues.
- Social engineering or requests for credentials.

## Safe-harbor note

We support good-faith security research that follows this policy, avoids privacy
violations and service disruption, and gives the maintainer a reasonable chance
to fix the issue before public disclosure. Do not test against systems or data
you do not own or have permission to use.

## Handling untrusted artifacts

Model checkpoints, pickled objects, tokenized corpora, and rental bundles can
contain executable code or private research assets when obtained from untrusted
sources. Prefer loading only artifacts you built or verified against a published
SHA-256 manifest, inspect scripts before running them, and avoid unpickling
untrusted checkpoints in privileged environments.
