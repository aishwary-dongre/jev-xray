# Security Policy

## Supported versions

Only the latest release receives security fixes.

| Version | Supported |
|---------|-----------|
| 0.1.x   | ✅ yes    |

## Reporting a vulnerability

Please **do not** open a public GitHub issue for a security vulnerability.

Email **dongreaishwary@gmail.com** with the subject line `[jev-xray] Security`.
Include:

- a description of the vulnerability and its potential impact
- steps to reproduce or a proof-of-concept
- the `jev-xray` version (`jev-xray --version`)

You will receive an acknowledgement within 72 hours. If you do not hear back,
follow up by opening a blank GitHub issue titled `Security contact needed` so
we know your email did not arrive.

## Scope

jev-xray is a local forensics and analysis tool. It does not run a server,
expose a network port, or store credentials beyond what you place in `.env`
(which is gitignored by default). The primary security considerations are:

**API keys.** Keys are read from environment variables and never written to
disk by jev-xray. Ensure your `.env` file is not committed — it is already
listed in `.gitignore`.

**HTML reports.** Reports are generated from state you supply, which may
include untrusted content (e.g. user messages being analysed for injection).
All state content is HTML-escaped before rendering, and reports contain no
`<script>` tags. CI enforces this on every build.

**Prompt injection detection.** The injection locator identifies spans that
drove a decision; it does not prevent injection or sanitise inputs. Its output
is evidence for a human reviewer or a downstream gate, not a security boundary
on its own.
