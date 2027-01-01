# Security Policy

## Scope

DestrunfAI and Sueca Arena run locally as a Rust CLI/engine, a local Python server for the web interface, and a static WebAssembly live advisor. External agents registered in `agents/registry.toml` execute as local subprocesses over the SUECA-P1 protocol.

## Reporting a Vulnerability

If you discover a security issue (such as unsafe subprocess handling, path traversal in the local web server, or memory safety issues in unsafe code or WebAssembly bridges), please do not open a public issue.

Use GitHub's private vulnerability reporting feature for this repository or contact the maintainer privately with reproduction steps and minimal impact details.
