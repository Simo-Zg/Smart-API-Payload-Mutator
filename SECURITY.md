# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

Please report security vulnerabilities via GitHub Security Advisories or email the maintainers directly.

**Do not** create public issues for security vulnerabilities.

We will:
1. Acknowledge receipt within 48 hours
2. Provide an estimated timeline for a fix
3. Coordinate disclosure timeline with the reporter

## Security Features

- **Loopback-only targets by default**: All HTTP targets restricted to `127.0.0.1`/`localhost` unless explicitly authorized
- **Explicit remote authorization**: `--allow-authorized-remote-target` flag required for non-loopback targets with clear warning
- **No secrets in logs**: Payloads, tokens, and sensitive response bodies are never logged
- **Audit log sanitization**: Exported results exclude secrets, session tokens, and full sensitive response bodies
- **No remote code execution**: Mutations are applied locally; only HTTP requests are sent to the lab

## Scope

This project is designed for **authorized testing only** against the local Coraza/Juice Shop lab. Using these techniques against production systems without explicit written authorization is illegal and unethical.

## Safe Usage

```powershell
# Default: loopback only (safe)
python -m smart_api_mutator.train --target local-http ...

# Explicit authorization required for remote targets
python -m smart_api_mutator.train --target local-http --base-url http://192.168.1.100:8080 --allow-authorized-remote-target
```