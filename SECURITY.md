# Security Policy

## Supported versions

We support the latest minor version with security patches. Older
versions may receive critical patches at the maintainer's discretion.

| Version | Supported          |
|---------|--------------------|
| 0.6.x   | :white_check_mark: |
| 0.5.x   | :white_check_mark: |
| 0.4.x   | :x:                |
| < 0.4   | :x:                |

## Reporting a vulnerability

Please DO NOT open public issues for security vulnerabilities. Instead,
report them privately:

- Email: 280b9f9b@mail.com
- Or use GitHub Security Advisories: https://github.com/CJRodriguez1919/Neurex/security/advisories/new

We aim to respond within 7 days. If you have a fix in hand, that's
welcome but not required.

## Out of scope

Neurex is research software. The following are out of scope for security
disclosures:

- Issues that require local code execution to exploit (this is true of
  any Python library; if you can run our code you can run any code)
- Issues in third-party dependencies (report those upstream)
- Theoretical risks without a practical exploit

## Specifically in scope

- Code paths that could be triggered by an untrusted EEG file
  (`ReplayBoard.load`)
- Pickle/joblib deserialization of model files (be cautious about
  loading models from untrusted sources)
- Path traversal in the calibration session save/load paths
