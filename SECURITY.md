# Security policy

## Supported versions

Only the latest minor release receives fixes.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's
[private vulnerability reporting](https://github.com/kishordgupta/outlierjs/security/advisories/new)
instead. You should get a reply within 7 days.

outlierjs runs no network or file-system code and has a single runtime
dependency (`ml-matrix`), so the most likely issues are denial of service from
crafted input (for example very large or degenerate matrices). Reports of those are welcome.
