# Security policy

## Supported versions

Only the latest release receives security fixes.

## Reporting

Please use GitHub private vulnerability reporting for
`AffanShaikhsurab/binaryllm-pytorch`. Do not disclose credentials, private
datasets, model outputs containing personal data, or exploit details in a public
issue.

## Scope

Relevant issues include unsafe artifact path handling, manifest bypass,
arbitrary code execution, malicious model files, credential exposure, and
cost-control bypass. Hugging Face loading is local-only and disables remote
code, but model files are still untrusted inputs. Use isolated environments and
verify pinned revisions and licenses.
