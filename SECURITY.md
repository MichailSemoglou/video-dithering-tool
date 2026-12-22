# Security policy

## Supported versions

Security fixes are provided for the latest released version.

| Version | Supported |
| ------- | --------- |
| 1.2.x   | Yes       |
| < 1.2   | No        |

## Reporting a vulnerability

Do not open a public issue for a security problem. Report it privately through the repository’s Security tab by opening a draft security advisory:

https://github.com/MichailSemoglou/video-dithering-tool/security/advisories/new

Include:

- The package version from `python -m pip show video-dithering-tool`.
- Your Python version, operating system, and FFmpeg version when MP4 export is involved.
- A minimal reproducer, such as a command or short script, and the observed output.
- Relevant logs or error messages with secrets removed.

Reports receive an acknowledgement and an initial assessment. Fixes and disclosure are coordinated with the reporter once a fix is available. Do not include real credentials, private video content, or personal data in a report.
