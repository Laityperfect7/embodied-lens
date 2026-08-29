# Security Policy

## Supported versions

EmbodiedLens is pre-1.0. Security fixes are applied to the latest minor release.

| Version | Supported |
| --- | --- |
| Latest 0.x | Yes |
| Older 0.x | No |

## Reporting a vulnerability

Do not open a public issue for a vulnerability that could expose camera streams, execute code through crafted media, bypass health rejection, or compromise a robot integration.

Use GitHub's **Report a vulnerability** flow under the repository Security tab. Include the affected version, impact, reproduction, and any suggested mitigation. Remove real credentials, private stream URLs, and identifying camera frames.

The project aims to acknowledge a complete report within seven days and provide a triage decision within fourteen days. Timelines can vary for hardware-specific issues.

## Deployment guidance

- Treat RTSP and video files as untrusted input.
- Restrict network cameras to an isolated network segment.
- Pin and audit optional decoder backends.
- Keep credentials out of source configuration and diagnostic output.
- Run model inference and camera decoding with the least privilege available.
- Use independent robot-side motion limits and emergency stops.

EmbodiedLens health checks are operational diagnostics. They are not a security boundary or functional-safety mechanism.

