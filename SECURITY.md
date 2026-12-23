# Running the research demo

Keep the application on loopback. Anyone with access can read documents,
inspect decision logs (including queries), run benchmarks and trigger any
configured paid providers. `CORPUS_READ_ONLY=1` only restricts corpus writes.
Rate limits are per worker. Use a disposable database for integration tests.
Keep provider keys out of images, logs and Git. Use only trusted checkpoints,
model directories, replay files and snapshots.

The release review on 2026-12-23 upgraded filelock and setuptools. `uv audit
--locked` still reported four advisories for orjson 3.13.0 and one for Pillow
13.0.0 with no published fixes. The app does not directly invoke orjson or
Pillow ImageMath; optional dependency paths have not been established safe
for untrusted input. Recheck before deployment and update as fixes ship.

Report suspected security problems privately to the maintainer. Do not
include credentials, private traces or dataset excerpts in public issues.
