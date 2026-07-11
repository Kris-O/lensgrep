# Changelog

All notable changes to lensgrep are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-07-11

### Added
- **`lensgrep refine <person>`** — clean up a person's tag by removing faces
  that don't actually look like them (age-bleed where one name spans child and
  adult, or foreign faces that got clustered/tagged in by mistake). It picks the
  highest-quality tagged face as an anchor, measures every tagged face's ArcFace
  cosine similarity to it, and untags those below `--threshold` (default `0.55`).
  Untagged faces return to the unassigned pool — they are never deleted.
- Safety-by-default, matching `dupes`: with no `--apply` it prints a similarity
  histogram and a keep/drop count and writes nothing. Only `--apply` mutates.

### Internal
- New pure `core.refine.plan_refine` planner (no DB/IO, 100% test coverage) plus
  `Database.faces_for_person` / `Database.untag_faces` accessors.
- Test hardening: `core/search.py` (FAISS `FaceIndex`) 0 → 100% and
  `exporters/files.py` 0 → 85% coverage; suite grew 35 → 54 tests, ruff clean.
- Verified end-to-end against a real InsightFace `buffalo_l` scan on current
  `onnxruntime` (dry-run and `--apply`).

## [0.1.2] — 2026-06-12

### Changed
- Token-less PyPI releases via OIDC trusted publishing (no API tokens stored
  anywhere). Future releases trigger automatically on `v*` tag push.
- Added a documented release procedure in the README and this CHANGELOG.

This is a process-only release — no functional changes vs `0.1.1`.

## [0.1.1] — 2026-06-12

### Fixed
- **`smart_crop` no longer pads outside the source image.** v0.1.0 used
  `cv2.BORDER_REPLICATE`; for close-ups and faces near the image edge this
  stretched the last column/row of pixels across 30–40% of the output,
  producing visible bands (sky-blue stripes, black voids, or whatever the
  edge pixel happened to be). The fix caps the requested side to the smaller
  image dimension and shifts the square inward when it would overflow.
- Three new regression tests, including a column-uniformity check that
  detects future replication regressions.

### Why it matters
The artifacts looked like real image content to downstream LoRA training,
teaching the model to associate the subject with stretched garbage edges.
Anyone who ran `lensgrep lora` on v0.1.0 should re-run on v0.1.1.

## [0.1.0] — 2026-06-12

### Added
- Initial MVP. Local CLI tool to find people across thousands of photos,
  remove duplicates, and build Flux/SDXL LoRA training datasets — all
  offline, all private, no cloud.
- Commands: `scan`, `people`, `name`, `find`, `export`, `lora`, `dupes`,
  `recluster`, `stats`.
- SQLite storage, InsightFace `buffalo_l` for ArcFace embeddings, FAISS for
  vector search, DBSCAN for face clustering, perceptual hash + SHA-256 for
  duplicate detection.

### Quality bar
Hardened through 5 rounds of OpenAI Codex review before publish — 17 issues
found and fixed (4 P1 data-loss risks, 11 P2 correctness, 2 P3 edge cases),
each with a regression test. 33/33 tests green, ruff clean, CI on
Ubuntu/Windows/macOS × Python 3.10/3.11/3.12.

[0.2.0]: https://github.com/Kris-O/lensgrep/releases/tag/v0.2.0
[0.1.2]: https://github.com/Kris-O/lensgrep/releases/tag/v0.1.2
[0.1.1]: https://github.com/Kris-O/lensgrep/releases/tag/v0.1.1
[0.1.0]: https://github.com/Kris-O/lensgrep/releases/tag/v0.1.0
