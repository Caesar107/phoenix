CURRENT CONTRACT (2026-11-24)
=============================

The directory name ``joint26`` is historical.  The active protocol is:

  protocol:       rokae-tea-snack16-v1
  state/action:   16 = [left arm 7, left closure 1,
                         right arm 7, right closure 1]
  action shape:   (50, 16)
  prompt:         Pour tea into the cup.
  policy port:    8001 through a local SSH tunnel
  camera views:   waist, left wrist, right wrist; RGB; no 180-degree rotation

The machine-specific topics and timing thresholds are in site.json.  The
wire/model contract is in contract.json.  For the operational procedure and
known camera/USB faults, read ../CAMERA_RUNBOOK.md.

Do not use the old 26-D fixture at ../assets/joint26_real_observation.npz as a
current fixture.  Do not run real motion until the camera fail-stop and action
timing blockers listed in ../CAMERA_RUNBOOK.md have been resolved.
