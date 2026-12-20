
## Poses coverage
- 324 of 328 mistake-labeled recordings have a pose file.
- Missing: 9025-c12a, 9026-b08a (no pose file in the release), and
  9024-b08b (02-23) and 9024-c09b (02-03).
- Participant 9024 assembled b08b and c09b twice (Feb 3 and Feb 23).
  Mistake labels and poses cover *different* sessions of the same toy
  (confirmed by length: c09b labels end at frame 15,355, the other
  c09b session's poses end at 8,798). Recordings must be matched by
  full name including timestamp, never by toy ID alone.
- Pose tracking (9011-b06b): confidence < 0.5 only 0.3-0.5% of the time,
  but in those frames the wrist "moves" 50-68 mm/frame vs 2-3 mm normally
  (physically impossible), so low-confidence frames must be masked.
