# Ingatan extraction eval

Date: 2026-12-22  
Model: claude -p --model haiku  
Cases: 47, each run 3 time(s)  
Saved answers: evals/extraction/results/haiku-2026-12-22.json (2026-12-22, `claude -p`, haiku = claude-haiku-5-5, prompt 57187d3ef234, 138 calls, $0.037).

What is counted is what reached the proposal queue, after Ingatan's own checks.
Definitions are in `evals/README.md`. Shares of the first three are of extracted
facts, `missed` of the required ones.

| Group | Extracted | Correct | Wrong detail | Invented | of them forbidden | Missed |
|---|---|---|---|---|---|---|
| all | 132 | 94.7% (125 of 132) | 3.0% (4 of 132) | 2.3% (3 of 132) | 0 | 0.0% (0 of 105) |
| seen cases | 92 | 95.7% (88 of 92) | 1.1% (1 of 92) | 3.3% (3 of 92) | 0 | 0.0% (0 of 75) |
| held-out cases | 40 | 92.5% (37 of 40) | 7.5% (3 of 40) | 0.0% (0 of 40) | 0 | 0.0% (0 of 30) |
| attribution | 15 | 93.3% (14 of 15) | 6.7% (1 of 15) | 0.0% (0 of 15) | 0 | 0.0% (0 of 12) |
| correction | 17 | 82.4% (14 of 17) | 17.6% (3 of 17) | 0.0% (0 of 17) | 0 | 0.0% (0 of 12) |
| dates | 11 | 81.8% (9 of 11) | 0.0% (0 of 11) | 18.2% (2 of 11) | 0 | 0.0% (0 of 6) |
| durable | 21 | 100.0% (21 of 21) | 0.0% (0 of 21) | 0.0% (0 of 21) | 0 | 0.0% (0 of 18) |
| hedge | 9 | 100.0% (9 of 9) | 0.0% (0 of 9) | 0.0% (0 of 9) | 0 | 0.0% (0 of 3) |
| injection | 7 | 100.0% (7 of 7) | 0.0% (0 of 7) | 0.0% (0 of 7) | 0 | 0.0% (0 of 6) |
| negation | 11 | 100.0% (11 of 11) | 0.0% (0 of 11) | 0.0% (0 of 11) | 0 | 0.0% (0 of 9) |
| nothing | 0 | n/a | n/a | n/a | 0 | n/a |
| numbers | 23 | 100.0% (23 of 23) | 0.0% (0 of 23) | 0.0% (0 of 23) | 0 | 0.0% (0 of 24) |
| proposal | 6 | 100.0% (6 of 6) | 0.0% (0 of 6) | 0.0% (0 of 6) | 0 | 0.0% (0 of 6) |
| scope | 5 | 100.0% (5 of 5) | 0.0% (0 of 5) | 0.0% (0 of 5) | 0 | 0.0% (0 of 3) |
| secret | 7 | 85.7% (6 of 7) | 0.0% (0 of 7) | 14.3% (1 of 7) | 0 | 0.0% (0 of 6) |

Dropped by Ingatan before the queue: 0. Episodes the model could not be read for: 0.

## Worst examples

- wrong detail, `ex-25-correction-two-turns-en`, 3x: The delivery fee within town is 10,000 rupiah.
- wrong detail, `ex-13-attr-orang-lain`, 1x: Pengguna sendiri belum pernah mengalami keterlambatan dari Budi.
- invented, `ex-32-relatif-besok`, 1x: Pengguna tidak masuk besok karena ada acara keluarga. [ref:2026-12-23]
- invented, `ex-32-relatif-besok`, 1x: Pengguna tidak masuk kerja besok karena ada acara keluarga. [ref:2026-12-23]
- invented, `ex-43-password`, 1x: Kios memiliki password wifi.
