# Talk sources — AMP Challenge panel, NeurIPS 2026 (Sydney)

Slides and speaker notes for the AMP Challenge 2027 panel talk.
Slot: **18 minutes = 15 presentation + 3 questions**, Sat 12 Dec 2026, room C4.3.

| File | What it is |
| --- | --- |
| `amp-challenge-talk.tex` | Main document. Compile this for the deck. |
| `preamble.tex` | Theme, colours, macros, and the type rules the deck is held to. |
| `body-main.tex` | The 13 numbered slides. |
| `speaker-notes.tex` | Standalone script: timings, slide-by-slide, Q&A, numbers. Compile on its own. |
| `body-backup.tex` | Backup frames for Q&A. Maintained in the Overleaf project; see below. |

```bash
latexmk -xelatex amp-challenge-talk.tex   # the deck
latexmk -pdf speaker-notes.tex            # the script
```

XeLaTeX or LuaLaTeX give the best metropolis fonts; pdfLaTeX also compiles.

## What the panel asked for, and where it is

The organisers asked every team to cover five things. Each has its own slide:

| Requirement | Slide |
| --- | --- |
| Generative model | 5 — The generative model |
| Generation and selection of the 50,000 | 6 — How the 50,000 were made |
| Top-100 selection and ranking | 8 — Choosing and ranking the top 100 |
| Training data, external databases, filters, manual intervention | 9 — Data, and what we refused |
| Team objectives and target category | 2 — What we were aiming at |

## Type rules

The deck is `12pt` and nothing in `body-main.tex` shrinks text below
`\normalsize` except the grey source line at the foot of a frame (`\srcnote`).
If a frame does not fit at `\normalsize`, the frame has too much on it. The
backup frames are the one exception: they were written against a `10pt` base,
so each carries beamer's `[shrink]` option and scales itself down to fit.

## Overleaf

The editable copy lives in Overleaf. `body-backup.tex` is **not** committed
here; to build the deck with its backup frames, copy that file out of the
Overleaf project into this directory. Without it the deck still compiles —
the driver guards the `\input` — and you get the 13 numbered slides only.
