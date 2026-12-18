# ViTelex-SLM — DESIGN.md (Swiss Editorial Monograph)

Design system for the offline Vietnamese text restoration workbench (`demo/index.html`).

## Aesthetic Direction
- **Swiss Research Editorial** (inspired by Distill.pub & academic proofreading monographs): warm alabaster paper (`#FAF8F4`), deep archival ink (`#141413`), zero decorative cards, zero drop shadows — hierarchy comes strictly from typography, whitespace, and `1px`/`2px` hairline rules.
- **Radical restraint:** Only essential controls stay visible above the fold (`Casual`/`Formal`, `Thử ngẫu nhiên`, manuscript input + inline redline output, and 3 margin telemetry items). Model switching, category filtering, and Stage 2 override sit quietly inside a collapsible `<details>` disclosure in the margin.

## Palette

| Token | Hex | Role |
| :--- | :--- | :--- |
| `--paper` | `#FAF8F4` | Page & reading surface |
| `--paper-alt` | `#F3F0E9` | Subtle hover tint & form select surface |
| `--ink` | `#141413` | Primary prose, headings, primary 2px rule |
| `--ink-muted` | `#57534E` | Secondary labels, metadata, inactive controls |
| `--rule` | `#D6D3CD` | Structural `1px` vertical & horizontal rules |
| `--del-ink` / `--del-bg` | `#991B1B` / `#FDECEB` | Editorial crimson strikethrough (removed typo) |
| `--ins-ink` / `--ins-bg` | `#166534` / `#E6F4EA` | Editorial forest green insertion (restored form) |
| `--slow-ink` | `#9A3412` | Slow Path Stage 2 escalation indicator |

## Typography
- **Editorial Serif (`Lora`):** Page title (`24px`, 600) and proofread manuscript (`22px`, line-height `1.82`, measure `≤ 66ch`) — optical Vietnamese stacked diacritics.
- **UI Sans (`Be Vietnam Pro`):** Input prose (`16px`), controls, margin copy (`13.5px`).
- **Telemetry Mono (`JetBrains Mono`):** Latency (`ms`), confidence (`%`), and `gốc → sửa` margin pairs only, with `font-variant-numeric: tabular-nums`.

## Motion & Browser Surface Polish
- Custom `::selection` tint, archival crimson `caret-color`, visible `2px` ink focus outlines, and explicit `-webkit-appearance: none` custom select chevrons.
- Single authored motion: gentle `1.5px` blur soften while Slow Path computes, snapping cleanly to sharp ink when resolved; tactile `scale(0.98)` press on buttons; honors `prefers-reduced-motion: reduce`.
