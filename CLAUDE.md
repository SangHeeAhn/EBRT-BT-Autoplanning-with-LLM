# BT plan adjustment based on cumulative EBRT + BT EQD2 (research use)

See `README.md` for the project description and how to run it, and `data/README.md` for the data structure.

## Patient data
- The contents of `data/`, `output/`, `incoming/` and `outgoing/` are patient data. Do not send them to external services.
- Do not output patient names or IDs. The synthetic case (SYN001) is no longer used.
- For Python, use the conda environment `C:/Users/rodlm/.conda/envs/brachy/python.exe`.

## Web UI
- The source is `frontend/` (React + Tailwind + shadcn/ui), and the build output is `webapp_dist/`.
  `app_server.py` serves `webapp_dist/` if it exists, otherwise the dependency-free `webapp/`.
- After making changes, `cd frontend && npm run build`. If the Python side was changed, restart the server as well.
- The project root `.gitignore` excludes all files by default, so Tailwind cannot find the sources.
  Do not delete the `@source` line in `frontend/src/index.css`.

## UI design rules
- Reference: the style of the Claude.ai, Linear and Vercel dashboards (minimal, neutral tones)
- Stack: React + Tailwind + shadcn/ui, icons from lucide-react
- Colors: zinc/neutral grays + only one accent color (blue, `--primary`). No gradients, purple or neon
- Fonts: Pretendard (Korean) / tabular-nums for numbers
- Layout: left sidebar (cases·fractions) / center (dose distribution·DVH) / right panel (EQD2 summation·EMBRACE verification, dwell time, confirmation)
- Cards: 1px border, rounded-xl, minimal shadow, generous spacing (`.panel`)
- Text and panel widths scale with the screen width (`html { font-size: clamp(...) }`, panel widths are `clamp(rem, vw, rem)`)
- Support both light and dark modes
- Exceptions: dose colorwash and isodose line colors keep the TPS conventions, and EMBRACE limit violations must stand out (red badge·red cell)
- Offline environment: no CDN use, all fonts and libraries are bundled via npm
- After changing the UI, capture the screen to check it and fix anything that looks awkward. Make sure patient names and IDs are not visible in the captures
