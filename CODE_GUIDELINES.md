## Code guidelines

- Separate computation from I/O. Functions in `court_detection.py` take data in, return data out — no file reads/writes inside them. Reading the video and saving debug images is the runner script's job (`run_spike.py`).
- One function, one pipeline stage. Don't fold sampling + saving + averaging into a single function.
- No premature scaffolding: no classes, no config files, no CLI args, no test suite yet. Flat scripts until the approach is actually proven to work.
- Every pipeline stage's output should be inspectable on disk, organized in its own subfolder under `out/` (e.g. `out/background/`), not dumped flat.
- Never use the ball CSV or on-screen scorecard from the dataset, even for prototyping. The real pipeline must work on generic video where neither exists.
- Prefer classical CV/geometry over trained models — avoids needing labeled data and extra dependencies (e.g. no `torch` unless a step genuinely requires it).
- Build one small increment at a time, run it, look at the actual output before writing the next piece.
