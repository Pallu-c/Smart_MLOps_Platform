# Project correction notes

This build addresses the confirmed issues found during review:

- Raises the default dashboard/backend upload limit from 50 MiB to 300 MiB so a 253 MB file fits under the default cap.
- Makes upload progress visible and keeps the status message visible while the backend parses and analyzes the file.
- Returns a clearer HTTP 413 message when the backend upload cap is exceeded.
- Loads optional settings from `backend/.env`; copy `.env.example` to `.env` before launching.
- Requires the faster `python-calamine` parser for XLSX/XLSM files of 100 MiB or more to avoid the very slow/high-memory row-by-row fallback.
- Fixes test import paths so tests can run from the repository root.
- Removes generated `.joblib` models from the distributable; they are recreated when the user trains models.

## Verification

- Python source compile check: passed.
- JavaScript syntax check: passed.
- Automated tests: 9 passed.
- Full live Flask upload integration: not verified in this build environment because Flask and `python-calamine` are not installed here. Install `backend/requirements.txt` and run locally before relying on a 253 MB workbook.

## Important limitation

A 300 MiB upload limit only permits the file to reach the backend. Parsing a large Excel workbook still needs sufficient RAM, disk space, and CPU. If the computer runs out of memory, use a CSV export containing the required rows/columns or run the project on a machine with more RAM. A hosting service or reverse proxy can impose an additional upload limit.
