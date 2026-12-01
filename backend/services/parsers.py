"""Best-effort readers for common structured data and document formats.

Text documents are only converted to a table when a reliable table can be extracted.
"""
from pathlib import Path
import csv, json, re, xml.etree.ElementTree as ET
import pandas as pd

SUPPORTED_EXTENSIONS = {
    '.csv', '.tsv', '.txt', '.xlsx', '.xls', '.xlsm', '.xlsb', '.ods',
    '.json', '.jsonl', '.ndjson', '.parquet', '.feather', '.html', '.htm',
    '.xml', '.pdf', '.docx'
}

def _json_table(path):
    ext = Path(path).suffix.lower()
    if ext in {'.jsonl', '.ndjson'}:
        return pd.read_json(path, lines=True)
    with open(path, 'r', encoding='utf-8-sig') as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return pd.json_normalize(obj) if obj and isinstance(obj[0], dict) else pd.DataFrame({'value': obj})
    if isinstance(obj, dict):
        # Common API/export shapes: {data:[...]} or {records:[...]}.
        for key in ('data', 'records', 'results', 'items', 'rows'):
            v = obj.get(key)
            if isinstance(v, list) and (not v or isinstance(v[0], dict)):
                return pd.json_normalize(v)
        try:
            return pd.json_normalize(obj)
        except Exception:
            return pd.DataFrame(obj)
    return pd.DataFrame({'value': [obj]})

def _xml_table(path):
    root = ET.parse(path).getroot()
    rows = []
    for node in list(root):
        record = {child.tag.split('}')[-1]: (child.text or '').strip() for child in list(node)}
        if record:
            rows.append(record)
    if rows:
        return pd.DataFrame(rows)
    raise ValueError('XML has no repeated record elements that can be converted into rows.')

def load_table(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == '.csv':
        # First try a normal rectangular table. If rows have different lengths,
        # treat the file as a headerless transaction/basket list (common market-basket format).
        try:
            with open(path, 'r', encoding='utf-8-sig', newline='') as fh:
                sample = fh.read(8192); fh.seek(0)
                try: dialect = csv.Sniffer().sniff(sample, delimiters=',;\t|')
                except csv.Error: dialect = csv.excel
                rows = [row for row in csv.reader(fh, dialect) if any(str(x).strip() for x in row)]
            widths = {len(row) for row in rows}
            if len(widths) > 1:
                width = max(widths)
                data = [[str(x).strip() or None for x in row] + [None] * (width-len(row)) for row in rows]
                frame = pd.DataFrame(data, columns=[f'item_{i+1}' for i in range(width)])
                frame.attrs['data_mode'] = 'market_basket'
                frame.attrs['transaction_count'] = len(rows)
                return frame
        except UnicodeDecodeError:
            pass
        try:
            frame = pd.read_csv(path, low_memory=False, encoding='utf-8-sig')
        except UnicodeDecodeError:
            frame = pd.read_csv(path, low_memory=False, encoding='latin-1')
        # Some classic basket datasets are padded to a fixed width, so every CSV row
        # has the same number of cells and the ragged-row detector above cannot fire.
        # Detect that shape conservatively: many mostly-text columns, many empty slots,
        # variable basket sizes, and column names that look like products rather than schema.
        if len(frame.columns) >= 5 and len(frame) >= 20:
            missing_rate = float(frame.isna().to_numpy().mean())
            observed_cells = [v for v in frame.to_numpy().ravel().tolist() if pd.notna(v) and str(v).strip()]
            numeric_cells = sum(isinstance(v, (int, float)) or (isinstance(v, str) and bool(re.fullmatch(r'[-+]?\d+(?:\.\d+)?', v.strip()))) for v in observed_cells)
            text_share = 1.0 - numeric_cells / max(1, len(observed_cells))
            row_sizes = frame.notna().sum(axis=1)
            schema_words = {'id','index','target','label','class','outcome','date','time','name','age','price','quantity','category','customer_id','transaction_id'}
            normalized_headers = [str(c).strip().casefold().replace(' ', '_') for c in frame.columns]
            product_like_headers = sum(h not in schema_words and not h.startswith('unnamed:') and not h.startswith('item_') for h in normalized_headers)
            varied_baskets = row_sizes.nunique() >= 3 and float(row_sizes.std()) >= 0.5
            if missing_rate >= 0.15 and text_share >= 0.8 and varied_baskets and product_like_headers / len(frame.columns) >= 0.7:
                frame.attrs['data_mode'] = 'market_basket'
                frame.attrs['transaction_count'] = int(len(frame) + 1)  # first transaction was parsed as headers
                # Restore the first transaction currently held in the CSV header.
                first_basket = [str(c).strip() for c in frame.columns if str(c).strip() and not str(c).lower().startswith('unnamed:')]
                width = len(frame.columns)
                rows = [first_basket + [None] * max(0, width-len(first_basket))]
                for _, row in frame.iterrows():
                    rows.append([None if pd.isna(v) or not str(v).strip() else str(v).strip() for v in row.tolist()])
                frame = pd.DataFrame(rows, columns=[f'item_{i+1}' for i in range(width)])
                frame.attrs['data_mode'] = 'market_basket'
                frame.attrs['transaction_count'] = int(len(frame))
        return frame
    if ext == '.tsv': return pd.read_csv(path, sep='\t', low_memory=False, encoding='utf-8-sig')
    if ext == '.txt':
        try: return pd.read_csv(path, sep=None, engine='python', encoding='utf-8-sig')
        except Exception as e: raise ValueError(f'Text file could not be parsed as a delimited table: {e}') from e
    if ext in {'.xlsx', '.xlsm'}:
        # Calamine (Rust-backed) is substantially faster on very large XLSX files.
        # Keep a read-only OpenPyXL fallback for environments where it is unavailable.
        try:
            import python_calamine  # noqa: F401
            book = pd.ExcelFile(path, engine='calamine')
            try:
                for sheet in book.sheet_names:
                    frame = pd.read_excel(book, sheet_name=sheet, engine='calamine')
                    if not frame.empty and len(frame.columns):
                        frame.attrs['source_sheet'] = sheet
                        frame.attrs['available_sheets'] = list(book.sheet_names)
                        return frame
                raise ValueError('The workbook contains no non-empty worksheets.')
            finally:
                book.close()
        except ImportError as exc:
            # Large XLSX workbooks are expensive to parse with the Python row-by-row
            # fallback. Require the faster Rust-backed engine for files >=100 MiB.
            if path.stat().st_size >= 100 * 1024 * 1024:
                raise ValueError(
                    "This Excel workbook is at least 100 MiB. Install the fast Excel parser "
                    "with `pip install -r backend/requirements.txt` (includes python-calamine), "
                    "then restart the backend and upload again."
                ) from exc
        except Exception as exc:
            raise ValueError(f'Could not read this Excel workbook with the fast parser: {exc}') from exc
        try:
            from openpyxl import load_workbook
            book = load_workbook(path, read_only=True, data_only=True)
            try:
                for sheet in book.sheetnames:
                    ws = book[sheet]
                    iterator = ws.iter_rows(values_only=True)
                    header = None
                    records = []
                    for row in iterator:
                        if header is None:
                            if row and any(v is not None and str(v).strip() for v in row):
                                header = [str(v).strip() if v is not None and str(v).strip() else f'column_{i+1}' for i,v in enumerate(row)]
                            continue
                        vals = list(row[:len(header)])
                        if len(vals) < len(header): vals.extend([None] * (len(header)-len(vals)))
                        if any(v is not None for v in vals): records.append(vals)
                    if header and records:
                        frame = pd.DataFrame.from_records(records, columns=header)
                        frame.attrs['source_sheet'] = sheet
                        frame.attrs['available_sheets'] = list(book.sheetnames)
                        return frame
                raise ValueError('The workbook contains no non-empty worksheets.')
            finally:
                book.close()
        except ImportError as exc:
            raise ValueError(f'Reading {ext} files requires openpyxl. Install backend/requirements.txt. Details: {exc}') from exc
        except Exception as exc:
            if isinstance(exc, ValueError): raise
            raise ValueError(f'Could not read this Excel workbook: {exc}. Check that the file is not corrupted or password-protected.') from exc
    if ext in {'.xls', '.xlsb', '.ods'}:
        # Pick the first non-empty sheet instead of failing on a blank first sheet.
        try:
            book = pd.ExcelFile(path)
            last_error = None
            for sheet in book.sheet_names:
                try:
                    frame = pd.read_excel(book, sheet_name=sheet)
                    if not frame.empty and len(frame.columns):
                        frame.attrs['source_sheet'] = sheet
                        frame.attrs['available_sheets'] = list(book.sheet_names)
                        return frame
                except Exception as exc:
                    last_error = exc
            if last_error:
                raise ValueError(f'No readable, non-empty worksheet was found. Last parser error: {last_error}')
            raise ValueError('The workbook contains no non-empty worksheets.')
        except ImportError as exc:
            raise ValueError(f'Reading {ext} files requires an Excel parser dependency. Install backend/requirements.txt. Details: {exc}') from exc
        except Exception as exc:
            if isinstance(exc, ValueError): raise
            raise ValueError(f'Could not read this Excel workbook: {exc}. Check that the file is not corrupted or password-protected.') from exc
    if ext in {'.json', '.jsonl', '.ndjson'}: return _json_table(path)
    if ext == '.parquet': return pd.read_parquet(path)
    if ext == '.feather': return pd.read_feather(path)
    if ext in {'.html', '.htm'}:
        tables = pd.read_html(path)
        if not tables: raise ValueError('No HTML tables were found in this file.')
        return max(tables, key=lambda x: x.shape[0] * x.shape[1])
    if ext == '.xml': return _xml_table(path)
    if ext == '.docx':
        from docx import Document
        doc = Document(str(path))
        tables = []
        for table in doc.tables:
            all_rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            if len(all_rows) >= 2 and len(all_rows[0]) >= 1:
                width = len(all_rows[0])
                headers = [c or f'column_{i+1}' for i, c in enumerate(all_rows[0])]
                body = [r[:width] + [''] * max(0, width-len(r)) for r in all_rows[1:]]
                tables.append(pd.DataFrame(body, columns=headers))
        if tables: return max(tables, key=lambda x: x.shape[0] * x.shape[1])
        raise ValueError('Word document has no extractable table. Add a Word table or upload CSV/Excel for ML training.')
    if ext == '.pdf':
        from pypdf import PdfReader
        text = '\n'.join((page.extract_text() or '') for page in PdfReader(str(path)).pages)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        # Prefer clearly separated text columns, then try common comma/semicolon tables.
        rows = [re.split(r'\s{2,}|\t+', line) for line in lines]
        rows = [r for r in rows if len(r) >= 2]
        if len(rows) >= 3:
            width = max(map(len, rows)); rows = [r + [''] * (width-len(r)) for r in rows]
            return pd.DataFrame(rows[1:], columns=[c or f'column_{i+1}' for i,c in enumerate(rows[0])])
        raise ValueError('PDF text did not contain a reliably extractable table. Scanned PDFs/images and free-form prose need OCR or manual conversion; CSV/Excel is recommended for ML training.')
    raise ValueError(f'Unsupported file type: {ext or "no extension"}. Supported: {", ".join(sorted(SUPPORTED_EXTENSIONS))}.')
