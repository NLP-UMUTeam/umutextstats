"""Parse UTF-8 multipart input without opening user-supplied paths."""
import csv
import json
from io import StringIO
from pathlib import PurePosixPath

from fastapi import HTTPException, UploadFile

MAX_BYTES = 5 * 1024 * 1024
FORMATS = ["txt", "csv", "jsonl"]


def invalid(where, reason):
    raise HTTPException(422, f"{where}: {reason}")


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def finite_number(token):
    number = float(token)
    if not -float("inf") < number < float("inf"):
        raise ValueError("Non-finite number")
    return number


def records(content, fmt, filename, mode, separator, text_key):
    if fmt == "txt":
        lines = content.splitlines() if mode == "line" else [content]
        for number, line in enumerate(lines, 1):
            if line.strip():
                yield number, {text_key: line}
    elif fmt == "csv":
        reader = csv.reader(StringIO(content, newline=""), delimiter=separator, strict=True)
        try:
            header = next(reader, [])
            if not header or any(not h.strip() for h in header) or len(set(header)) != len(header):
                invalid(filename, "Empty or duplicate CSV headers")
            if text_key not in header:
                invalid(filename, f"Missing CSV column {text_key}")
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    invalid(filename, f"Wrong column count at line {reader.line_num}")
                yield reader.line_num, dict(zip(header, row))
        except csv.Error:
            invalid(filename, f"Invalid CSV at line {reader.line_num}")
    else:
        for number, line in enumerate(StringIO(content, newline=None), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line, object_pairs_hook=unique_object,
                                 parse_constant=finite_number, parse_float=finite_number)
                json.dumps(obj, ensure_ascii=False).encode("utf-8")
            except (ValueError, RecursionError):
                invalid(filename, f"Invalid JSON at line {number}")
            if not isinstance(obj, dict):
                invalid(filename, f"Expected an object at line {number}")
            yield number, obj


def read_files(files: list[UploadFile], *, txt_mode, text_key, id_key, separator, limit):
    if not text_key.strip() or text_key == id_key or "metadata" in (text_key, id_key):
        invalid("Columns", "Use distinct text and ID keys. The metadata key is reserved")
    if separator in ("tab", r"\t"):
        separator = "\t"
    if separator not in (",", ";", "\t", "|"):
        invalid("CSV", "Expected comma, semicolon, tab or pipe")
    remaining = MAX_BYTES
    documents, sources = [], []
    for index, file in enumerate(files, 1):
        path = PurePosixPath((file.filename or "").replace(chr(92), "/"))
        fmt = path.suffix.lower().lstrip(".")
        if fmt not in FORMATS:
            invalid(f"File {index}", "Expected TXT, CSV or JSONL")
        raw = file.file.read(remaining + 1)
        remaining -= len(raw)
        if remaining < 0:
            raise HTTPException(413, "Combined file size exceeds 5 MiB")
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            invalid(path.name, "Expected UTF-8")
        count = len(documents)
        for number, obj in records(content, fmt, path.name, txt_mode, separator, text_key):
            where = f"{path.name} line {number}"
            if len(documents) >= limit:
                raise HTTPException(413, f"Maximum {limit} documents per request")
            text = obj.pop(text_key, None)
            identifier = obj.pop(id_key, None) if id_key else None
            if identifier is None or identifier == "":
                identifier = len(documents)
            meta = obj.pop("metadata", {}) if fmt == "jsonl" else {}
            if not isinstance(meta, dict) or meta.keys() & obj.keys():
                invalid(where, "Invalid metadata or conflicting keys")
            documents.append((where, dict(id=identifier, text=text, metadata={**meta, **obj})))
            sources.append(dict(file=path.name, file_index=index, line=number))
        if count == len(documents):
            invalid(path.name, "No documents found")
    return documents, sources
