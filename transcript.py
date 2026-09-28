"""Parse the Fed's press-conference transcript PDF into speaker turns (data/derived/<date>/turns.parquet)."""
import re

import pandas as pd
from pypdf import PdfReader

import config

HEADER = re.compile(r"^.*Press Conference FINAL\s*$|^\s*Page \d+ of \d+\s*$")
# A speaker label is two or more all-caps words and a period at the start of a line ("MICHELLE SMITH."), with the
# turn's text after it or starting on the next line. Capitals include Latin-1 ones ("JOSÉ"). One-word caps like
# "AFP." are wrapped text, not speakers.
CAP = "A-ZÀ-ÖØ-Þ"
LABEL = re.compile(rf"^([{CAP}][{CAP}'\-]+(?: [{CAP}][{CAP}'\-]+)+)\.(?:\s+(.*))?$")
FRACTIONS = {"¼": "1/4", "½": "1/2", "¾": "3/4"}
QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"'}


def normalize_chars(s):
    """Curly quotes -> ASCII, "3¾" -> "3-3/4", "¼" -> "1/4". Em dashes stay."""
    s = re.sub("(\\d)([¼½¾])", lambda m: f"{m.group(1)}-{FRACTIONS[m.group(2)]}", s)
    for k, v in {**FRACTIONS, **QUOTES}.items():
        s = s.replace(k, v)
    return s


def pdf_text(pdf):
    return "\n".join(p.extract_text() for p in PdfReader(pdf).pages)


def join_lines(lines):
    """Join wrapped lines with spaces, except after a line-final hyphen ("cherry-" + "pick")."""
    out = ""
    for line in (l.strip() for l in lines):
        out += line if out.endswith("-") and out[-2:-1].isalpha() else (" " if out else "") + line
    return re.sub(r"\s+", " ", out).strip()


def parse(pdf):
    """-> (turns DataFrame, preamble lines). Page headers/footers are dropped, even mid-sentence."""
    return parse_text(pdf_text(pdf))


def parse_text(text):
    lines = [l for l in text.splitlines() if l.strip() and not HEADER.match(l)]
    turns, preamble = [], []
    for line in lines:
        m = LABEL.match(line.strip())
        if m:
            turns.append((m.group(1), [m.group(2) or ""]))
        elif turns:
            turns[-1][1].append(line)
        else:
            preamble.append(line.strip())
    role = {config.CHAIR: "chair", config.MODERATOR: "moderator"}
    df = pd.DataFrame([(i, spk, role.get(spk, "reporter"), normalize_chars(join_lines(parts)))
                       for i, (spk, parts) in enumerate(turns)], columns=["turn", "speaker", "role", "text"])
    return df, preamble


def build(date=config.DATE):
    pdf = config.RAW / date / f"FOMCpresconf{date.replace('-', '')}.pdf"
    df, _ = parse(pdf)
    out = config.DERIVED / date
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "turns.parquet", index=False)
    return df


if __name__ == "__main__":
    df = build()
    print(df.role.value_counts().to_dict(), f"{df.text.str.split().str.len().sum()} words")
