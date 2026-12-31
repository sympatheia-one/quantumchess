"""Build the arXiv package of the minishogi paper in runs/arxiv: the source archive and the text for the submission form.

    python scripts/shogi_arxiv.py

The archive holds what pdflatex needs and nothing else. It is unpacked into an empty folder and compiled there as a test.
"""
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER, OUT = ROOT / "paper", ROOT / "runs" / "arxiv"
LIMIT = 1920                                                    # characters of an abstract on arXiv


def plain(s, macros):
    """TeX of the abstract as arXiv's form takes it: ASCII, our own macros filled in, one paragraph after the other."""
    s = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: macros.get(m[1], m[0]), s)
    s = s.replace("\\noindent", "").replace("{,}", ",").replace("\\%", "%").replace("\\=o", "\\={o}")
    return "\n".join("  " * (i > 0) + " ".join(p.split()) for i, p in enumerate(re.split(r"\n\s*\n", s.strip())))


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    src = OUT / "source"
    (src / "figures").mkdir(parents=True)
    tex = (PAPER / "minishogi.tex").read_text()
    assert not re.search(r"(?<!\\)%", re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", tex, flags=re.S)), "comments in the source"
    numbers = (PAPER / "shogi_numbers.tex").read_text()
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", numbers))
    used = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items() if re.search(rf"\\{k}(?![A-Za-z])", tex)]
    (src / "minishogi.tex").write_text(tex)
    (src / "shogi_numbers.tex").write_text("\n".join(used) + "\n")
    for name in re.findall(r"\\rows\{(\w+)\}", tex):
        shutil.copy(PAPER / f"{name}.tex", src)
    for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{(\w+)\}", tex):
        shutil.copy(next(f for f in (PAPER / "figures" / f"{name}.pdf", PAPER / "figures" / f"{name}.png") if f.exists()), src / "figures")

    files = sorted(p for p in src.rglob("*") if p.is_file())
    assert all(re.fullmatch(r"[A-Za-z0-9_+.,=-]+", p.name) for p in files)
    archive = OUT / "minishogi_arxiv.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for p in files:
            tar.add(p, p.relative_to(src), filter=lambda i: (setattr(i, "uname", ""), setattr(i, "gname", ""), setattr(i, "uid", 0), setattr(i, "gid", 0), i)[-1])

    test = OUT / "test"
    test.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(test, filter="data")
    for _ in range(3):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "minishogi.tex"], cwd=test, check=True, stdout=subprocess.DEVNULL)
    log = (test / "minishogi.log").read_text(errors="replace")
    assert not re.search(r"undefined|multiply defined|Rerun to get|Overfull", log), "see test/minishogi.log"
    pages = re.search(r"Output written on .*?\((\d+) pages", log, re.S)[1]
    shutil.copy(test / "minishogi.pdf", OUT / "minishogi_preview.pdf")

    abstract = plain(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)[1], macros)
    title = " ".join(re.sub(r"\\vspace\{[^}]*\}|\\\\", " ", re.search(r"\\title\{(.*)\}", tex)[1]).split())
    assert abstract.isascii() and len(abstract) <= LIMIT, len(abstract)
    figures, tables = tex.count("\\caption{") - tex.count("\\end{tabular}\\caption{"), tex.count("\\end{tabular}\\caption{")
    (OUT / "metadata.txt").write_text(f"""Title:
{title}

Authors:
Stefan Grossmann

Abstract ({len(abstract)} of {LIMIT} characters):
{abstract}

Comments:
{pages} pages, {figures} figures, {tables} tables. Code and data: https://github.com/sympatheia-one/quantumchess

Primary category:
quant-ph

Cross-list (optional):
cs.LG
""")
    shutil.rmtree(test), shutil.rmtree(src)
    print(f"{archive.name}: {len(files)} files, {archive.stat().st_size / 1e6:.2f} MB, {pages} pages; abstract {len(abstract)} characters")


if __name__ == "__main__":
    main()
