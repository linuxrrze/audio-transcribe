#!/usr/bin/env python3
"""Write the licenses of everything that is linked into the program.

    python3 packaging/licenses.py target/package/THIRD-PARTY.txt
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = re.compile(r"(licen[sc]e|copying|notice|unlicense)", re.IGNORECASE)
SUFFIXES = {"", ".md", ".txt", ".apache", ".mit", ".apache2", ".apache-2.0"}
# In the libraries of sherpa-onnx, which are downloaded ready-made
SHERPA = """sherpa-onnx's libraries contain sherpa-onnx, kaldi-native-fbank, kaldi-decoder, OpenFst
and simple-sentencepiece (Apache-2.0), ONNX Runtime (MIT), espeak-ng and piper-phonemize
(GPL-3.0-or-later, MIT), ucd-tools (GPL-3.0-or-later), kissfft (BSD-3-Clause) and others.
Sources and license texts: https://github.com/k2-fsa/sherpa-onnx
ONNX Runtime's notices: https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt
"""


def main() -> None:
    out = Path(sys.argv[1])
    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--features", "gui"],
        cwd=ROOT, check=True, capture_output=True).stdout)
    texts: dict[str, list[str]] = {}
    lines = []
    for package in sorted(meta["packages"], key=lambda p: (p["name"], p["version"])):
        if package["source"] is None:
            continue
        name = f"{package['name']} {package['version']}"
        lines.append(f"{name}: {package['license'] or 'see below'}")
        folder = Path(package["manifest_path"]).parent
        for file in sorted(p for p in folder.rglob("*") if p.is_file() and NAMES.match(p.name)):
            if file.suffix.lower() in SUFFIXES:
                text = file.read_text(encoding="utf-8", errors="replace").strip()
                if text and name not in texts.setdefault(text, []):
                    texts[text].append(name)
    parts = ["Transcribe contains these packages of other authors, under their own licenses.\n",
             "\n".join(lines), SHERPA]
    parts += [f"{'=' * 78}\n{', '.join(users)}\n{'-' * 78}\n{text}"
              for text, users in texts.items() if users]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    print(f"{out}: {len(lines)} packages, {len(texts)} texts")


if __name__ == "__main__":
    main()
