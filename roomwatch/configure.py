"""Change single values in config.yaml without losing its comments.

Usage: python -m roomwatch.configure config.yaml alarm.max_people=6 buzzer.enabled=true
Only top-level keys and keys one level deep (section.key) are supported.
"""

import json
import re
import sys


def _yaml_value(raw):
    if raw.lower() in ("true", "false"):
        return raw.lower()
    if re.fullmatch(r"-?\d+(\.\d+)?", raw):
        return raw
    return json.dumps(raw, ensure_ascii=False)  # a double-quoted string is valid YAML


def set_value(lines, dotted, raw):
    value = _yaml_value(raw)
    parts = dotted.split(".")
    if len(parts) == 1:
        pattern = re.compile(rf"^({re.escape(parts[0])}:\s*)([^#\n]*?)(\s*#.*)?$")
        for i, line in enumerate(lines):
            m = pattern.match(line)
            if m:
                lines[i] = f"{m.group(1)}{value}{m.group(3) or ''}"
                return True
        return False
    section, key = parts
    in_section = False
    pattern = re.compile(rf"^(\s+{re.escape(key)}:\s*)([^#\n]*?)(\s*#.*)?$")
    for i, line in enumerate(lines):
        if re.match(r"^\S", line):
            in_section = line.startswith(f"{section}:")
            continue
        if in_section:
            m = pattern.match(line)
            if m:
                lines[i] = f"{m.group(1)}{value}{m.group(3) or ''}"
                return True
    return False


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[0]
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    for item in argv[1:]:
        key, _, raw = item.partition("=")
        if not set_value(lines, key, raw):
            print(f"configure: key not found: {key}", file=sys.stderr)
            return 1
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
