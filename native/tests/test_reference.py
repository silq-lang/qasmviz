from pathlib import Path
import re
import subprocess
import sys
from textwrap import dedent


def fixtures(repository):
    grammar = repository / 'source/grammar/tests'
    for fixture in sorted((grammar / 'reference').rglob('*.yaml')):
        match = re.search(r'^source: \|\n((?:^[ \t].*\n|^\n)*)',
                          fixture.read_text(encoding='utf-8'), flags=re.MULTILINE)
        if match is None or not match[1].strip():
            raise ValueError(f'{fixture} has no source block')
        yield fixture.relative_to(grammar), dedent(match[1]), 0
    for fixture in sorted((repository / 'examples').glob('*.qasm')):
        yield fixture.relative_to(repository), fixture.read_text(encoding='utf-8'), 0
    for fixture in sorted((grammar / 'invalid/statements').rglob('*.qasm')):
        for number, line in enumerate(fixture.read_text(encoding='utf-8').splitlines(), 1):
            source = line.strip()
            if source and not source.startswith('//'):
                yield f'{fixture.relative_to(grammar)}:{number}', source, 2


def main():
    parser, repository = sys.argv[1:]
    accepted = rejected = failures = 0
    for name, source, expected in fixtures(Path(repository)):
        result = subprocess.run([parser], input=source, text=True, capture_output=True)
        if result.returncode != expected:
            print(f'{name}: expected exit status {expected}, got {result.returncode}', file=sys.stderr)
            if result.stderr:
                print(result.stderr.rstrip(), file=sys.stderr)
            failures += 1
        elif expected == 0:
            accepted += 1
        else:
            rejected += 1
    print(f'{accepted} valid programs accepted, {rejected} invalid statements rejected')
    return int(bool(failures) or not accepted or not rejected)


if __name__ == '__main__':
    raise SystemExit(main())
