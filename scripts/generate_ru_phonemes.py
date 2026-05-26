#!/usr/bin/env python3
"""
Generate Russian IPA phonemes for the Kokoro/StyleTTS2 training dataset.

Input:
  dataset/metadata.csv   # filename|text|speaker

Output:
  dataset/phonemes.csv   # filename|ipa

The script also checks every generated IPA character against Kokoro's fixed
178-token vocabulary and reports unknown symbols before training.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'training'))

from kokoro_symbols import symbols  # noqa: E402


KOKORO_VOCAB = set(symbols)

SEQUENCE_FIXUPS = {
    't͡s': 'ʦ',
    't͜s': 'ʦ',
    'd͡z': 'ʣ',
    'd͜z': 'ʣ',
    't͡ɕ': 'ʨ',
    't͜ɕ': 'ʨ',
    't͡ʃ': 'ʧ',
    't͜ʃ': 'ʧ',
    'd͡ʒ': 'ʤ',
    'd͜ʒ': 'ʤ',
}

CHAR_FIXUPS = {
    'ɭ': 'l',  # Russian hard л from espeak; Kokoro has l, not U+026D.
    'ɫ': 'l',  # Velarized l fallback if another backend emits it.
    'ʑ': 'zʲ',  # Russian soft з; Kokoro has z + palatalization mark.
    'ɵ': 'o',  # Russian rounded o/yo allophone from espeak; keep the vowel phoneme stable.
    '-': '—',
    '–': '—',
    '«': '"',
    '»': '"',
    '„': '"',
    '“': '"',
    '”': '"',
    'ʼ': '',
    "'": '',
}


def parse_metadata(path: Path) -> list[tuple[str, str]]:
    rows = []
    with path.open(encoding='utf-8') as f:
        header = f.readline().strip()
        if header != 'filename|text|speaker':
            raise RuntimeError(f'Unexpected metadata header in {path}: {header!r}')

        for line_no, line in enumerate(f, start=2):
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('|', 2)
            if len(parts) != 3:
                raise RuntimeError(f'Malformed metadata row {line_no}: {line[:120]!r}')
            filename, text, _speaker = parts
            rows.append((filename, text))
    return rows


def normalize_phonemes(phonemes: str) -> str:
    for old, new in SEQUENCE_FIXUPS.items():
        phonemes = phonemes.replace(old, new)
    for old, new in CHAR_FIXUPS.items():
        phonemes = phonemes.replace(old, new)
    return phonemes


def format_char(ch: str) -> str:
    name = ch.encode('unicode_escape').decode('ascii')
    return f'{ch!r} U+{ord(ch):04X} ({name})'


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Generate ru IPA phonemes and check them against Kokoro vocab.'
    )
    parser.add_argument(
        '--metadata',
        type=Path,
        default=Path('dataset/metadata.csv'),
        help='Input metadata.csv in filename|text|speaker format.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('dataset/phonemes.csv'),
        help='Output phonemes.csv path.',
    )
    parser.add_argument(
        '--language',
        default='ru',
        help='espeak language code for misaki.EspeakG2P.',
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=0,
        help='Process only the first N rows for a smoke test.',
    )
    parser.add_argument(
        '--check-only',
        action='store_true',
        help='Generate and validate phonemes without writing phonemes.csv.',
    )
    parser.add_argument(
        '--strict',
        action='store_true',
        help='Exit with code 1 if unknown Kokoro symbols are found.',
    )
    parser.add_argument(
        '--max-len',
        type=int,
        default=510,
        help='Report phoneme strings longer than this limit.',
    )
    parser.add_argument(
        '--progress-every',
        type=int,
        default=100,
        help='Print progress every N rows. Use 0 to disable.',
    )
    args = parser.parse_args()

    from misaki import espeak

    rows = parse_metadata(args.metadata)
    if args.limit:
        rows = rows[: args.limit]

    g2p = espeak.EspeakG2P(language=args.language)

    unknown_counts: Counter[str] = Counter()
    unknown_examples: dict[str, list[tuple[str, str]]] = defaultdict(list)
    long_examples: list[tuple[str, int]] = []
    long_count = 0
    output_rows = ['filename|ipa']
    g2p_errors = 0

    for index, (filename, text) in enumerate(rows, start=1):
        try:
            phonemes, _ = g2p(text)
            phonemes = normalize_phonemes(phonemes)
        except Exception as e:
            g2p_errors += 1
            phonemes = ''
            if len(unknown_examples['<G2P_ERROR>']) < 10:
                unknown_examples['<G2P_ERROR>'].append((filename, str(e)))

        if len(phonemes) > args.max_len:
            long_count += 1
            if len(long_examples) < 20:
                long_examples.append((filename, len(phonemes)))

        for ch in phonemes:
            if ch not in KOKORO_VOCAB:
                unknown_counts[ch] += 1
                if len(unknown_examples[ch]) < 5:
                    unknown_examples[ch].append((filename, phonemes))

        output_rows.append(f'{filename}|{phonemes}')

        if args.progress_every and index % args.progress_every == 0:
            print(f'Progress: {index}/{len(rows)}')

    if not args.check_only:
        tmp = args.output.with_suffix(args.output.suffix + '.tmp')
        tmp.write_text('\n'.join(output_rows) + '\n', encoding='utf-8')
        tmp.replace(args.output)

    print('Done.')
    print(f'  rows          : {len(rows)}')
    print(f'  g2p errors    : {g2p_errors}')
    print(f'  long sequences: {long_count}, max allowed {args.max_len}')
    if not args.check_only:
        print(f'  output        : {args.output}')

    if long_examples:
        print('\nLong sequence examples:')
        for filename, length in long_examples:
            print(f'  {length:>4}  {filename}')

    if unknown_counts:
        print('\nUnknown Kokoro symbols:')
        for ch, count in unknown_counts.most_common():
            print(f'  {format_char(ch)}: {count}')
            for filename, phonemes in unknown_examples[ch]:
                print(f'    {filename}: {phonemes[:160]}')
        if args.strict:
            return 1
    else:
        print('\nPhoneme vocab: OK, all generated symbols are in Kokoro vocab.')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
