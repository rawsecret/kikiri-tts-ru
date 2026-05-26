#!/usr/bin/env python3
"""
Prepare M-AILABS Russian data for the local Kokoro/StyleTTS2 recipe.

This script intentionally does not generate phonemes. It only converts the
audio/text side into this repository's expected dataset layout:

  dataset/
    audio/<speaker>/*.wav   # 24kHz mono PCM16
    metadata.csv            # filename|text|speaker

Phonemes can be generated later on the training machine.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


SAMPLE_RATE = 24000
SPEAKER = 'rf_hajdurova'


@dataclass
class Book:
    root: Path
    metadata: Path
    wavs: Path


@dataclass
class Stats:
    books: int = 0
    rows: int = 0
    converted: int = 0
    skipped_existing: int = 0
    malformed_rows: int = 0
    missing_wavs: int = 0
    empty_text: int = 0


def discover_books(input_path: Path) -> list[Book]:
    if (input_path / 'metadata.csv').exists():
        metadata_files = [input_path / 'metadata.csv']
    else:
        metadata_files = sorted(input_path.glob('**/metadata.csv'))

    books = []
    for metadata in metadata_files:
        wavs = metadata.parent / 'wavs'
        if not wavs.exists():
            continue
        books.append(Book(root=metadata.parent, metadata=metadata, wavs=wavs))

    return books


def read_metadata(book: Book, text_column: str) -> list[tuple[str, str]]:
    column_index = 2 if text_column == 'normalized' else 1
    rows = []

    with book.metadata.open(encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue

            parts = line.split('|', 2)
            if len(parts) != 3:
                rows.append(('', ''))
                continue

            file_id = parts[0].strip()
            text = parts[column_index].strip()
            text = ' '.join(text.split())
            text = text.replace('|', ' ')
            rows.append((file_id, text))

    return rows


def build_ffmpeg_cmd(src: Path, dst: Path, trim_silence: bool) -> list[str]:
    cmd = [
        'ffmpeg',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        str(src),
    ]

    if trim_silence:
        cmd.extend(
            [
                '-af',
                (
                    'silenceremove='
                    'start_periods=1:'
                    'start_duration=0.05:'
                    'start_threshold=-50dB:'
                    'start_silence=0.03:'
                    'stop_periods=1:'
                    'stop_duration=0.05:'
                    'stop_threshold=-50dB:'
                    'stop_silence=0.03'
                ),
            ]
        )

    cmd.extend(
        [
            '-ac',
            '1',
            '-ar',
            str(SAMPLE_RATE),
            '-sample_fmt',
            's16',
            str(dst),
        ]
    )
    return cmd


def convert_audio(src: Path, dst: Path, trim_silence: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        build_ffmpeg_cmd(src, dst, trim_silence),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f'ffmpeg failed for {src}: {message}')


def prepare_dataset(args: argparse.Namespace) -> Stats:
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    audio_dir = output_path / 'audio' / args.speaker
    metadata_path = output_path / 'metadata.csv'
    manifest_path = output_path / 'mailabs_manifest.json'

    books = discover_books(input_path)
    if not books:
        raise RuntimeError(f'No M-AILABS books found under {input_path}')

    output_path.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    stats = Stats(books=len(books))
    metadata_rows = ['filename|text|speaker']
    seen_names: set[str] = set()

    for book in books:
        rows = read_metadata(book, args.text_column)
        for file_id, text in rows:
            if args.limit and stats.converted + stats.skipped_existing >= args.limit:
                break

            stats.rows += 1
            if not file_id:
                stats.malformed_rows += 1
                continue
            if not text:
                stats.empty_text += 1
                continue

            src = book.wavs / f'{file_id}.wav'
            if not src.exists():
                stats.missing_wavs += 1
                continue

            dst_name = f'{file_id}.wav'
            if dst_name in seen_names:
                dst_name = f'{book.root.name}_{file_id}.wav'
            seen_names.add(dst_name)

            dst = audio_dir / dst_name
            rel = f'{args.speaker}/{dst_name}'

            if dst.exists() and not args.overwrite:
                stats.skipped_existing += 1
            else:
                convert_audio(src, dst, args.trim_silence)
                stats.converted += 1

            done = stats.converted + stats.skipped_existing
            if args.progress_every and done % args.progress_every == 0:
                print(
                    f'Progress: {done} files '
                    f'({stats.converted} converted, {stats.skipped_existing} skipped)'
                )

            metadata_rows.append(f'{rel}|{text}|{args.speaker}')

        if args.limit and stats.converted + stats.skipped_existing >= args.limit:
            break

    metadata_path.write_text('\n'.join(metadata_rows) + '\n', encoding='utf-8')

    manifest = {
        'source': str(input_path),
        'output': str(output_path),
        'speaker': args.speaker,
        'sample_rate': SAMPLE_RATE,
        'text_column': args.text_column,
        'trim_silence': args.trim_silence,
        'books': [str(book.root) for book in books],
        'stats': asdict(stats),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Convert M-AILABS ru_RU LJSpeech data into this repo dataset layout.'
    )
    parser.add_argument(
        '--input',
        type=Path,
        default=Path('data/ru_RU/by_book/female/hajdurova'),
        help='M-AILABS narrator root or a single book directory.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('dataset'),
        help='Output dataset directory.',
    )
    parser.add_argument(
        '--speaker',
        default=SPEAKER,
        help=f'Speaker id to write into metadata.csv (default: {SPEAKER}).',
    )
    parser.add_argument(
        '--text-column',
        choices=('normalized', 'original'),
        default='normalized',
        help='Which M-AILABS text column to use.',
    )
    parser.add_argument(
        '--trim-silence',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Experimentally trim silence while converting audio. Disabled by default.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Reconvert WAV files even if they already exist.',
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=0,
        help='Convert only the first N rows for a smoke test.',
    )
    parser.add_argument(
        '--progress-every',
        type=int,
        default=100,
        help='Print progress every N converted/skipped files. Use 0 to disable.',
    )

    args = parser.parse_args()

    try:
        stats = prepare_dataset(args)
    except Exception as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 1

    print('Done.')
    print(f'  books           : {stats.books}')
    print(f'  rows            : {stats.rows}')
    print(f'  converted       : {stats.converted}')
    print(f'  skipped existing: {stats.skipped_existing}')
    print(f'  malformed rows  : {stats.malformed_rows}')
    print(f'  missing wavs    : {stats.missing_wavs}')
    print(f'  empty text      : {stats.empty_text}')
    print(f'  metadata        : {args.output / "metadata.csv"}')
    print(f'  audio           : {args.output / "audio" / args.speaker}')
    print(f'  manifest        : {args.output / "mailabs_manifest.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
