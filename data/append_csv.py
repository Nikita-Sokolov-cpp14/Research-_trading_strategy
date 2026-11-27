#!/usr/bin/env python3
import argparse
import csv
import sys


def detect_delimiter(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        first_line = f.readline()
    return "\t" if "\t" in first_line else ","


def read_header(path, delimiter):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        try:
            return next(reader)
        except StopIteration:
            return None


def main():
    parser = argparse.ArgumentParser(
        description="Append rows of the second CSV file to the first CSV file."
    )
    parser.add_argument("target", help="CSV file to append to (modified in place)")
    parser.add_argument("source", help="CSV file whose rows are appended")
    args = parser.parse_args()

    delimiter = detect_delimiter(args.target)
    source_delimiter = detect_delimiter(args.source)

    target_header = read_header(args.target, delimiter)
    source_header = read_header(args.source, source_delimiter)

    if target_header is None:
        sys.exit(f"Error: '{args.target}' is empty or has no header row.")
    if source_header is None:
        sys.exit(f"Error: '{args.source}' is empty or has no header row.")

    if target_header != source_header:
        sys.exit(
            "Error: column headers do not match.\n"
            f"  {args.target}: {target_header}\n"
            f"  {args.source}: {source_header}"
        )

    appended = 0
    with open(args.source, "r", encoding="utf-8", newline="") as src:
        src_reader = csv.reader(src, delimiter=source_delimiter)
        next(src_reader)
        with open(args.target, "a", encoding="utf-8", newline="") as dst:
            writer = csv.writer(dst, delimiter=delimiter)
            for row in src_reader:
                if not row:
                    continue
                writer.writerow(row)
                appended += 1

    print(f"Appended {appended} rows from '{args.source}' to '{args.target}'.")


if __name__ == "__main__":
    main()
