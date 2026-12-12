"""Find a line in source files or documentation by word overlap."""

import argparse
import math
import re
from collections import Counter
from pathlib import Path


WORD = re.compile(r'\w+')
STOP = set('a an the in of for is was are were did do does how what which where when'.split())


def terms(line):
    """Return the distinct words in a line. Keep underscores in identifiers."""
    return set(WORD.findall(line.casefold()))


class Passages:
    """An index of the lines that contain words in a collection of named texts."""

    def __init__(self, documents):
        """Index pairs of file names and text in source order."""
        self.files = []
        self.count = 0
        self.frequency = Counter()
        for path, text in documents:
            lines = []
            self.files.append((path, lines))
            for line in text.splitlines():
                words = terms(line)
                if words:
                    lines.append((line, words))
                    self.count += 1
                    self.frequency.update(words)
        if not self.count:
            raise ValueError('No words in the supplied files')
        names = {Path(path).name.casefold() for path, _ in self.files}
        choices = '|'.join(map(re.escape, sorted(names, key=len, reverse=True)))
        self.names = re.compile(r'(?<![\w.-])(?:' + choices + r')(?![\w-])')

    def find(self, question):
        """Return the best matching file name and line, or None if no words match."""
        query = question.casefold()
        named = set(self.names.findall(query))
        query = self.names.sub(' ', query)
        weights = {word: math.log((self.count + 1) / self.frequency[word])
                   for word in sorted(terms(query) - STOP) if self.frequency[word]}
        best, result = 0, None
        for path, lines in self.files:
            if named and Path(path).name.casefold() not in named:
                continue
            for line, words in lines:
                score = sum(weight for word, weight in weights.items() if word in words)
                if score > best:
                    best, result = score, (path, line)
        return result


def excerpt(path, line):
    """Return a line under the name of the source file."""
    return f'File: {path}\n{line}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args()
    index = Passages((path, path.read_text(encoding='utf-8')) for path in args.files)
    match = index.find(args.question)
    if match is None:
        parser.error('No words matched')
    print(f'{excerpt(*match)}\n{args.question}')


if __name__ == '__main__':
    main()
