"""Find a line in source files or documentation by word overlap."""

import argparse
import math
import re
from collections import Counter
from pathlib import Path


WORD = re.compile(r'\w+')
STOP = set('a an the by in of for is was are were did do does how what which where when'.split())


def terms(line):
    """Keep underscores in words and index percentages under 'percent' too."""
    words = set(WORD.findall(line.casefold()))
    if 'percentage' in words or re.search(r'\d\s*%', line):
        words.add('percent')
    return words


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
            position = 0
            for raw in text.splitlines(keepends=True):
                line = raw.splitlines()[0]
                words = terms(line)
                if words:
                    lines.append((position, line, words))
                    self.count += 1
                    self.frequency.update(words)
                position += len(raw)
        if not self.count:
            raise ValueError('No words in the supplied files')
        names = {Path(path).name.casefold() for path, _ in self.files}
        choices = '|'.join(map(re.escape, sorted(names, key=len, reverse=True)))
        self.names = re.compile(r'(?<![\w.-])(?:' + choices + r')(?![\w-])')

    def find(self, question):
        """Return the best matching file name and line, or None if no words match."""
        match = self.locate(question)
        return match[:2] if match else None

    def locate(self, question):
        """Return the path, line and character offset of the best match, or None."""
        query = question.casefold()
        named = set(self.names.findall(query))
        query = self.names.sub(' ', query)
        weights = {word: math.log((self.count + 1) / self.frequency[word])
                   for word in sorted(terms(query) - STOP) if self.frequency[word]}
        best, result = 0, None
        for path, lines in self.files:
            if named and Path(path).name.casefold() not in named:
                continue
            for position, line, words in lines:
                score = sum(weight for word, weight in weights.items() if word in words)
                if score > best:
                    best, result = score, (path, line, position)
        return result


def excerpt(path, line):
    """Return a line under the name of the source file."""
    return f'File: {path}\n{line}\n'


class FilePrompt:
    """The text, token IDs and line index of a collection of files."""

    def __init__(self, documents, tokenizer):
        """Encode the named documents together so offsets refer to the full prompt."""
        documents = list(documents)
        self.index = Passages(documents)
        self.starts = {}
        parts = []
        size = 0
        for path, data in documents:
            if path in self.starts:
                raise ValueError(f'Duplicate path: {path}')
            header = f'\nFile: {path}\n'
            self.starts[path] = size + len(header)
            parts.extend((header, data, '\n'))
            size += len(header) + len(data) + 1
        self.text = ''.join(parts)
        self.body = tokenizer.encode(self.text, add_special_tokens=False)
        self.ids = self.body.ids
        if tokenizer.decode(self.ids, skip_special_tokens=False) != self.text:
            raise ValueError('The tokenizer changed the text')

    def offset(self, question, prefix, suffix):
        """Return the start of a 128-token span or None for automatic recall."""
        match = self.index.locate(question)
        if not match:
            return None
        path, line, position = match
        start = self.starts[path] + position
        left = self.body.char_to_token(start)
        right = self.body.char_to_token(start + len(line) - 1)
        center = len(prefix) + (left + right) // 2
        length = len(prefix) + len(self.ids) + len(suffix)
        first = (length - 1) % 128 + 1
        recent = length - 7 * 128
        if recent - first < 128 or not first <= center < recent:
            return None
        return max(first, min(center - 64, recent - 128))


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
