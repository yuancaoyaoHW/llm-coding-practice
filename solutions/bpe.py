from collections import Counter

class SimpleBPE:
    def __init__(self):
        self.merges = []  # 有序的合并规则

    def _get_stats(self, vocab):
        pairs = Counter()
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i+1])] += freq
        return pairs

    def _merge_vocab(self, vocab, pair):
        new_vocab = {}
        a, b = pair
        for word, freq in vocab.items():
            new_word = word.replace(f'{a} {b}', f'{a}{b}')
            new_vocab[new_word] = freq
        return new_vocab

    def train(self, corpus, num_merges):
        # corpus: list of words
        vocab = Counter(' '.join(list(w)) + ' </w>' for w in corpus)
        for _ in range(num_merges):
            pairs = self._get_stats(vocab)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            self.merges.append(best)
            vocab = self._merge_vocab(vocab, best)

    def encode(self, text):
        word = ' '.join(list(text)) + ' </w>'
        for a, b in self.merges:
            word = word.replace(f'{a} {b}', f'{a}{b}')
        return word.split()
