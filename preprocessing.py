import re
from collections import Counter

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

STOPWORDS = frozenset(StopWordRemoverFactory().get_stop_words())
# Match the research CSV reader's pandas missing-value interpretation.
MISSING = frozenset(('', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan',
                     '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'None', 'n/a', 'nan', 'null'))
DROPS = ('Kosong setelah stemming', 'Duplikat teks bersih', 'Kurang dari dua token')
KEPT = 'Dipakai'
URL = re.compile(r'http\S+|www\S+')
NON_ALPHA = re.compile(r'[^a-z\s]')


def prepare_raw(texts):
    stemmer = StemmerFactory().create_stemmer()
    seen, stages, kept = set(), [], []
    for index, value in enumerate(texts):
        text = '' if value is None or value in MISSING else value
        normalized = ' '.join(NON_ALPHA.sub(' ', URL.sub('', text.lower())).split())
        tokens = normalized.split()
        filtered = [word for word in tokens if word not in STOPWORDS]
        stem = stemmer.stem(' '.join(filtered))
        if not stem:
            reason = DROPS[0]
        elif stem in seen:
            reason = DROPS[1]
        else:
            seen.add(stem)  # The first occurrence counts even when it is too short.
            reason = DROPS[2] if len(stem.split()) < 2 else KEPT
        if reason == KEPT:
            kept.append((index, stem))
        stages.append((index + 1, normalized, ' · '.join(tokens), ' · '.join(filtered), stem, reason))
    return kept, stages, Counter(row[-1] for row in stages)
