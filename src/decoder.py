"""
Probabilistic word-level decoder for bare-surface typing.

Combines per-tap spatial + finger-prior candidate probabilities from KeyMapper
with an offline English frequency trie to fix adjacent-key slips and single-edit
mistakes when SPACE or ENTER commits a word.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import config
from .key_mapper import KeyCandidate
from .lexicon import load_english_lexicon


@dataclass
class CommitResult:
    raw: str
    final: str
    changed: bool
    backspaces: int
    terminator: str


class _TrieNode:
    __slots__ = ("children", "zipf")

    def __init__(self):
        self.children: Dict[str, _TrieNode] = {}
        self.zipf: Optional[float] = None


class _PrefixTrie:
    def __init__(self, lexicon: Dict[str, float]):
        self.root = _TrieNode()
        for word, zipf in lexicon.items():
            node = self.root
            for ch in word:
                if ch not in node.children:
                    node.children[ch] = _TrieNode()
                node = node.children[ch]
            node.zipf = zipf

    def lookup(self, word: str) -> Optional[float]:
        node = self.root
        for ch in word:
            node = node.children.get(ch)
            if node is None:
                return None
        return node.zipf


class WordDecoder:
    """Buffers per-tap KeyCandidates for the active word and decodes on commit."""

    _TRAILING_PUNCT = {",", ".", ";", "/"}

    def __init__(
        self,
        lexicon: Optional[Dict[str, float]] = None,
        enabled: bool = config.AUTOCORRECT_ENABLED,
        beam_width: int = config.DECODER_BEAM_WIDTH,
        freq_weight: float = config.DECODER_FREQ_WEIGHT,
        min_rewrite_margin: float = config.DECODER_MIN_REWRITE_MARGIN,
        edit_penalty: float = config.DECODER_EDIT_PENALTY,
        oov_penalty: float = config.DECODER_OOV_PENALTY,
    ):
        self.lexicon = lexicon if lexicon is not None else load_english_lexicon()
        self.trie = _PrefixTrie(self.lexicon)
        self.enabled = enabled
        self.beam_width = beam_width
        self.freq_weight = freq_weight
        self.min_rewrite_margin = min_rewrite_margin
        self.edit_penalty = edit_penalty
        self.oov_penalty = oov_penalty

        self._tap_buffer: List[List[KeyCandidate]] = []

    def clear(self):
        self._tap_buffer.clear()

    def current_raw_word(self) -> str:
        return "".join(cands[0].char for cands in self._tap_buffer if cands)

    def push_tap(self, candidates: Sequence[KeyCandidate]) -> Optional[str]:
        """
        Process a non-terminator tap.

        Returns the provisional character to emit immediately, "BACKSPACE" if
        a buffered character was popped, or None if candidates are empty.
        """
        if not candidates:
            return None

        top_char = candidates[0].char
        if top_char == "BACKSPACE":
            if self._tap_buffer:
                self._tap_buffer.pop()
            return "BACKSPACE"

        if top_char in {"SPACE", "ENTER"}:
            return top_char

        self._tap_buffer.append(list(candidates[: config.DECODER_TOP_K_CANDIDATES]))
        return top_char

    def commit_word(self, terminator: str = "SPACE") -> CommitResult:
        """Decode and clear the buffered word upon SPACE or ENTER."""
        raw = self.current_raw_word()
        taps = list(self._tap_buffer)
        self._tap_buffer.clear()

        if not raw or not self.enabled:
            return CommitResult(
                raw=raw, final=raw, changed=False, backspaces=0, terminator=terminator
            )

        suffix = ""
        core_taps = taps
        if len(raw) >= 2 and raw[-1] in self._TRAILING_PUNCT:
            suffix = raw[-1]
            core_taps = taps[:-1]

        core_raw = "".join(cands[0].char for cands in core_taps)
        decoded_core = self._decode_alpha_sequence(core_taps, core_raw)
        final = decoded_core + suffix

        changed = final != raw
        return CommitResult(
            raw=raw,
            final=final,
            changed=changed,
            backspaces=len(raw) if changed else 0,
            terminator=terminator,
        )

    def _decode_alpha_sequence(
        self, tap_sequence: Sequence[Sequence[KeyCandidate]], raw: str
    ) -> str:
        if not tap_sequence or not raw.isalpha():
            return raw

        raw_spatial = sum(cands[0].log_prob for cands in tap_sequence)
        raw_zipf = self.lexicon.get(raw)
        if raw_zipf is not None:
            raw_score = raw_spatial + self.freq_weight * raw_zipf
        else:
            raw_score = raw_spatial + self.oov_penalty

        scored_candidates: Dict[str, float] = {}

        # 1. Exact-length prefix-trie beam search over spatial KeyCandidates.
        beam: List[Tuple[_TrieNode, str, float]] = [(self.trie.root, "", 0.0)]
        for cands in tap_sequence:
            next_beam: List[Tuple[_TrieNode, str, float]] = []
            for node, prefix, lp_sum in beam:
                for cand in cands:
                    if len(cand.char) != 1 or not cand.char.isalpha():
                        continue
                    child = node.children.get(cand.char)
                    if child is not None:
                        next_beam.append((child, prefix + cand.char, lp_sum + cand.log_prob))
            if not next_beam:
                beam = []
                break
            next_beam.sort(key=lambda item: item[2], reverse=True)
            beam = next_beam[: self.beam_width]

        for node, word, spatial_lp in beam:
            if node.zipf is not None:
                score = spatial_lp + self.freq_weight * node.zipf
                prev = scored_candidates.get(word)
                if prev is None or score > prev:
                    scored_candidates[word] = score

        # 2. Single-edit fallback (missed tap or accidental double tap) for >=3 chars.
        if len(raw) >= 3 and (raw_zipf is None or raw_zipf < 4.5):
            # Deletions: raw has 1 extra spurious char.
            for i in range(len(raw)):
                cand_word = raw[:i] + raw[i + 1 :]
                zipf = self.trie.lookup(cand_word)
                if zipf is not None:
                    score = raw_spatial + self.edit_penalty + self.freq_weight * zipf
                    prev = scored_candidates.get(cand_word)
                    if prev is None or score > prev:
                        scored_candidates[cand_word] = score

            # Insertions: raw is missing 1 letter.
            for i in range(len(raw) + 1):
                prefix = raw[:i]
                suffix = raw[i:]
                node = self.trie.root
                ok = True
                for ch in prefix:
                    node = node.children.get(ch)
                    if node is None:
                        ok = False
                        break
                if not ok:
                    continue
                for ins_ch, child in node.children.items():
                    cur = child
                    for ch in suffix:
                        cur = cur.children.get(ch)
                        if cur is None:
                            break
                    if cur is not None and cur.zipf is not None:
                        cand_word = prefix + ins_ch + suffix
                        score = raw_spatial + self.edit_penalty + self.freq_weight * cur.zipf
                        prev = scored_candidates.get(cand_word)
                        if prev is None or score > prev:
                            scored_candidates[cand_word] = score

        if not scored_candidates:
            return raw

        best_word, best_score = max(scored_candidates.items(), key=lambda kv: kv[1])
        if best_word == raw:
            return raw

        if raw in self.lexicon:
            if (best_score - raw_score) >= self.min_rewrite_margin:
                return best_word
            return raw

        if best_score > raw_score:
            return best_word
        return raw
