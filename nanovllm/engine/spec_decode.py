from nanovllm.engine.sequence import Sequence


def propose_ngram_draft(seq: Sequence, ngram_min: int, ngram_max: int, num_speculative_tokens: int, max_model_len: int) -> list[int]:
    """Prompt-lookup / ngram speculative decoding: find the longest ngram
    (length in [ngram_min, ngram_max]) that matches the current suffix of the
    whole context (prompt + everything generated so far) and also occurred
    earlier in it, then propose the tokens that followed that earlier
    occurrence as the draft continuation."""
    max_draft = min(num_speculative_tokens, seq.max_tokens - seq.num_completion_tokens - 1, max_model_len - len(seq))
    if max_draft <= 0:
        return []
    return _find_longest_matched_ngram_and_propose_tokens(seq.token_ids, ngram_min, ngram_max, max_draft)


def _find_longest_matched_ngram_and_propose_tokens(tokens: list[int], min_ngram: int, max_ngram: int, k: int) -> list[int]:
    """Same algorithm as vLLM's ngram proposer: instead of a trie, or a
    separate search per candidate ngram length, run a single KMP-style scan
    over the *reversed* token array and build a length-capped LPS
    (longest-prefix-that-is-also-a-suffix) array as we go.

    Reversing turns "does the tail of `tokens` recur earlier" into "does a
    prefix of `rev` recur later in `rev`" -- exactly what KMP's own failure
    function tracks about a string against itself, in one O(len(tokens))
    pass, instead of one search per ngram length.
    """
    total = len(tokens)
    if total < min_ngram:
        return []
    rev = tokens[::-1]
    lps = [0] * max_ngram  # only the first max_ngram prefix lengths are ever needed
    longest_ngram = 0
    position = 0
    prev_lps = 0
    i = 1
    while i < total:
        if rev[prev_lps] == rev[i]:
            prev_lps += 1
            # >= (not >) so that among ties we keep advancing `position` to the
            # occurrence furthest back in `rev`, i.e. earliest in the original
            # token order.
            if prev_lps >= longest_ngram:
                longest_ngram = prev_lps
                position = i
            if i < max_ngram:
                lps[i] = prev_lps
            if prev_lps == max_ngram:
                # cap the running match length at max_ngram: fall back to the
                # failure link so the scan keeps looking for (shorter-or-equal)
                # matches further back, without growing prev_lps past max_ngram.
                prev_lps = lps[max_ngram - 1]
            i += 1
        elif prev_lps != 0:
            prev_lps = lps[prev_lps - 1]
        else:
            i += 1

    if longest_ngram < min_ngram:
        return []

    # `position` is an index into `rev`; convert the match back into an offset
    # into the original (non-reversed) `tokens`, then take up to k tokens that
    # followed the matched ngram there.
    start = total - 1 - position + longest_ngram
    k = min(k, total - start)
    return tokens[start:start + k]
