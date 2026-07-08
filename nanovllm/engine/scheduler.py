from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.spec_decode import propose_ngram_draft


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.use_speculative_decoding = config.use_speculative_decoding
        self.num_speculative_tokens = config.num_speculative_tokens
        self.ngram_min = config.ngram_min
        self.ngram_max = config.ngram_max
        self.max_model_len = config.max_model_len
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.num_speculative_tokens_proposed = 0
        self.num_speculative_tokens_accepted = 0

    @property
    def spec_decode_acceptance_rate(self) -> float:
        if self.num_speculative_tokens_proposed == 0:
            return 0.0
        return self.num_speculative_tokens_accepted / self.num_speculative_tokens_proposed

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            if self.use_speculative_decoding:
                draft = propose_ngram_draft(seq, self.ngram_min, self.ngram_max, self.num_speculative_tokens, self.max_model_len)
            else:
                draft = []
            # degrade speculation length under memory pressure rather than preempting
            while draft and not self.block_manager.can_append(seq, len(draft)):
                draft.pop()
            while not self.block_manager.can_append(seq, len(draft)):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1 + len(draft)
                seq.is_prefill = False
                seq.draft_token_ids = draft
                self.block_manager.may_append(seq, len(draft))
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[list[int]], is_prefill: bool):
        for seq, new_tokens in zip(seqs, token_ids):
            if is_prefill:
                self.block_manager.hash_blocks(seq)
                seq.num_cached_tokens += seq.num_scheduled_tokens
                seq.num_scheduled_tokens = 0
                if seq.num_cached_tokens < seq.num_tokens:
                    continue
            else:
                # new_tokens = 1..(1+num_draft) tokens accepted this step (ngram spec
                # decode); truncate at the first token that finishes the sequence so
                # it is always the last element once we apply it below.
                for i, tok in enumerate(new_tokens):
                    if (not seq.ignore_eos and tok == self.eos) or seq.num_completion_tokens + i + 1 == seq.max_tokens:
                        new_tokens = new_tokens[:i + 1]
                        break
                # all but the last accepted token are now confirmed cached (their KV
                # was computed this step, alongside the already-present last_token);
                # the last one becomes the new pending/uncached token, just like a
                # normal single-token decode step.
                confirmed, bonus = new_tokens[:-1], new_tokens[-1]
                self.num_speculative_tokens_proposed += len(seq.draft_token_ids)
                self.num_speculative_tokens_accepted += len(confirmed)
                for tok in confirmed:
                    seq.append_token(tok)
                seq.num_scheduled_tokens = len(confirmed) + 1
                self.block_manager.hash_blocks(seq)
                seq.num_cached_tokens += seq.num_scheduled_tokens
                seq.num_scheduled_tokens = 0
                self.block_manager.trim(seq, seq.num_blocks)
                new_tokens = [bonus]
            for token_id in new_tokens:
                seq.append_token(token_id)
                if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    self.running.remove(seq)
