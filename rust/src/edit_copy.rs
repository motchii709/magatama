//! Zero-VRAM CPU Suffix-Match & Pattern Edit Copy proposer for Magatama.
//!
//! Inspired by YASAKANI's Wide Copy Pass / Pattern Edit Copy:
//! Given the prompt + generated token history, finds the longest recent suffix match
//! (n-gram lengths 4..16) and proposes up to `max_draft` (up to 16) exact continuation
//! tokens for single-pass bit-exact verification on the GTX 1650 GPU.

use std::collections::HashMap;

/// Fast hash-indexed suffix proposer (O(1) lookup per step, zero VRAM).
pub struct EditCopyProposer {
    /// Maps 4-token hash -> most recent end index in `history`
    index4: HashMap<[u32; 4], Vec<usize>>,
    /// Full token sequence (prompt + generated so far)
    history: Vec<u32>,
    /// Max candidate positions to scan per 4-gram bucket (bounds worst-case latency)
    max_bucket: usize,
}

impl EditCopyProposer {
    pub fn new() -> Self {
        Self {
            index4: HashMap::with_capacity(4096),
            history: Vec::with_capacity(8192),
            max_bucket: 16,
        }
    }

    pub fn reset(&mut self) {
        self.index4.clear();
        self.history.clear();
    }

    /// Ingest a slice of tokens (prompt or accepted generation tokens).
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            let pos = self.history.len();
            self.history.push(tok);
            if pos >= 3 {
                let key = [
                    self.history[pos - 3],
                    self.history[pos - 2],
                    self.history[pos - 1],
                    self.history[pos],
                ];
                let entry = self.index4.entry(key).or_default();
                if entry.len() >= self.max_bucket {
                    entry.remove(0);
                }
                entry.push(pos);
            }
        }
    }

    /// Propose up to `max_draft` continuation tokens matching the current tail.
    /// Prefers the longest matching suffix (up to 16 tokens), breaking ties by recency.
    pub fn propose(&self, max_draft: usize) -> Vec<u32> {
        let len = self.history.len();
        if len < 4 || max_draft == 0 {
            return Vec::new();
        }
        let key = [
            self.history[len - 4],
            self.history[len - 3],
            self.history[len - 2],
            self.history[len - 1],
        ];
        let Some(positions) = self.index4.get(&key) else {
            return Vec::new();
        };

        let mut best_pos: Option<usize> = None;
        let mut best_match_len: usize = 0;

        // Iterate newest-first so recency wins ties
        for &end_pos in positions.iter().rev() {
            // Skip self-match at the very end of history
            if end_pos + 1 >= len {
                continue;
            }
            // Extend match backward up to 16 tokens
            let mut mlen = 4usize;
            while mlen < 16 && end_pos >= mlen && (len - 1) >= mlen {
                if self.history[end_pos - mlen] == self.history[len - 1 - mlen] {
                    mlen += 1;
                } else {
                    break;
                }
            }
            if mlen > best_match_len {
                best_match_len = mlen;
                best_pos = Some(end_pos);
                if mlen == 16 {
                    break;
                }
            }
        }

        let Some(pos) = best_pos else {
            return Vec::new();
        };
        let avail = (len - 1).saturating_sub(pos);
        let take = avail.min(max_draft);
        self.history[pos + 1..pos + 1 + take].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edit_copy_proposes_exact_span() {
        let mut proposer = EditCopyProposer::new();
        // Simulated prompt containing a JSONL line
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        proposer.push_tokens(&prompt);
        // Model starts reproducing the same prefix [10, 20, 30, 40]
        proposer.push_tokens(&[999, 10, 20, 30, 40]);
        let draft = proposer.propose(8);
        assert_eq!(draft, vec![50, 60, 70, 80, 90, 100, 999, 10]);
    }

    #[test]
    fn test_no_self_match() {
        let mut proposer = EditCopyProposer::new();
        proposer.push_tokens(&[1, 2, 3, 4]);
        assert!(proposer.propose(4).is_empty());
    }
}
