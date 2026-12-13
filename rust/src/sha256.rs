//! Zero-dependency FIPS 180-4 SHA-256 implementation for Magatama `.mgtm` integrity verification.
//! Uses x86/x86_64 SHA-NI hardware instructions when available at runtime, with scalar fallback.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    use_shani: bool,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn compress_blocks_shani(state: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0b_u64 as i64, 0x0405060700010203_u64 as i64);

    // Load state into Intel SHA-NI layout:
    // state0 = [A, B, E, F], state1 = [C, D, G, H] (high-to-low lanes)
    let mut tmp = _mm_loadu_si128(state.as_ptr() as *const __m128i); // [D, C, B, A]
    let mut state1 = _mm_loadu_si128(state.as_ptr().add(4) as *const __m128i); // [H, G, F, E]
    tmp = _mm_shuffle_epi32(tmp, 0xB1); // [C, D, A, B]
    state1 = _mm_shuffle_epi32(state1, 0x1B); // [E, F, G, H]
    let mut state0 = _mm_alignr_epi8(tmp, state1, 8); // [A, B, E, F]
    state1 = _mm_blend_epi16(state1, tmp, 0xF0); // [C, D, G, H]

    macro_rules! k_vec {
        ($i:expr) => {
            _mm_set_epi32(
                K[$i + 3] as i32,
                K[$i + 2] as i32,
                K[$i + 1] as i32,
                K[$i] as i32,
            )
        };
    }

    for chunk in blocks.chunks_exact(64) {
        let abef_save = state0;
        let cdgh_save = state1;
        let ptr = chunk.as_ptr() as *const __m128i;

        // Rounds 0-3
        let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr), shuf_mask);
        let mut msg = _mm_add_epi32(msg0, k_vec!(0));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 4-7
        let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(1)), shuf_mask);
        msg = _mm_add_epi32(msg1, k_vec!(4));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 8-11
        let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(2)), shuf_mask);
        msg = _mm_add_epi32(msg2, k_vec!(8));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 12-15
        let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(3)), shuf_mask);
        msg = _mm_add_epi32(msg3, k_vec!(12));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        let mut tmp_msg = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp_msg);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 16-51 (9 groups of 4 rounds)
        macro_rules! round4 {
            ($kidx:expr, $m0:ident, $m1:ident, $m2:ident, $m3:ident) => {
                msg = _mm_add_epi32($m0, k_vec!($kidx));
                state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
                tmp_msg = _mm_alignr_epi8($m0, $m3, 4);
                $m1 = _mm_add_epi32($m1, tmp_msg);
                $m1 = _mm_sha256msg2_epu32($m1, $m0);
                msg = _mm_shuffle_epi32(msg, 0x0E);
                state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
                $m3 = _mm_sha256msg1_epu32($m3, $m0);
            };
        }

        round4!(16, msg0, msg1, msg2, msg3);
        round4!(20, msg1, msg2, msg3, msg0);
        round4!(24, msg2, msg3, msg0, msg1);
        round4!(28, msg3, msg0, msg1, msg2);
        round4!(32, msg0, msg1, msg2, msg3);
        round4!(36, msg1, msg2, msg3, msg0);
        round4!(40, msg2, msg3, msg0, msg1);
        round4!(44, msg3, msg0, msg1, msg2);
        round4!(48, msg0, msg1, msg2, msg3);

        // Rounds 52-55
        msg = _mm_add_epi32(msg1, k_vec!(52));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp_msg = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp_msg);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 56-59
        msg = _mm_add_epi32(msg2, k_vec!(56));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp_msg = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp_msg);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 60-63
        msg = _mm_add_epi32(msg3, k_vec!(60));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    // Store back into [A, B, C, D, E, F, G, H]
    let tmp0 = _mm_shuffle_epi32(state0, 0x1B); // [F, E, B, A]
    let tmp1 = _mm_shuffle_epi32(state1, 0xB1); // [D, C, H, G]
    let abcd = _mm_blend_epi16(tmp0, tmp1, 0xF0); // [D, C, B, A]
    let efgh = _mm_alignr_epi8(tmp1, tmp0, 8); // [H, G, F, E]
    _mm_storeu_si128(state.as_mut_ptr() as *mut __m128i, abcd);
    _mm_storeu_si128(state.as_mut_ptr().add(4) as *mut __m128i, efgh);
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            use_shani: is_x86_feature_detected!("sha")
                && is_x86_feature_detected!("ssse3")
                && is_x86_feature_detected!("sse4.1"),
        }
    }

    #[inline]
    fn compress_scalar(state: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    #[inline]
    fn compress_blocks(&mut self, blocks: &[u8]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.use_shani {
            // SAFETY: runtime feature check verified sha + ssse3 + sse4.1 in Sha256::new()
            unsafe { compress_blocks_shani(&mut self.state, blocks) };
            return;
        }
        for chunk in blocks.chunks_exact(64) {
            Self::compress_scalar(&mut self.state, chunk);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress_blocks(&block);
                self.buf_len = 0;
            }
        }
        let full_len = data.len() & !63usize;
        if full_len > 0 {
            self.compress_blocks(&data[..full_len]);
            data = &data[full_len..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] { *b = 0; }
            let block = self.buf;
            self.compress_blocks(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] { *b = 0; }
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let block = self.buf;
        self.compress_blocks(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            hex_encode(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&Sha256::digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 1,000,000 'a' bytes (NIST long message vector)
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            hex_encode(&Sha256::digest(&million_a)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn test_shani_matches_scalar() {
        let data: Vec<u8> = (0..10_000).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
        let mut h_shani = Sha256::new();
        h_shani.update(&data);
        let d_shani = h_shani.finalize();

        let mut h_scalar = Sha256::new();
        h_scalar.use_shani = false;
        h_scalar.update(&data);
        let d_scalar = h_scalar.finalize();

        assert_eq!(d_shani, d_scalar);
    }
}
