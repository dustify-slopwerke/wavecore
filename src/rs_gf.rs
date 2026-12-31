//! Generic Reed-Solomon codec over GF(2^m) for m <= 8.
//!
//! Supports shortened/full codewords with arbitrary first consecutive root
//! (`fcr`), primitive element 1 and a configurable field generator polynomial.
//! Systematic block layout is message symbols first, parity symbols last,
//! matching the Karn convention used by FX.25, IL2P and JT65.

#[derive(Clone)]
pub(crate) struct RsGf {
    sym_bits: u32,
    nn: usize,
    a0: usize,
    fcr: usize,
    nroots: usize,
    alpha_to: [u8; 256],
    index_of: [u8; 256],
    genpoly: Vec<u8>,
}

impl RsGf {
    pub(crate) fn new(sym_bits: u32, genpoly: u32, fcr: usize, nroots: usize) -> Self {
        let nn = (1usize << sym_bits) - 1;
        let field_mask = (1u32 << sym_bits) - 1;
        let a0 = nn;
        let mut alpha_to = [0u8; 256];
        let mut index_of = [0u8; 256];
        index_of[0] = a0 as u8;
        alpha_to[a0] = 0;
        let mut sr: u32 = 1;
        for i in 0..nn {
            index_of[sr as usize] = i as u8;
            alpha_to[i] = sr as u8;
            sr <<= 1;
            if sr & (1 << sym_bits) != 0 {
                sr ^= genpoly;
            }
            sr &= field_mask;
        }
        let mut gp = vec![0u8; nroots + 1];
        gp[0] = 1;
        for i in 0..nroots {
            let root = (i + fcr) % nn;
            gp[i + 1] = 1;
            for j in (1..=i).rev() {
                gp[j] = if gp[j] != 0 {
                    let idx = (index_of[gp[j] as usize] as usize + root) % nn;
                    gp[j - 1] ^ alpha_to[idx]
                } else {
                    gp[j - 1]
                };
            }
            let idx = (index_of[gp[0] as usize] as usize + root) % nn;
            gp[0] = alpha_to[idx];
        }
        let mut code = Self {
            sym_bits,
            nn,
            a0,
            fcr,
            nroots,
            alpha_to,
            index_of,
            genpoly: vec![0u8; nroots + 1],
        };
        for i in 0..=nroots {
            code.genpoly[i] = code.index_of[gp[i] as usize];
        }
        code
    }

    pub(crate) fn data_len(&self) -> usize {
        self.nn - self.nroots
    }

    /// Compute the parity symbols for `data` (which must have length
    /// `nn - nroots`).
    pub(crate) fn encode(&self, data: &[u8]) -> Vec<u8> {
        let k = self.data_len();
        assert_eq!(data.len(), k);
        let nroots = self.nroots;
        let nn = self.nn;
        let a0 = self.a0 as u8;
        let mut check = vec![0u8; nroots];
        for i in 0..k {
            let feedback = self.index_of[(data[i] ^ check[0]) as usize];
            if feedback != a0 {
                for j in 1..nroots {
                    let g = self.genpoly[nroots - j] as usize;
                    check[j] ^= self.alpha_to[(feedback as usize + g) % nn];
                }
            }
            check.copy_within(1..nroots, 0);
            if feedback != a0 {
                let g = self.genpoly[0] as usize;
                check[nroots - 1] = self.alpha_to[(feedback as usize + g) % nn];
            } else {
                check[nroots - 1] = 0;
            }
        }
        check
    }

    /// Correct a systematic codeword `block` of length `nn` in place.
    /// Returns the error locations (including empty for no errors) or None
    /// if the block is uncorrectable.
    pub(crate) fn decode(&self, block: &mut [u8]) -> Option<Vec<usize>> {
        self.decode_with_erasures(block, &[])
    }

    /// Correct `block` with known erasure positions (missing symbols).
    /// Returns the corrected locations, including the erasures, or None if
    /// the block exceeds the code's correction capability.
    pub(crate) fn decode_with_erasures(
        &self,
        block: &mut [u8],
        erasures: &[usize],
    ) -> Option<Vec<usize>> {
        let nn = self.nn;
        let nroots = self.nroots;
        let a0 = self.a0;
        let no_eras = erasures.len();
        if block.len() != nn || nroots == 0 || nroots >= nn || self.sym_bits > 8 || no_eras > nroots
        {
            return None;
        }
        let mut erased = [false; 256];
        for &pos in erasures {
            if pos >= nn || erased[pos] {
                return None;
            }
            erased[pos] = true;
        }
        let mut s = vec![0u8; nroots];
        for slot in s.iter_mut() {
            *slot = block[0];
        }
        for j in 1..nn {
            for i in 0..nroots {
                if s[i] == 0 {
                    s[i] = block[j];
                } else {
                    let idx = (self.index_of[s[i] as usize] as usize + self.fcr + i) % nn;
                    s[i] = block[j] ^ self.alpha_to[idx];
                }
            }
        }
        let mut syn_error = 0u8;
        for item in s.iter_mut() {
            syn_error |= *item;
            *item = self.index_of[*item as usize];
        }
        if syn_error == 0 {
            return Some(Vec::new());
        }
        let mut lambda = vec![0u8; nroots + 1];
        let mut b = vec![0u8; nroots + 1];
        let mut t = vec![0u8; nroots + 1];
        lambda[0] = 1;
        if no_eras > 0 {
            // Initialise lambda to the erasure locator polynomial.
            lambda[1] = self.alpha_to[(nn - 1 - erasures[0]) % nn];
            for i in 1..no_eras {
                let u = (nn - 1 - erasures[i]) % nn;
                for j in (1..=i + 1).rev() {
                    let tmp = self.index_of[lambda[j - 1] as usize];
                    if tmp as usize != a0 {
                        lambda[j] ^= self.alpha_to[(u + tmp as usize) % nn];
                    }
                }
            }
        }
        for i in 0..=nroots {
            b[i] = self.index_of[lambda[i] as usize];
        }
        let mut r = no_eras;
        let mut el = no_eras;
        while r < nroots {
            r += 1;
            let mut discr_r = 0u8;
            for i in 0..r {
                if lambda[i] != 0 && s[r - i - 1] as usize != a0 {
                    let idx =
                        (self.index_of[lambda[i] as usize] as usize + s[r - i - 1] as usize) % nn;
                    discr_r ^= self.alpha_to[idx];
                }
            }
            discr_r = self.index_of[discr_r as usize];
            if discr_r as usize == a0 {
                b.copy_within(0..nroots, 1);
                b[0] = a0 as u8;
            } else {
                t[0] = lambda[0];
                for i in 0..nroots {
                    t[i + 1] = if b[i] as usize != a0 {
                        let idx = (discr_r as usize + b[i] as usize) % nn;
                        lambda[i + 1] ^ self.alpha_to[idx]
                    } else {
                        lambda[i + 1]
                    };
                }
                if 2 * el <= r + no_eras - 1 {
                    el = r + no_eras - el;
                    for i in 0..=nroots {
                        b[i] = if lambda[i] == 0 {
                            a0 as u8
                        } else {
                            let idx = (self.index_of[lambda[i] as usize] as usize + nn
                                - discr_r as usize)
                                % nn;
                            idx as u8
                        };
                    }
                } else {
                    b.copy_within(0..nroots, 1);
                    b[0] = a0 as u8;
                }
                lambda.copy_from_slice(&t);
            }
        }
        let mut deg_lambda = 0usize;
        for i in 0..=nroots {
            lambda[i] = self.index_of[lambda[i] as usize];
            if lambda[i] as usize != a0 {
                deg_lambda = i;
            }
        }
        let mut reg = vec![0u8; nroots + 1];
        reg[1..].copy_from_slice(&lambda[1..]);
        let mut root = Vec::new();
        let mut loc = Vec::new();
        let mut k = 0usize;
        for i in 1..=nn {
            let mut q = 1u8;
            for j in (1..=deg_lambda).rev() {
                if reg[j] as usize != a0 {
                    reg[j] = ((reg[j] as usize + j) % nn) as u8;
                    q ^= self.alpha_to[reg[j] as usize];
                }
            }
            if q == 0 {
                root.push(i);
                loc.push(k);
                if root.len() == deg_lambda {
                    break;
                }
            }
            k = (k + 1) % nn;
        }
        if deg_lambda != root.len() {
            return None;
        }
        // Bound the correction to the code's capability:
        // 2 * unknown_errors + erasures <= nroots.
        if root.len() < no_eras || 2 * root.len() - no_eras > nroots {
            return None;
        }
        let mut omega = vec![0u8; nroots + 1];
        let mut deg_omega = 0usize;
        for i in 0..nroots {
            let mut tmp = 0u8;
            let jmax = deg_lambda.min(i);
            for j in (0..=jmax).rev() {
                if s[i - j] as usize != a0 && lambda[j] as usize != a0 {
                    let idx = (s[i - j] as usize + lambda[j] as usize) % nn;
                    tmp ^= self.alpha_to[idx];
                }
            }
            if tmp != 0 {
                deg_omega = i;
            }
            omega[i] = self.index_of[tmp as usize];
        }
        omega[nroots] = a0 as u8;
        for j in (0..root.len()).rev() {
            let mut num1 = 0u8;
            for i in (0..=deg_omega).rev() {
                if omega[i] as usize != a0 {
                    let idx = (omega[i] as usize + i * root[j] % nn) % nn;
                    num1 ^= self.alpha_to[idx];
                }
            }
            let x_exp = ((nn - 1) as i32 - loc[j] as i32).rem_euclid(nn as i32) as usize;
            let exp1 = (1i32 - self.fcr as i32).rem_euclid(nn as i32) as usize;
            let factor_exp = (x_exp * exp1) % nn;
            let num2 = self.alpha_to[factor_exp];
            let mut den = 0u8;
            let mut i = deg_lambda.min(nroots - 1) & !1usize;
            loop {
                if lambda[i + 1] as usize != a0 {
                    let idx = (lambda[i + 1] as usize + i * root[j] % nn) % nn;
                    den ^= self.alpha_to[idx];
                }
                if i == 0 {
                    break;
                }
                i -= 2;
            }
            if den == 0 {
                return None;
            }
            if num1 != 0 {
                let p = (self.index_of[num1 as usize] as usize
                    + self.index_of[num2 as usize] as usize
                    + nn
                    - self.index_of[den as usize] as usize)
                    % nn;
                block[loc[j]] ^= self.alpha_to[p];
            }
        }
        Some(loc)
    }
}
