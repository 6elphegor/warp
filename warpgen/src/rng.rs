//! Deterministic RNG (SplitMix64): seeds fully determine corpora.

pub struct Rng {
    s: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { s: seed.wrapping_add(0x9e3779b97f4a7c15) }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn randrange(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn choice<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.randrange(xs.len())]
    }

    pub fn expovariate(&mut self, lambd: f64) -> f64 {
        -(1.0 - self.random()).ln() / lambd
    }
}

/// Weighted draw mirroring generate.py's `weighted`.
pub fn weighted<'a, T>(rng: &mut Rng, pairs: &'a [(T, f64)]) -> &'a T {
    let total: f64 = pairs.iter().map(|(_, w)| w).sum();
    let pick = rng.random() * total;
    let mut acc = 0.0;
    for (item, w) in pairs {
        acc += w;
        if pick <= acc {
            return item;
        }
    }
    &pairs[pairs.len() - 1].0
}
