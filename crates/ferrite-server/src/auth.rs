use std::fmt;
use std::hint::black_box;

use sha2::{Digest, Sha256};

/// The API key clients must send. Only its SHA-256 digest is kept, so the key cannot end up in a
/// log, and comparing digests takes the same time whatever part or length of a guess is wrong.
#[derive(Clone)]
pub struct ApiKey([u8; 32]);

impl ApiKey {
    /// Fails if `key` is empty or cannot be sent in an `Authorization` header.
    pub fn new(key: &str) -> Result<Self, &'static str> {
        if key.is_empty() {
            return Err("the API key must not be empty");
        }
        if !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("the API key must be printable ASCII without spaces");
        }
        Ok(Self(Sha256::digest(key.as_bytes()).into()))
    }

    pub fn matches(&self, candidate: &[u8]) -> bool {
        let digest: [u8; 32] = Sha256::digest(candidate).into();
        let diff = self
            .0
            .iter()
            .zip(digest)
            .fold(0, |acc, (a, b)| black_box(acc | (a ^ b)));
        diff == 0
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_key_matches_exactly_and_is_never_shown() -> Result<(), &'static str> {
        let key = ApiKey::new("s3cret-key")?;
        assert!(key.matches(b"s3cret-key"));
        for wrong in [
            &b""[..],
            b"s3cret-kez",
            b"s3cret-ke",
            b"s3cret-key1",
            b"S3cret-key",
        ] {
            assert!(!key.matches(wrong));
        }
        assert_eq!(format!("{key:?}"), "ApiKey(<redacted>)");
        for bad in ["", "two words", "line\n", "caf\u{e9}"] {
            assert!(ApiKey::new(bad).is_err_and(|e| bad.is_empty() || !e.contains(bad)));
        }
        Ok(())
    }
}
