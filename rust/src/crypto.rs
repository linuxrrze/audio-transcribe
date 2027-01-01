//! Encryption of stored voices, the same as the Python app's: Fernet tokens (AES-128-CBC and
//! HMAC-SHA256), with the key in the system's keyring or, for computers without one, in the
//! environment.

use std::sync::Mutex;

use aes::cipher::block_padding::Pkcs7;
use aes::cipher::{BlockModeDecrypt, BlockModeEncrypt, KeyIvInit};
use anyhow::{anyhow, ensure, Context, Result};
use base64::prelude::{Engine, BASE64_URL_SAFE};
use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;

const ENV: &str = "TRANSCRIBE_VOICEPRINT_KEY";
#[cfg(not(test))]
const SERVICE: &str = "transcribe";
#[cfg(not(test))]
const USER: &str = "voiceprint-key";

const VERSION: u8 = 0x80;
/// Version, time and initialisation vector come before the text, the signature after it
const HEAD: usize = 1 + 8 + 16;
const SIGNATURE: usize = 32;

/// Asked for once: the keyring may have to be unlocked by the user each time.
static KEY: Mutex<Option<Cipher>> = Mutex::new(None);

#[derive(Clone)]
pub struct Cipher {
    sign: [u8; 16],
    encrypt: [u8; 16],
}

impl Cipher {
    /// From a key as Fernet writes it: 32 bytes in URL-safe Base64.
    fn new(key: &str) -> Result<Self> {
        let bytes = BASE64_URL_SAFE.decode(key.trim()).ok().filter(|b| b.len() == 32);
        let bytes = bytes.context(tr!("The key for the voiceprints is damaged", "Der Schlüssel der Stimmabdrücke ist beschädigt"))?;
        let half = |n: usize| std::array::from_fn(|i| bytes[n + i]);
        Ok(Self { sign: half(0), encrypt: half(16) })
    }

    fn signature(&self, signed: &[u8]) -> Hmac<Sha256> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.sign).expect("any length will do");
        mac.update(signed);
        mac
    }

    pub fn encrypt(&self, data: &[u8]) -> Result<Vec<u8>> {
        let mut iv = [0; 16];
        getrandom::fill(&mut iv).map_err(|e| anyhow!(tr!("no random numbers: {e}", "keine Zufallszahlen: {e}")))?;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        Ok(self.encrypt_with(data, iv, now))
    }

    fn encrypt_with(&self, data: &[u8], iv: [u8; 16], now: u64) -> Vec<u8> {
        let mut token = vec![VERSION];
        token.extend(now.to_be_bytes());
        token.extend(iv);
        token.extend(cbc::Encryptor::<aes::Aes128>::new(&self.encrypt.into(), &iv.into()).encrypt_padded_vec::<Pkcs7>(data));
        let signature = self.signature(&token).finalize().into_bytes();
        token.extend(signature);
        BASE64_URL_SAFE.encode(token).into_bytes()
    }

    /// Fails if the data was encrypted with another key, or changed since.
    pub fn decrypt(&self, token: &[u8]) -> Result<Vec<u8>> {
        let wrong = || anyhow!(tr!("The voiceprints cannot be decrypted: they were encrypted with another key, or are damaged", "Die Stimmabdrücke können nicht entschlüsselt werden: Sie wurden mit einem anderen Schlüssel verschlüsselt oder sind beschädigt"));
        let token = BASE64_URL_SAFE.decode(token).map_err(|_| wrong())?;
        ensure!(token.len() >= HEAD + SIGNATURE && token[0] == VERSION, wrong());
        let (signed, signature) = token.split_at(token.len() - SIGNATURE);
        self.signature(signed).verify_slice(signature).map_err(|_| wrong())?;
        let iv: [u8; 16] = std::array::from_fn(|i| signed[9 + i]);
        cbc::Decryptor::<aes::Aes128>::new(&self.encrypt.into(), &iv.into()).decrypt_padded_vec::<Pkcs7>(&signed[HEAD..]).map_err(|_| wrong())
    }
}

/// The key, if there is one.
pub fn find() -> Result<Option<Cipher>> {
    let mut known = KEY.lock().unwrap_or_else(|e| e.into_inner());
    if known.is_none() {
        let key = match std::env::var(ENV) {
            Ok(key) if !key.is_empty() => Some(key),
            _ => keyring::get().with_context(no_keyring)?,
        };
        *known = key.map(|key| Cipher::new(&key)).transpose()?;
    }
    Ok(known.clone())
}

/// A new key, in the system's keyring.
pub fn create() -> Result<Cipher> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(|e| anyhow!(tr!("no random numbers: {e}", "keine Zufallszahlen: {e}")))?;
    let key = BASE64_URL_SAFE.encode(bytes);
    keyring::set(&key).with_context(no_keyring)?;
    let cipher = Cipher::new(&key)?;
    *KEY.lock().unwrap_or_else(|e| e.into_inner()) = Some(cipher.clone());
    Ok(cipher)
}

fn no_keyring() -> String {
    tr!("The system's keyring, which has the key for the voiceprints, cannot be used (without one, set {ENV})", "Der Schlüsselbund des Systems mit dem Schlüssel der Stimmabdrücke kann nicht verwendet werden (wenn es keinen gibt, {ENV} setzen)")
}

/// Found by the same names as the Python app's `keyring` uses.
#[cfg(all(target_os = "linux", not(test)))]
mod keyring {
    use std::collections::HashMap;

    use anyhow::{Context, Result};
    use secret_service::blocking::{Collection, SecretService};
    use secret_service::EncryptionType;

    use super::{SERVICE, USER};

    fn with<T>(action: impl FnOnce(&Collection) -> Result<T>) -> Result<T> {
        let service = SecretService::connect(EncryptionType::Dh)?;
        let collection = service.get_default_collection()?;
        collection.unlock()?;
        action(&collection)
    }

    pub fn get() -> Result<Option<String>> {
        with(|collection| {
            let found = collection.search_items(HashMap::from([("service", SERVICE), ("username", USER)]))?;
            let Some(item) = found.first() else { return Ok(None) };
            item.unlock()?;
            Ok(Some(String::from_utf8(item.get_secret()?).context("not a key")?))
        })
    }

    pub fn set(key: &str) -> Result<()> {
        with(|collection| {
            let names = HashMap::from([("service", SERVICE), ("username", USER), ("application", "Python keyring library")]);
            collection.create_item(&format!("Password for '{USER}' on '{SERVICE}'"), names, key.as_bytes(), true, "text/plain")?;
            Ok(())
        })
    }
}

#[cfg(all(any(windows, target_os = "macos"), not(test)))]
mod keyring {
    use anyhow::Result;
    use keyring::{Entry, Error};

    use super::{SERVICE, USER};

    /// On Windows the Python app's entry is called like the service, or like this if there is
    /// another one.
    #[cfg(windows)]
    fn entries() -> Result<Vec<Entry>> {
        [SERVICE.to_string(), format!("{USER}@{SERVICE}")].iter().map(|target| Ok(Entry::new_with_target(target, SERVICE, USER)?)).collect()
    }

    #[cfg(target_os = "macos")]
    fn entries() -> Result<Vec<Entry>> {
        Ok(vec![Entry::new(SERVICE, USER)?])
    }

    pub fn get() -> Result<Option<String>> {
        for entry in entries()? {
            match entry.get_password() {
                Ok(key) => return Ok(Some(key)),
                Err(Error::NoEntry) => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(None)
    }

    pub fn set(key: &str) -> Result<()> {
        Ok(entries()?[0].set_password(key)?)
    }
}

/// Tests leave the user's keyring alone.
#[cfg(test)]
mod keyring {
    pub fn get() -> anyhow::Result<Option<String>> {
        Ok(Some(super::tests::KEY.into()))
    }

    pub fn set(_: &str) -> anyhow::Result<()> {
        unreachable!("there is a key")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // From the Fernet specification
    pub const KEY: &str = "cw_0x689RpI-jtRR7oE8h_eQsKImvJapLeSbXpwF4e4=";
    const TOKEN: &str = "gAAAAAAdwJ6wAAECAwQFBgcICQoLDA0ODy021cpGVWKZ_eEwCGM4BLLF_5CV9dOPmrhuVUPgJobwOz7JcbmrR64jVmpU4IwqDA==";

    #[test]
    fn tokens_are_those_of_the_specification() {
        let cipher = Cipher::new(KEY).unwrap();
        assert_eq!(cipher.encrypt_with(b"hello", std::array::from_fn(|i| i as u8), 499_162_800), TOKEN.as_bytes());
        assert_eq!(cipher.decrypt(TOKEN.as_bytes()).unwrap(), b"hello");
        let long = vec![7; 1000];
        assert_eq!(cipher.decrypt(&cipher.encrypt(&long).unwrap()).unwrap(), long);
    }

    #[test]
    fn other_keys_and_changed_data_are_noticed() {
        let cipher = Cipher::new(KEY).unwrap();
        let other = Cipher::new(&BASE64_URL_SAFE.encode([1; 32])).unwrap();
        assert!(other.decrypt(TOKEN.as_bytes()).is_err() && cipher.decrypt(b"abc").is_err() && cipher.decrypt(b"").is_err());
        let mut changed = TOKEN.to_string().into_bytes();
        changed[40] = if changed[40] == b'A' { b'B' } else { b'A' };
        assert!(cipher.decrypt(&changed).is_err());
        assert!(Cipher::new("short").is_err());
    }
}
