// Credential Manager rejects a blob over 2560 bytes (CRED_MAX_CREDENTIAL_BLOB_SIZE)
// with error 1783. OAuth logins store JWTs well past that, so a long value is
// split across `{target}#1..N` and the main credential holds only the count.
const BLOB_LIMIT: usize = 2560;
const CHUNKED: &str = "\u{1}chunks:";

#[cfg(windows)]
fn chunk_target(target: &str, index: usize) -> String {
    format!("{target}#{index}")
}

/// What to store: the main blob and, for a long value, the chunks after it.
fn layout(key: &[u8]) -> (Vec<u8>, Vec<&[u8]>) {
    if key.len() <= BLOB_LIMIT {
        return (key.to_vec(), Vec::new());
    }
    let chunks: Vec<&[u8]> = key.chunks(BLOB_LIMIT).collect();
    (format!("{CHUNKED}{}", chunks.len()).into_bytes(), chunks)
}

fn chunk_count(main: &[u8]) -> Option<usize> {
    std::str::from_utf8(main)
        .ok()?
        .strip_prefix(CHUNKED)?
        .parse()
        .ok()
}

fn decode(bytes: &[u8]) -> Option<String> {
    std::str::from_utf8(bytes)
        .ok()
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(str::to_string)
}

#[cfg(windows)]
mod store {
    use windows_sys::Win32::{
        Foundation::{ERROR_NOT_FOUND, FILETIME, GetLastError},
        Security::Credentials::{
            CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree,
            CredReadW, CredWriteW,
        },
    };

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn read(target: &str) -> Option<Vec<u8>> {
        let target = wide(target);
        let mut credential: *mut CREDENTIALW = std::ptr::null_mut();
        // SAFETY: `target` is a valid NUL-terminated UTF-16 string; on success
        // `credential` points to a buffer owned by the system until `CredFree`.
        let found = unsafe { CredReadW(target.as_ptr(), CRED_TYPE_GENERIC, 0, &mut credential) };
        if found == 0 || credential.is_null() {
            return None;
        }
        // SAFETY: the system-owned credential and blob are valid until CredFree.
        let blob = unsafe {
            let size = (*credential).CredentialBlobSize as usize;
            let blob = (*credential).CredentialBlob;
            (!blob.is_null() && size > 0).then(|| std::slice::from_raw_parts(blob, size).to_vec())
        };
        // SAFETY: `credential` came from `CredReadW` and is freed exactly once.
        unsafe { CredFree(credential.cast()) };
        blob
    }

    pub fn write(target: &str, account: &str, blob: &[u8]) -> Result<(), u32> {
        let mut target = wide(target);
        let mut user = wide(account);
        let credential = CREDENTIALW {
            Flags: 0,
            Type: CRED_TYPE_GENERIC,
            TargetName: target.as_mut_ptr(),
            Comment: std::ptr::null_mut(),
            LastWritten: FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            },
            CredentialBlobSize: blob.len() as u32,
            CredentialBlob: blob.as_ptr().cast_mut(),
            Persist: CRED_PERSIST_LOCAL_MACHINE,
            AttributeCount: 0,
            Attributes: std::ptr::null_mut(),
            TargetAlias: std::ptr::null_mut(),
            UserName: user.as_mut_ptr(),
        };
        // SAFETY: every pointer in `credential` refers to a live buffer that
        // outlives this call; the system copies the blob before returning.
        if unsafe { CredWriteW(&credential, 0) } == 0 {
            // SAFETY: reads the calling thread's last error value.
            return Err(unsafe { GetLastError() });
        }
        Ok(())
    }

    pub fn delete(target: &str) -> Result<(), u32> {
        let target = wide(target);
        // SAFETY: `target` is a valid NUL-terminated UTF-16 string.
        if unsafe { CredDeleteW(target.as_ptr(), CRED_TYPE_GENERIC, 0) } != 0 {
            return Ok(());
        }
        // SAFETY: reads the calling thread's last error value.
        match unsafe { GetLastError() } {
            ERROR_NOT_FOUND => Ok(()),
            error => Err(error),
        }
    }
}

#[cfg(windows)]
fn stored_chunks(target: &str) -> usize {
    store::read(target)
        .as_deref()
        .and_then(chunk_count)
        .unwrap_or(0)
}

#[cfg(windows)]
pub fn read(service: &str, account: &str) -> Option<String> {
    let target = format!("{service}/{account}");
    let main = store::read(&target)?;
    let Some(count) = chunk_count(&main) else {
        return decode(&main);
    };
    let mut key = Vec::new();
    for index in 1..=count {
        key.extend(store::read(&chunk_target(&target, index))?);
    }
    decode(&key)
}

#[cfg(windows)]
pub fn write(service: &str, account: &str, key: &str) -> Result<(), u32> {
    let target = format!("{service}/{account}");
    let previous = stored_chunks(&target);
    let (main, chunks) = layout(key.as_bytes());
    for (index, chunk) in chunks.iter().enumerate() {
        store::write(&chunk_target(&target, index + 1), account, chunk)?;
    }
    store::write(&target, account, &main)?;
    for index in chunks.len() + 1..=previous {
        let _ = store::delete(&chunk_target(&target, index));
    }
    Ok(())
}

#[cfg(windows)]
pub fn delete(service: &str, account: &str) -> Result<(), u32> {
    let target = format!("{service}/{account}");
    let chunks = stored_chunks(&target);
    store::delete(&target)?;
    for index in 1..=chunks {
        store::delete(&chunk_target(&target, index))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_values_keep_the_single_credential_layout() {
        let (main, chunks) = layout(b"sk-short");
        assert_eq!(main, b"sk-short");
        assert!(chunks.is_empty());
        assert_eq!(chunk_count(&main), None);
    }

    #[test]
    fn long_values_split_under_the_blob_limit_and_rejoin() {
        let key = "é".repeat(3000);
        let (main, chunks) = layout(key.as_bytes());
        assert_eq!(chunk_count(&main), Some(3));
        assert!(main.len() <= BLOB_LIMIT);
        assert!(chunks.iter().all(|chunk| chunk.len() <= BLOB_LIMIT));
        assert_eq!(decode(&chunks.concat()).as_deref(), Some(key.as_str()));
    }

    #[cfg(windows)]
    #[test]
    fn credential_round_trips_and_removal_is_idempotent() {
        let service = "com.capwise.test";
        for (name, key) in [
            ("short", "synthetic-credential".to_string()),
            ("long", "x".repeat(6000)),
        ] {
            let account = format!("tts.doubao.test.{name}.{}", std::process::id());
            write(service, &account, &key).unwrap();
            assert_eq!(read(service, &account).as_deref(), Some(key.as_str()));
            write(service, &account, "shorter").unwrap();
            assert_eq!(read(service, &account).as_deref(), Some("shorter"));
            let target = format!("{service}/{account}");
            assert!(store::read(&chunk_target(&target, 1)).is_none());
            write(service, &account, &key).unwrap();
            delete(service, &account).unwrap();
            assert_eq!(read(service, &account), None);
            assert!(store::read(&chunk_target(&target, 1)).is_none());
            delete(service, &account).unwrap();
        }
    }
}
