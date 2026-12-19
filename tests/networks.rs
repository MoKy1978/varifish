//! The downloader must pin exactly the networks the engine loads by default.

use std::collections::BTreeMap;
use varifish::evaluate;
use varifish::nnue::{antichess, atomic, crazyhouse, threecheck};

#[test]
fn manifest_pins_each_variants_default_network() {
    let mut defaults = BTreeMap::from([
        ("chess", evaluate::EVAL_FILE_DEFAULT_NAME),
        ("atomic", atomic::EVAL_FILE_DEFAULT_NAME),
        ("3check", threecheck::EVAL_FILE_DEFAULT_NAME),
        ("crazyhouse", crazyhouse::EVAL_FILE_DEFAULT_NAME),
        ("antichess", antichess::EVAL_FILE_DEFAULT_NAME),
    ]);
    for line in include_str!("../data/networks.txt").lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let fields: Vec<_> = line.split_whitespace().collect();
        let [game, name, sha256, url] = fields[..] else {
            panic!("invalid network entry: {line}");
        };
        assert_eq!(defaults.remove(game), Some(name), "{game}");
        assert_eq!(sha256.len(), 64, "{game}");
        assert!(sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{game}");
        assert_eq!(name, format!("{game}-{}.nnue", &sha256[..12]));
        assert_eq!(
            url,
            format!("https://github.com/aiorla/varifish/releases/download/networks/{name}")
        );
    }
    assert!(defaults.is_empty(), "missing networks: {defaults:?}");
}
