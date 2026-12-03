//! The options database.
//!
//! Options configure objects at run time, as in PETSc: `-ksp_type gmres -ksp_rtol 1e-8`. Keys are
//! case-insensitive. An object reads its options through a prefix, so `-sub_ksp_type` configures
//! the object whose prefix is `sub_`. Later settings of a key override earlier ones.
//!
//! ```
//! use oxpetsc_core::Options;
//!
//! let options = Options::new();
//! options.parse_str("-ksp_rtol 1e-8 -sub_ksp_type cg -monitor");
//! assert_eq!(options.get::<f64>("ksp_rtol").unwrap(), Some(1e-8));
//! assert_eq!(options.with_prefix("sub_").get::<String>("ksp_type").unwrap().as_deref(), Some("cg"));
//! assert_eq!(options.get::<bool>("monitor").unwrap(), Some(true));
//! ```

use crate::{Error, ErrorKind, Result};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// A database of options, shared by all objects of a program. It is safe to use from several threads.
#[derive(Default)]
pub struct Options {
    db: Mutex<Db>,
}

#[derive(Default)]
struct Db {
    entries: BTreeMap<String, Entry>,
    positional: Vec<String>,
}

struct Entry {
    value: Option<String>,
    used: bool,
}

impl Db {
    fn insert(&mut self, key: String, value: Option<String>) {
        self.entries.insert(key, Entry { value, used: false });
    }
}

impl Options {
    /// Creates an empty database.
    pub fn new() -> Options {
        Options::default()
    }

    /// Parses command-line arguments, not including the program name.
    ///
    /// `-key value` sets a value, and `-key` followed by another key or by nothing sets a flag. A
    /// token that starts with `-` and then a digit or `.` is a value, so `-shift -1` works.
    /// Tokens that belong to no key are kept as positional arguments.
    pub fn parse_args<I, S>(&self, args: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut db = self.lock();
        let mut pending: Option<String> = None;
        for arg in args {
            let arg = arg.as_ref();
            if is_key(arg) {
                if let Some(key) = pending.replace(normalize(arg)) {
                    db.insert(key, None);
                }
            } else if let Some(key) = pending.take() {
                db.insert(key, Some(arg.to_owned()));
            } else {
                db.positional.push(arg.to_owned());
            }
        }
        if let Some(key) = pending {
            db.insert(key, None);
        }
    }

    /// Parses options separated by whitespace, as in the `OXPETSC_OPTIONS` environment variable.
    pub fn parse_str(&self, options: &str) {
        self.parse_args(options.split_whitespace());
    }

    /// Sets an option. A `value` of `None` sets a flag.
    pub fn set(&self, key: &str, value: Option<&str>) {
        self.lock().insert(normalize(key), value.map(str::to_owned));
    }

    /// Removes an option.
    pub fn remove(&self, key: &str) {
        self.lock().entries.remove(&normalize(key));
    }

    /// Reads an option. Returns `None` when the option is not set.
    ///
    /// Reading marks the option as used.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Options`] if the value does not parse as `T`, or if the option has no value
    /// and `T` needs one.
    #[track_caller]
    pub fn get<T: FromOption>(&self, key: &str) -> Result<Option<T>> {
        let key = normalize(key);
        let value = match self.lock().entries.get_mut(&key) {
            None => return Ok(None),
            Some(entry) => {
                entry.used = true;
                entry.value.clone()
            }
        };
        let parsed = match &value {
            None => T::from_flag().ok_or_else(|| "a value is required".to_owned()),
            Some(v) => T::parse_option(v),
        };
        match parsed {
            Ok(v) => Ok(Some(v)),
            Err(why) => Err(Error::new(
                ErrorKind::Options,
                match value {
                    None => format!("option -{key}: {why}"),
                    Some(v) => format!("option -{key} {v}: {why}"),
                },
            )),
        }
    }

    /// Reads an option, or returns `default` when it is not set.
    ///
    /// # Errors
    ///
    /// As [`Options::get`].
    #[track_caller]
    pub fn get_or<T: FromOption>(&self, key: &str, default: T) -> Result<T> {
        Ok(self.get(key)?.unwrap_or(default))
    }

    /// Returns whether an option is set, and marks it as used.
    pub fn contains(&self, key: &str) -> bool {
        match self.lock().entries.get_mut(&normalize(key)) {
            None => false,
            Some(entry) => {
                entry.used = true;
                true
            }
        }
    }

    /// A view that adds `prefix` to every key.
    pub fn with_prefix(&self, prefix: &str) -> Prefixed<'_> {
        Prefixed {
            options: self,
            prefix: normalize(prefix),
        }
    }

    /// The options that were set but never read, formatted as on the command line.
    pub fn unused(&self) -> Vec<String> {
        self.lock()
            .entries
            .iter()
            .filter(|(_, e)| !e.used)
            .map(|(k, e)| match &e.value {
                None => format!("-{k}"),
                Some(v) => format!("-{k} {v}"),
            })
            .collect()
    }

    /// The arguments that belong to no key, in order.
    pub fn positional(&self) -> Vec<String> {
        self.lock().positional.clone()
    }

    fn lock(&self) -> MutexGuard<'_, Db> {
        self.db.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A view of an [`Options`] database that adds a prefix to every key.
#[derive(Clone, Debug)]
pub struct Prefixed<'a> {
    options: &'a Options,
    prefix: String,
}

impl<'a> Prefixed<'a> {
    /// The prefix, without a leading `-`.
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// A view that adds `prefix` after this view's prefix, as in `-sub_pc_type`.
    pub fn with_prefix(&self, prefix: &str) -> Prefixed<'a> {
        Prefixed {
            options: self.options,
            prefix: format!("{}{}", self.prefix, normalize(prefix)),
        }
    }

    /// Reads the option `prefix` + `key`.
    ///
    /// # Errors
    ///
    /// As [`Options::get`].
    #[track_caller]
    pub fn get<T: FromOption>(&self, key: &str) -> Result<Option<T>> {
        self.options.get(&self.key(key))
    }

    /// Reads the option `prefix` + `key`, or returns `default`.
    ///
    /// # Errors
    ///
    /// As [`Options::get`].
    #[track_caller]
    pub fn get_or<T: FromOption>(&self, key: &str, default: T) -> Result<T> {
        self.options.get_or(&self.key(key), default)
    }

    /// Returns whether the option `prefix` + `key` is set, and marks it as used.
    pub fn contains(&self, key: &str) -> bool {
        self.options.contains(&self.key(key))
    }

    fn key(&self, key: &str) -> String {
        format!("{}{}", self.prefix, normalize(key))
    }
}

impl std::fmt::Debug for Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let db = self.lock();
        f.debug_map()
            .entries(db.entries.iter().map(|(k, e)| (k, &e.value)))
            .finish()
    }
}

fn normalize(key: &str) -> String {
    key.trim_start_matches('-').to_ascii_lowercase()
}

fn is_key(arg: &str) -> bool {
    let mut chars = arg.chars();
    chars.next() == Some('-')
        && chars
            .next()
            .is_some_and(|c| !(c.is_ascii_digit() || c == '.'))
}

/// Types that an option value can be parsed into.
pub trait FromOption: Sized {
    /// The value of an option given without a value, if this type has one.
    fn from_flag() -> Option<Self> {
        None
    }

    /// Parses an option value.
    ///
    /// # Errors
    ///
    /// A message that says what was expected, if `value` does not parse.
    fn parse_option(value: &str) -> std::result::Result<Self, String>;
}

impl FromOption for bool {
    fn from_flag() -> Option<Self> {
        Some(true)
    }

    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        parse_choice(
            value,
            &[
                ("true", true),
                ("false", false),
                ("1", true),
                ("0", false),
                ("yes", true),
                ("no", false),
                ("on", true),
                ("off", false),
            ],
        )
    }
}

macro_rules! from_str_option {
    ($($t:ty),*) => {$(
        impl FromOption for $t {
            fn parse_option(value: &str) -> std::result::Result<Self, String> {
                value.parse().map_err(|e| format!("expected {}: {e}", stringify!($t)))
            }
        }
    )*};
}

from_str_option!(i32, i64, u32, u64, usize, f32, f64);

impl FromOption for String {
    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        Ok(value.to_owned())
    }
}

/// A comma-separated list, such as `-levels 1,2,4`.
impl<T: FromOption> FromOption for Vec<T> {
    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        if value.is_empty() {
            return Ok(Vec::new());
        }
        value
            .split(',')
            .map(|item| T::parse_option(item.trim()))
            .collect()
    }
}

/// Parses `value` as one of the named choices, ignoring case.
///
/// [`FromOption`] implementations for enumerations use this. The error lists the choices in the
/// form `(a|b|c)`.
///
/// # Errors
///
/// A message that lists the choices, if `value` is none of them.
pub fn parse_choice<T: Copy>(value: &str, choices: &[(&str, T)]) -> std::result::Result<T, String> {
    choices
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(value))
        .map(|&(_, v)| v)
        .ok_or_else(|| {
            let names: Vec<&str> = choices.iter().map(|&(name, _)| name).collect();
            format!("expected ({})", names.join("|"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_read() -> Result<()> {
        let o = Options::new();
        o.parse_args([
            "input.dat",
            "-n",
            "10",
            "-flag",
            "-shift",
            "-1.5",
            "-Name",
            "Abc",
            "-levels",
            "1,2,4",
        ]);
        assert_eq!(o.get::<i32>("n")?, Some(10));
        assert_eq!(o.get::<bool>("flag")?, Some(true));
        assert_eq!(o.get::<f64>("-shift")?, Some(-1.5));
        assert_eq!(o.get::<String>("name")?.as_deref(), Some("Abc"));
        assert_eq!(o.get::<Vec<usize>>("levels")?, Some(vec![1, 2, 4]));
        assert_eq!(o.get::<i32>("missing")?, None);
        assert_eq!(o.get_or("missing", 7)?, 7);
        assert_eq!(o.positional(), ["input.dat"]);
        assert!(o.unused().is_empty());
        Ok(())
    }

    #[test]
    fn override_prefix_and_unused() -> Result<()> {
        let o = Options::new();
        o.parse_str("-ksp_type cg -sub_ksp_type gmres -ksp_type bcgs -typo 1");
        o.set("trailing_flag", None);
        assert_eq!(o.get::<String>("ksp_type")?.as_deref(), Some("bcgs"));
        let sub = o.with_prefix("-sub_");
        assert_eq!(sub.prefix(), "sub_");
        assert_eq!(sub.get::<String>("ksp_type")?.as_deref(), Some("gmres"));
        assert!(o.contains("trailing_flag"));
        assert_eq!(o.unused(), ["-typo 1"]);
        o.remove("typo");
        assert!(o.unused().is_empty());
        Ok(())
    }

    #[test]
    fn invalid_values() {
        let o = Options::new();
        o.parse_str("-n abc -flag -on maybe");
        let e = o.get::<i32>("n").unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Options);
        assert!(
            e.message().starts_with("option -n abc: expected i32"),
            "{}",
            e.message()
        );
        assert_eq!(
            o.get::<i32>("flag").unwrap_err().message(),
            "option -flag: a value is required"
        );
        let e = o.get::<bool>("on").unwrap_err();
        assert!(
            e.message()
                .ends_with("expected (true|false|1|0|yes|no|on|off)"),
            "{}",
            e.message()
        );
    }

    #[test]
    fn choices() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Norm {
            Two,
            Max,
        }
        let choices = [("2", Norm::Two), ("max", Norm::Max)];
        assert_eq!(parse_choice("MAX", &choices), Ok(Norm::Max));
        assert_eq!(
            parse_choice("1", &choices),
            Err("expected (2|max)".to_owned())
        );
    }
}
