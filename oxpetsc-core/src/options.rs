//! The options database.
//!
//! Options configure objects at run time, as in PETSc: `-ksp_type gmres -ksp_rtol 1e-8`. Keys are
//! case-insensitive. An object reads its options through a prefix, so `-sub_ksp_type` configures
//! the object whose prefix is `sub_`. Later settings of a key override earlier ones.
//!
//! Objects declare each option once, where they read it, with [`Options::read`]: the key, the
//! default, and a description. The database records these declarations ([`OptionInfo`]). They
//! drive `-help`, which prints each option as it is read, the options tables in the documentation
//! ([`Options::table`]), and the suggestions for misspelled options ([`Options::suggestion`]).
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
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// A database of options, shared by all objects of a program. It is safe to use from several threads.
/// Clones share the database, so an object can keep one to read options when it sets up.
#[derive(Clone, Default)]
pub struct Options {
    db: Arc<Mutex<Db>>,
}

#[derive(Default)]
struct Db {
    entries: BTreeMap<String, Entry>,
    positional: Vec<String>,
    known: Vec<OptionInfo>,
    section: String,
    print_help: bool,
    printed_section: Option<String>,
}

/// An option that an object reads, as declared with [`Options::read`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptionInfo {
    /// The object that reads it, as set by [`Options::section`], for example `Krylov solver (KSP)`.
    pub section: String,
    /// The key with its prefix, without the leading `-`.
    pub name: String,
    /// The values it takes, from [`FromOption::kind`], for example `real` or `(cg|gmres)`.
    pub kind: String,
    /// The value it has when not given.
    pub default: String,
    /// What it sets.
    pub help: String,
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

    /// Reads an option that an object declares: `key`, the value `default` it has when not
    /// given, and a description `help`. The declaration is recorded for `-help`, the options
    /// tables, and suggestions.
    ///
    /// # Errors
    ///
    /// As [`Options::get`].
    #[track_caller]
    pub fn read<T: FromOption>(&self, key: &str, default: T, help: &str) -> Result<T> {
        let shown = default.to_option();
        let value = self.get::<T>(key)?.unwrap_or(default);
        self.declare(key, T::kind(), shown, help, value.to_option());
        Ok(value)
    }

    /// Reads an option without a default value, as [`Options::read`]. `default` says what
    /// happens when it is not given, for example `ilu on one process`.
    ///
    /// # Errors
    ///
    /// As [`Options::get`].
    #[track_caller]
    pub fn read_optional<T: FromOption>(
        &self,
        key: &str,
        default: &str,
        help: &str,
    ) -> Result<Option<T>> {
        let value = self.get::<T>(key)?;
        let current = value
            .as_ref()
            .map_or_else(|| default.to_owned(), T::to_option);
        self.declare(key, T::kind(), default.to_owned(), help, current);
        Ok(value)
    }

    /// Starts the options of an object, such as `Krylov solver (KSP)`. Later declarations belong
    /// to it.
    pub fn section(&self, title: &str) {
        self.lock().section = title.to_owned();
    }

    /// Makes [`Options::read`] print each option the first time it is read, as `-help` does.
    /// [`Env`](crate::Env) turns this on for `-help` on rank 0.
    pub fn set_print_help(&self, on: bool) {
        self.lock().print_help = on;
    }

    fn declare(&self, key: &str, kind: String, default: String, help: &str, current: String) {
        let mut db = self.lock();
        let name = normalize(key);
        if db.known.iter().any(|k| k.name == name) {
            return;
        }
        if db.print_help {
            if db.printed_section.as_ref() != Some(&db.section) {
                println!("{} options:", db.section);
                db.printed_section = Some(db.section.clone());
            }
            let kind = if kind.starts_with('(') {
                kind.clone()
            } else {
                format!("({kind})")
            };
            println!("  -{name} <{current}>: {help} {kind}");
        }
        let section = db.section.clone();
        db.known.push(OptionInfo {
            section,
            name,
            kind,
            default,
            help: help.to_owned(),
        });
    }

    /// The options declared so far, in the order they were first read.
    pub fn known(&self) -> Vec<OptionInfo> {
        self.lock().known.clone()
    }

    /// A Markdown table of the declared options of the given sections, under the heading
    /// `# Options`, for the documentation of the objects that read them.
    pub fn table(&self, sections: &[&str]) -> String {
        let mut out = String::from("# Options\n");
        for &section in sections {
            out.push_str(&format!(
                "\n{section}:\n\n| Option | Values | Default | Description |\n| --- | --- | --- | --- |\n"
            ));
            for k in self.known().iter().filter(|k| k.section == section) {
                let escape = |s: &str| s.replace('|', "\\|");
                out.push_str(&format!(
                    "| `-{}` | `{}` | `{}` | {} |\n",
                    k.name,
                    escape(&k.kind),
                    escape(&k.default),
                    escape(&k.help)
                ));
            }
        }
        out
    }

    /// The declared option closest to `key` in spelling, if one is close, for messages about
    /// misspelled options.
    pub fn suggestion(&self, key: &str) -> Option<String> {
        let key = normalize(key);
        let limit = (key.len() / 4).clamp(1, 3);
        self.lock()
            .known
            .iter()
            .map(|k| (edit_distance(&key, &k.name), &k.name))
            .filter(|&(d, _)| d <= limit)
            .min_by_key(|&(d, _)| d)
            .map(|(_, name)| format!("-{name}"))
    }

    /// Whether an option whose key starts with `prefix` is set. Does not mark options as used.
    pub fn has_prefix(&self, prefix: &str) -> bool {
        let prefix = normalize(prefix);
        self.lock()
            .entries
            .range(prefix.clone()..)
            .next()
            .is_some_and(|(k, _)| k.starts_with(&prefix))
    }

    /// The keys of the options that were set but never read.
    pub fn unused_keys(&self) -> Vec<String> {
        self.lock()
            .entries
            .iter()
            .filter(|(_, e)| !e.used)
            .map(|(k, _)| k.clone())
            .collect()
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

    /// The database.
    pub fn options(&self) -> &'a Options {
        self.options
    }

    /// Whether an option whose key starts with this view's prefix and `prefix` is set, as
    /// [`Options::has_prefix`].
    pub fn has_prefix(&self, prefix: &str) -> bool {
        self.options.has_prefix(&self.key(prefix))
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

    /// Reads and declares the option `prefix` + `key`, as [`Options::read`].
    ///
    /// # Errors
    ///
    /// As [`Options::get`].
    #[track_caller]
    pub fn read<T: FromOption>(&self, key: &str, default: T, help: &str) -> Result<T> {
        self.options.read(&self.key(key), default, help)
    }

    /// Reads and declares the option `prefix` + `key` without a default value, as
    /// [`Options::read_optional`].
    ///
    /// # Errors
    ///
    /// As [`Options::get`].
    #[track_caller]
    pub fn read_optional<T: FromOption>(
        &self,
        key: &str,
        default: &str,
        help: &str,
    ) -> Result<Option<T>> {
        self.options.read_optional(&self.key(key), default, help)
    }

    /// Starts the options of an object, as [`Options::section`].
    pub fn section(&self, title: &str) {
        self.options.section(title);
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

/// The number of single-character insertions, deletions, substitutions, and swaps of neighbors
/// that turn `a` into `b`.
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, v) in d[0].iter_mut().enumerate() {
        *v = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

fn is_key(arg: &str) -> bool {
    let mut chars = arg.chars();
    chars.next() == Some('-')
        && chars
            .next()
            .is_some_and(|c| !(c.is_ascii_digit() || c == '.'))
}

/// Types that an option value can be parsed into. Enumerations implement it with
/// [`option_choices!`](crate::option_choices).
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

    /// The values the type takes, for `-help` and the options tables: `bool`, `int`, `real`,
    /// `string`, or the choices as `(a|b|c)`.
    fn kind() -> String;

    /// The value written as an option value, which [`FromOption::parse_option`] reads back.
    fn to_option(&self) -> String;
}

/// Implements [`FromOption`] for an enumeration from its option names, as
/// `option_choices!(KspType { "cg" => KspType::Cg, "gmres" => KspType::Gmres })`. The first name
/// of a value is the one written. The enumeration must be `Copy` and `PartialEq`.
#[macro_export]
macro_rules! option_choices {
    ($t:ty { $($name:literal => $value:expr),+ $(,)? }) => {
        impl $crate::FromOption for $t {
            fn parse_option(value: &str) -> ::std::result::Result<Self, ::std::string::String> {
                $crate::options::parse_choice(value, &[$(($name, $value)),+])
            }
            fn kind() -> ::std::string::String {
                ::std::format!("({})", [$($name),+].join("|"))
            }
            fn to_option(&self) -> ::std::string::String {
                [$(($name, $value)),+]
                    .iter()
                    .find(|(_, v)| v == self)
                    .map_or_else(::std::string::String::new, |(name, _)| (*name).to_owned())
            }
        }
    };
}

impl FromOption for bool {
    fn from_flag() -> Option<Self> {
        Some(true)
    }

    fn kind() -> String {
        "bool".to_owned()
    }

    fn to_option(&self) -> String {
        self.to_string()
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
    ($kind:literal, $show:ident; $($t:ty),*) => {$(
        impl FromOption for $t {
            fn parse_option(value: &str) -> std::result::Result<Self, String> {
                value.parse().map_err(|e| format!("expected {}: {e}", stringify!($t)))
            }
            fn kind() -> String {
                $kind.to_owned()
            }
            fn to_option(&self) -> String {
                $show(*self as f64, self.to_string())
            }
        }
    )*};
}

fn show_int(_: f64, s: String) -> String {
    s
}

fn show_real(v: f64, _: String) -> String {
    crate::cfmt::fmt_g(v)
}

from_str_option!("int", show_int; i32, i64, u32, u64, usize);
from_str_option!("real", show_real; f32, f64);

impl FromOption for String {
    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        Ok(value.to_owned())
    }

    fn kind() -> String {
        "string".to_owned()
    }

    fn to_option(&self) -> String {
        self.clone()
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

    fn kind() -> String {
        format!("list of {}", T::kind())
    }

    fn to_option(&self) -> String {
        self.iter().map(T::to_option).collect::<Vec<_>>().join(",")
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
