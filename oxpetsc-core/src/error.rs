//! Errors as values.
//!
//! Every fallible operation returns [`Result`]. An [`Error`] records where it was raised and the
//! contexts it passed through, so `{:#}` formatting prints a traceback.

use std::fmt;
use std::panic::Location;

/// Result type of fallible oxpetsc operations.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// The class of an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument has a wrong value.
    ArgWrong,
    /// An index, size, or rank is out of range.
    OutOfRange,
    /// Arguments are incompatible with each other.
    Incompatible,
    /// The operation is not supported for these types or this configuration.
    Unsupported,
    /// An option in the options database has an invalid value.
    Options,
    /// The communication library reported an error.
    Comm,
    /// An input or output operation failed.
    Io,
    /// A collective operation failed on another process.
    Remote,
    /// An iterative method did not converge.
    NotConverged,
    /// A factorization met a zero pivot.
    ZeroPivot,
    /// The GPU runtime reported an error.
    Device,
    /// An external library, such as hypre, reported an error.
    Library,
}

impl ErrorKind {
    fn describe(self) -> &'static str {
        match self {
            ErrorKind::ArgWrong => "wrong argument",
            ErrorKind::OutOfRange => "out of range",
            ErrorKind::Incompatible => "incompatible arguments",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::Options => "invalid option",
            ErrorKind::Comm => "communication error",
            ErrorKind::Io => "input/output error",
            ErrorKind::Remote => "failed on another process",
            ErrorKind::NotConverged => "not converged",
            ErrorKind::ZeroPivot => "zero pivot",
            ErrorKind::Device => "device error",
            ErrorKind::Library => "external library error",
        }
    }
}

/// An error, with the place where it was raised and the contexts it passed through.
pub struct Error(Box<Inner>);

struct Inner {
    kind: ErrorKind,
    message: String,
    location: &'static Location<'static>,
    contexts: Vec<(String, &'static Location<'static>)>,
}

impl Error {
    /// Creates an error raised at the caller's location.
    #[track_caller]
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Error(Box::new(Inner {
            kind,
            message: message.into(),
            location: Location::caller(),
            contexts: Vec::new(),
        }))
    }

    /// The class of the error.
    pub fn kind(&self) -> ErrorKind {
        self.0.kind
    }

    /// The message given when the error was raised.
    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// Where the error was raised.
    pub fn location(&self) -> &'static Location<'static> {
        self.0.location
    }

    /// The contexts added while the error propagated, innermost first.
    pub fn contexts(&self) -> impl Iterator<Item = (&str, &'static Location<'static>)> {
        self.0.contexts.iter().map(|(m, l)| (m.as_str(), *l))
    }

    /// Adds a context that describes what the caller was doing.
    #[track_caller]
    pub fn context(mut self, message: impl Into<String>) -> Self {
        self.0.contexts.push((message.into(), Location::caller()));
        self
    }
}

/// `{}` prints the kind and message. `{:#}` also prints where the error was raised and its contexts.
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.0.kind.describe(), self.0.message)?;
        if f.alternate() {
            write!(f, "\n  raised at {}", self.0.location)?;
            for (message, location) in &self.0.contexts {
                write!(f, "\n  {message} (at {location})")?;
            }
        }
        Ok(())
    }
}

/// Prints the full traceback, so that `main() -> Result<()>` reports where an error came from.
impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:#}")
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    #[track_caller]
    fn from(e: std::io::Error) -> Self {
        Error::new(ErrorKind::Io, e.to_string())
    }
}

/// Adds contexts to errors in a [`Result`].
pub trait ResultExt<T> {
    /// Adds a context to the error, if any.
    ///
    /// # Errors
    ///
    /// The error of `self`, with the context added.
    #[track_caller]
    fn context(self, message: impl Into<String>) -> Result<T>;

    /// Adds a context, built only when there is an error.
    ///
    /// # Errors
    ///
    /// The error of `self`, with the context added.
    #[track_caller]
    fn with_context<M: Into<String>>(self, message: impl FnOnce() -> M) -> Result<T>;
}

impl<T> ResultExt<T> for Result<T> {
    #[track_caller]
    fn context(self, message: impl Into<String>) -> Result<T> {
        match self {
            Ok(v) => Ok(v),
            Err(e) => Err(e.context(message)),
        }
    }

    #[track_caller]
    fn with_context<M: Into<String>>(self, message: impl FnOnce() -> M) -> Result<T> {
        match self {
            Ok(v) => Ok(v),
            Err(e) => Err(e.context(message())),
        }
    }
}

/// Returns an error of the given [`ErrorKind`] from the current function.
///
/// ```
/// # use oxpetsc_core::{bail, Result};
/// fn f(n: usize) -> Result<()> {
///     if n > 3 {
///         bail!(OutOfRange, "n = {n} is larger than 3");
///     }
///     Ok(())
/// }
/// assert!(f(4).is_err());
/// ```
#[macro_export]
macro_rules! bail {
    ($kind:ident, $($arg:tt)+) => {
        return ::std::result::Result::Err($crate::Error::new(
            $crate::ErrorKind::$kind,
            ::std::format!($($arg)+),
        ))
    };
}

/// Returns an error of the given [`ErrorKind`] when the condition is false.
///
/// ```
/// # use oxpetsc_core::{ensure, Result};
/// fn f(n: usize) -> Result<()> {
///     ensure!(n <= 3, OutOfRange, "n = {n} is larger than 3");
///     Ok(())
/// }
/// assert!(f(4).is_err());
/// ```
#[macro_export]
macro_rules! ensure {
    ($cond:expr, $kind:ident, $($arg:tt)+) => {
        if !$cond {
            $crate::bail!($kind, $($arg)+);
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inner() -> Result<()> {
        bail!(OutOfRange, "index {} is not in 0..{}", 5, 3)
    }

    #[test]
    fn traceback() {
        let e = inner().context("building the layout").unwrap_err();
        assert_eq!(e.kind(), ErrorKind::OutOfRange);
        assert_eq!(e.to_string(), "out of range: index 5 is not in 0..3");
        let full = format!("{e:#}");
        assert!(full.contains("raised at"), "{full}");
        assert!(full.contains("building the layout (at "), "{full}");
        assert_eq!(e.contexts().count(), 1);
        assert!(e.location().file().ends_with("error.rs"));
    }

    #[test]
    fn ensure_passes_when_true() -> Result<()> {
        ensure!(1 + 1 == 2, ArgWrong, "arithmetic");
        Ok(())
    }
}
