//! Number formatting as in C's `printf`, so oxpetsc output can be compared with PETSc's.

/// Formats `x` like C's `%.{prec}e`, for example `1.500000e-05`.
pub fn fmt_e(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return non_finite(x);
    }
    let s = format!("{x:.prec$e}");
    let (mantissa, exponent) = s
        .split_once('e')
        .expect("Rust `e` formatting has an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("Rust `e` formatting has an integer exponent");
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// Formats `x` like C's `%g`: six significant digits, without trailing zeros.
pub fn fmt_g(x: f64) -> String {
    fmt_g_prec(x, 6)
}

/// Formats `x` like C's `%.{prec}g`: `prec` significant digits, without trailing zeros.
pub fn fmt_g_prec(x: f64, prec: usize) -> String {
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let precision = prec.max(1) as i32;
    if !x.is_finite() {
        return non_finite(x);
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    let rounded = format!("{x:.*e}", (precision - 1) as usize);
    let exponent: i32 = rounded
        .split_once('e')
        .expect("exponent")
        .1
        .parse()
        .expect("integer exponent");
    if !(-4..precision).contains(&exponent) {
        let e = fmt_e(x, (precision - 1) as usize);
        let (mantissa, exp) = e.split_once('e').expect("exponent");
        format!("{}e{exp}", strip_zeros(mantissa))
    } else {
        let decimals = (precision - 1 - exponent) as usize;
        strip_zeros(&format!("{x:.decimals$}")).to_owned()
    }
}

/// Formats `x` like PETSc's `%g`, which is C's `%g` with a decimal point added when the result has
/// neither a point nor an exponent, for example `1.` for one.
pub fn fmt_g_point(x: f64) -> String {
    let mut s = fmt_g(x);
    if !s.contains(['.', 'e']) {
        s.push('.');
    }
    s
}

fn strip_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

fn non_finite(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x > 0.0 {
        "inf".into()
    } else {
        "-inf".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn like_printf() {
        assert_eq!(fmt_e(0.00015, 6), "1.500000e-04");
        assert_eq!(fmt_e(12345.678, 12), "1.234567800000e+04");
        assert_eq!(fmt_e(-2.0, 2), "-2.00e+00");
        assert_eq!(fmt_e(1e-120, 1), "1.0e-120");
        assert_eq!(fmt_g(1.49751e-05), "1.49751e-05");
        assert_eq!(fmt_g(0.000123456789), "0.000123457");
        assert_eq!(fmt_g(100000.0), "100000");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g(2.5), "2.5");
        assert_eq!(fmt_g(0.0), "0");
        assert_eq!(fmt_g(f64::NAN), "nan");
        assert_eq!(fmt_g(999999.5), "1e+06");
        assert_eq!(fmt_g_prec(0.0150146, 3), "0.015");
        assert_eq!(fmt_g_prec(0.0015, 4), "0.0015");
        assert_eq!(fmt_g_prec(12345.0, 3), "1.23e+04");
        assert_eq!(fmt_g_point(1.0), "1.");
        assert_eq!(fmt_g_point(0.0625), "0.0625");
        assert_eq!(fmt_g_point(1e10), "1e+10");
    }
}
