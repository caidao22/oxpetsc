//! Checks options, logging, and finalization. Run it with any number of processes.
//!
//! It prints the `-log_view` summary and warns about the unused option `-unused_option x`.

use oxpetsc::log::{self, Event};
use oxpetsc::{Env, Result};

fn main() -> Result<()> {
    let env = Env::builder()
        .args([
            "-log_view",
            "-check_int",
            "42",
            "-check_list",
            "1,2,3",
            "-check_flag",
            "-sub_check_real",
            "-2.5",
            "-unused_option",
            "x",
        ])
        .init()?;
    let options = env.options();
    assert_eq!(options.get::<i64>("check_int")?, Some(42));
    assert_eq!(options.get::<Vec<i32>>("check_list")?, Some(vec![1, 2, 3]));
    assert_eq!(options.get::<bool>("check_flag")?, Some(true));
    assert_eq!(
        options.with_prefix("sub_").get::<f64>("check_real")?,
        Some(-2.5)
    );
    assert!(log::is_enabled());

    let work = Event::register("CheckWork");
    for _ in 0..3 {
        let _timing = work.begin();
        log::add_flops(1e6);
    }
    env.finalize()
}
