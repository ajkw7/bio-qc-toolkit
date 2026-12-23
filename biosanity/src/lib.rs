/// `println!` that discards output when stdout has been closed (e.g. `biosanity ... | head`)
/// instead of panicking, so later file outputs and `--fail-on` exit codes still happen.
#[macro_export]
macro_rules! outln {
    ($($arg:tt)*) => {
        $crate::util::stdout_line(::std::format_args!($($arg)*))
    };
}

pub mod demo;
pub mod dose;
pub mod expr;
pub mod geno;
pub mod pdb;
pub mod report;
pub mod util;
