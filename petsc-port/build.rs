fn main() {
    let lib_dir = std::env::var("DEP_PETSC_LIBDIR").expect("petsc-sys sets DEP_PETSC_LIBDIR");
    println!("cargo::rustc-link-arg=-Wl,-rpath,{lib_dir}");
    // Calls between ported functions stay in Rust, even where libpetsc is first in the lookup scope.
    println!("cargo::rustc-cdylib-link-arg=-Wl,-Bsymbolic-functions");
}
