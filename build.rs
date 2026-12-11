use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=engine/include/freaky_engine.h");
    println!("cargo:rerun-if-changed=engine/src/simd_kernels.hpp");
    println!("cargo:rerun-if-changed=engine/src/simd_kernels.cpp");
    println!("cargo:rerun-if-changed=engine/src/gguf_loader.hpp");
    println!("cargo:rerun-if-changed=engine/src/gguf_loader.cpp");
    println!("cargo:rerun-if-changed=engine/src/transformer_engine.hpp");
    println!("cargo:rerun-if-changed=engine/src/transformer_engine.cpp");
    println!("cargo:rerun-if-changed=engine/src/basil_engine.hpp");
    println!("cargo:rerun-if-changed=engine/src/basil_engine.cpp");
    println!("cargo:rerun-if-changed=engine/src/freaky_c_api.cpp");
    println!("cargo:rerun-if-env-changed=FREAKY_SANITIZE");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .include("engine/include")
        .include("engine/src")
        .file("engine/src/simd_kernels.cpp")
        .file("engine/src/gguf_loader.cpp")
        .file("engine/src/transformer_engine.cpp")
        .file("engine/src/basil_engine.cpp")
        .file("engine/src/freaky_c_api.cpp")
        .flag("-std=c++20")
        .flag("-O3")
        .flag("-ffast-math")
        .flag("-fno-finite-math-only")
        .flag("-funroll-loops")
        .flag("-fopenmp")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-parameter");

    // Tune for native Zen 3 / x86_64 AVX2+FMA+F16C unless FREAKY_PORTABLE=1
    let portable = env::var("FREAKY_PORTABLE").unwrap_or_default() == "1";
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if arch == "x86_64" {
        if portable {
            build.flag("-mavx2").flag("-mfma").flag("-mf16c");
        } else {
            build.flag("-march=native");
        }
    }

    // Opt-in debugging build, e.g. FREAKY_SANITIZE=address,undefined: instruments the
    // engine and links the sanitizer runtimes into every Rust binary. Use a separate
    // CARGO_TARGET_DIR; unset, the flags above are the whole build.
    let sanitize = env::var("FREAKY_SANITIZE").unwrap_or_default();
    if !sanitize.is_empty() {
        let kinds: Vec<&str> = sanitize.split(',').collect();
        let known = kinds.iter().all(|k| matches!(*k, "address" | "undefined" | "leak" | "thread"));
        assert!(known, "FREAKY_SANITIZE takes a comma list of address, undefined, leak, thread; got {sanitize:?}");
        build
            .flag(&format!("-fsanitize={sanitize}"))
            .flag("-fno-omit-frame-pointer")
            .flag("-g");
        // rustc links with -nodefaultlibs, so the runtimes are named here. Run the binaries
        // with ASAN_OPTIONS=verify_asan_link_order=0.
        for kind in &kinds {
            let runtime = match *kind {
                "address" => "asan",
                "undefined" => "ubsan",
                "leak" => "lsan",
                _ => "tsan",
            };
            println!("cargo:rustc-link-lib={runtime}");
        }
    }

    build.compile("freaky_engine");

    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-lib=m");

    // Ensure out dir exists for sanity
    let _out = PathBuf::from(env::var("OUT_DIR").unwrap());
}
