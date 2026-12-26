fn main() {
    println!("cargo:rerun-if-changed=src/rdma_verbs_shim.c");

    if std::env::var_os("CARGO_FEATURE_RDMA").is_none() {
        return;
    }

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" && target_os != "linux" {
        println!(
            "cargo:warning=rlx-driver feature `rdma` is only supported on macOS and Linux (target_os={target_os})"
        );
        return;
    }

    cc::Build::new()
        .file("src/rdma_verbs_shim.c")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .compile("rlx_rdma_verbs_shim");

    match target_os.as_str() {
        "macos" => println!("cargo:rustc-link-lib=rdma"),
        "linux" => println!("cargo:rustc-link-lib=ibverbs"),
        _ => {}
    }
}
