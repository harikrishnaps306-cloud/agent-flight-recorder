fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=AFR_HOOK_BRIDGE_DIR");

    if std::env::var("CARGO_FEATURE_LINK_HOOK_BRIDGE").is_ok() {
        let dir = std::env::var("AFR_HOOK_BRIDGE_DIR")
            .unwrap_or_else(|_| "../hook_bridge/build".to_string());
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=dylib=afr_hook_bridge");
    }
}
