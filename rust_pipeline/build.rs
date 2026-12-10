// Builds the C++ TensorRT shim only when the `trt` feature is on (i.e. on the Jetson).
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shim/trt_shim.cpp");
    println!("cargo:rerun-if-changed=shim/preproc.cu");
    if std::env::var("CARGO_FEATURE_TRT").is_err() {
        return;
    }
    let out = std::env::var("OUT_DIR").unwrap();
    let obj = format!("{out}/trt_shim.o");
    let lib = format!("{out}/libvp_trt.a");
    let ok = Command::new("g++")
        .args(["-O2", "-fPIC", "-std=c++14", "-I/usr/local/cuda/include", "-c", "shim/trt_shim.cpp", "-o", &obj])
        .status().expect("g++ not found").success();
    assert!(ok, "compiling trt_shim.cpp failed");
    let cu = format!("{out}/preproc.o");
    let ok = Command::new("/usr/local/cuda/bin/nvcc")
        .args(["-O2", "-arch=sm_53", "-Xcompiler", "-fPIC", "-c", "shim/preproc.cu", "-o", &cu])
        .status().expect("nvcc not found").success();
    assert!(ok, "compiling preproc.cu failed");
    assert!(Command::new("ar").args(["crs", &lib, &obj, &cu]).status().unwrap().success(), "ar failed");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-lib=static=vp_trt");
    println!("cargo:rustc-link-lib=nvinfer");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
