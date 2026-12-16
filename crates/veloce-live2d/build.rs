use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let sdk_root = env::var_os("CUBISM_SDK_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"D:\CubismSdk\CubismSdkForNative-5-r.5"));

    let core = sdk_root.join("Core");
    let include = core.join("include");
    let library_dir = core.join("dll/windows/x86_64");

    let header = include.join("Live2DCubismCore.h");
    let library = library_dir.join("Live2DCubismCore.lib");
    let dll = library_dir.join("Live2DCubismCore.dll");

    for path in [&header, &library, &dll] {
        if !path.exists() {
            panic!("Cubism SDK file not found: {}", path.display());
        }
    }

    println!("cargo:rerun-if-env-changed=CUBISM_SDK_ROOT");
    println!("cargo:rerun-if-changed=src/bridge.cpp");
    println!("cargo:rerun-if-changed=build.rs");

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .define("CSM_CORE_WIN32_DLL", None)
        .include(&include)
        .file("src/bridge.cpp")
        .compile("veloce_cubism_bridge");

    println!("cargo:rustc-link-search=native={}", library_dir.display());
    println!("cargo:rustc-link-lib=dylib=Live2DCubismCore");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR missing"));

    let profile = env::var("PROFILE").expect("PROFILE missing");

    let profile_dir = out_dir
        .ancestors()
        .find(|path| path.file_name().and_then(|name| name.to_str()) == Some(profile.as_str()))
        .expect("Could not locate Cargo profile directory");

    let destinations = [
        profile_dir.to_path_buf(),
        profile_dir.join("deps"),
        profile_dir.join("examples"),
    ];

    for destination in destinations {
        fs::create_dir_all(&destination).expect("Could not create DLL destination directory");

        fs::copy(&dll, destination.join("Live2DCubismCore.dll"))
            .expect("Could not copy Cubism Core DLL");
    }

    println!("cargo:warning=Cubism Core DLL deployment configured");
}
