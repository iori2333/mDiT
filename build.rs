use flate2::write::GzEncoder;
use flate2::Compression;
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn find_cuda_root() -> PathBuf {
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(v) = env::var(var) {
            let p = PathBuf::from(v);
            if p.is_dir() {
                return p;
            }
        }
    }
    if cfg!(target_os = "windows") {
        let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = std::fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            if let Some(last) = dirs.pop() {
                return last;
            }
        }
    } else {
        for cand in [
            "/usr/local/cuda",
            "/usr/local/cuda-13.0",
            "/usr/local/cuda-12.9",
            "/usr/local/cuda-12.8",
        ] {
            let p = PathBuf::from(cand);
            if p.is_dir() {
                return p;
            }
        }
    }
    panic!("CUDA Toolkit not found. Set CUDA_PATH or CUDA_HOME.");
}

fn collect_cuda_archs() -> String {
    if let Ok(custom) = env::var("MDIT_CUDA_ARCHS") {
        if !custom.trim().is_empty() {
            return custom;
        }
    }
    let mut archs = Vec::new();
    if env::var_os("CARGO_FEATURE_SM80").is_some() {
        archs.push("80-real");
    }
    if env::var_os("CARGO_FEATURE_SM86").is_some() {
        archs.push("86-real");
    }
    if env::var_os("CARGO_FEATURE_SM89").is_some() {
        archs.push("89-real");
    }
    if env::var_os("CARGO_FEATURE_SM120").is_some() {
        archs.push("120a-real");
    }
    if archs.is_empty() {
        archs.push("80-real");
        archs.push("86-real");
        archs.push("89-real");
        archs.push("120a-real");
    }
    archs.join(";")
}

fn apply_msvc_env(cmd: &mut Command, target: &str) {
    if target.contains("msvc") {
        // Force English cl.exe diagnostics so `/showIncludes` emits ASCII
        // `Note: including file:` and Ninja tracks `.hpp` deps reliably on
        // non-English Windows locales (GBK vs UTF-8 prefix mismatch).
        cmd.env("VSLANG", "1033");
        if let Some(tool) = cc::windows_registry::find_tool(target, "cl.exe") {
            for (k, v) in tool.get_envs() {
                cmd.env(k, v);
            }
        }
    }
}

fn has_ninja(target: &str) -> bool {
    let mut cmd = Command::new("ninja");
    apply_msvc_env(&mut cmd, target);
    cmd.arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn emit_rerun_tree(dir: &Path) {
    if !dir.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={}", dir.display());
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                emit_rerun_tree(&p);
            } else {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
}

fn fetch_and_compress_tokenizer(
    manifest_dir: &Path,
    out_dir: &Path,
    subdir: &str,
    default_repo: &str,
    repo_env: &str,
    dir_env: &str,
) {
    let files = ["vocab.json", "merges.txt", "tokenizer_config.json"];
    let endpoint = env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".to_string())
        .trim_end_matches('/')
        .to_string();
    let repo = env::var(repo_env).unwrap_or_else(|_| default_repo.to_string());

    let local_override = env::var_os(dir_env).map(PathBuf::from);
    let cache_dir = manifest_dir.join("target").join("hf_cache").join(subdir);
    let gz_dir = out_dir.join(subdir);
    fs::create_dir_all(&gz_dir).expect("create OUT_DIR tokenizer dir");

    for fname in files {
        let src_path = if let Some(ref dir) = local_override {
            let p = dir.join(fname);
            assert!(p.is_file(), "{dir_env} missing file: {}", p.display());
            println!("cargo:rerun-if-changed={}", p.display());
            p
        } else {
            fs::create_dir_all(&cache_dir).expect("create target/hf_cache tokenizer dir");
            let cached = cache_dir.join(fname);
            if !cached.is_file() || fs::metadata(&cached).map(|m| m.len()).unwrap_or(0) == 0 {
                let url = format!("{endpoint}/{repo}/resolve/main/{fname}");
                let tmp = cache_dir.join(format!("{fname}.tmp"));
                let curl_bin = if cfg!(target_os = "windows") {
                    "curl.exe"
                } else {
                    "curl"
                };
                let status = Command::new(curl_bin)
                    .args(["-fsSL", "--retry", "3", "--retry-delay", "2", "-o"])
                    .arg(&tmp)
                    .arg(&url)
                    .status()
                    .unwrap_or_else(|e| {
                        panic!("Failed to execute {curl_bin} to download {url}: {e}")
                    });
                assert!(
                    status.success(),
                    "Failed to download {url} from Hugging Face (you can set HF_ENDPOINT or {dir_env})"
                );
                let _ = fs::remove_file(&cached);
                fs::rename(&tmp, &cached).expect("move downloaded tokenizer file into cache");
            }
            cached
        };

        let gz_path = gz_dir.join(format!("{fname}.gz"));
        if !gz_path.is_file() {
            let raw = fs::read(&src_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", src_path.display()));
            let mut enc = GzEncoder::new(
                File::create(&gz_path).expect("create compressed tokenizer asset"),
                Compression::best(),
            );
            enc.write_all(&raw).expect("compress tokenizer asset");
            enc.finish().expect("finish gzip stream");
        }
    }
}

fn newest_header_mtime(dir: &Path) -> Option<SystemTime> {
    let mut best: Option<SystemTime> = None;
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        let cand = if p.is_dir() {
            newest_header_mtime(&p)
        } else {
            match p.extension().and_then(|e| e.to_str()) {
                Some("h" | "hpp" | "cuh" | "inl") => fs::metadata(&p).ok().and_then(|m| m.modified().ok()),
                _ => None,
            }
        };
        if let Some(t) = cand {
            if best.map_or(true, |b| t > b) {
                best = Some(t);
            }
        }
    }
    best
}

fn remove_stale_cpp_objs(dir: &Path, cutoff: SystemTime) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            remove_stale_cpp_objs(&p, cutoff);
        } else if p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".cpp.obj"))
        {
            if let Ok(mtime) = fs::metadata(&p).and_then(|m| m.modified()) {
                if mtime < cutoff {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

fn newest_mtime(path: &Path) -> Option<SystemTime> {
    let meta = fs::metadata(path).ok()?;
    let mut newest = meta.modified().ok();
    if meta.is_dir() {
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                if let Some(t) = newest_mtime(&entry.path()) {
                    newest = Some(match newest {
                        Some(cur) => cur.max(t),
                        None => t,
                    });
                }
            }
        }
    }
    newest
}

fn run_npm(web_dir: &Path, args: &[&str]) {
    let npm_bin = if cfg!(target_os = "windows") {
        "npm.cmd"
    } else {
        "npm"
    };
    let output = Command::new(npm_bin)
        .args(args)
        .current_dir(web_dir)
        .output()
        .unwrap_or_else(|e| panic!("Failed to execute {npm_bin} {:?} in web/: {e}", args));
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "{npm_bin} {:?} in web/ failed (exit {:?}):\n{stdout}\n{stderr}",
            args,
            output.status.code()
        );
    }
}

fn copy_if_changed(src: &Path, dst: &Path) {
    let src_bytes = fs::read(src).unwrap_or_else(|e| panic!("read {}: {e}", src.display()));
    if let Ok(dst_bytes) = fs::read(dst) {
        if dst_bytes == src_bytes {
            return;
        }
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("create dir {}: {e}", parent.display()));
    }
    fs::write(dst, &src_bytes).unwrap_or_else(|e| panic!("write {}: {e}", dst.display()));
}

fn sync_dir_clean(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap_or_else(|e| panic!("create dir {}: {e}", dst.display()));
    let mut keep = std::collections::HashSet::new();
    for entry in fs::read_dir(src)
        .unwrap_or_else(|e| panic!("read dir {}: {e}", src.display()))
        .flatten()
    {
        let name = entry.file_name();
        let src_p = entry.path();
        let dst_p = dst.join(&name);
        keep.insert(name);
        if src_p.is_dir() {
            if dst_p.is_file() {
                let _ = fs::remove_file(&dst_p);
            }
            sync_dir_clean(&src_p, &dst_p);
        } else if src_p.is_file() {
            if dst_p.is_dir() {
                let _ = fs::remove_dir_all(&dst_p);
            }
            copy_if_changed(&src_p, &dst_p);
        }
    }
    if let Ok(entries) = fs::read_dir(dst) {
        for entry in entries.flatten() {
            if !keep.contains(&entry.file_name()) {
                let p = entry.path();
                if p.is_dir() {
                    let _ = fs::remove_dir_all(&p);
                } else {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

fn resolve_web_work_dir(web_dir: &Path) -> (PathBuf, bool) {
    let custom = match env::var("MDIT_WEB_NODE_MODULES_DIR") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v.trim()),
        _ => return (web_dir.to_path_buf(), false),
    };
    let work_dir = if custom.file_name().and_then(|s| s.to_str()) == Some("node_modules") {
        custom
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or(custom)
    } else {
        custom
    };
    fs::create_dir_all(&work_dir)
        .unwrap_or_else(|e| panic!("create MDIT_WEB_NODE_MODULES_DIR {}: {e}", work_dir.display()));
    let same_dir = match (fs::canonicalize(&work_dir), fs::canonicalize(web_dir)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if same_dir {
        (web_dir.to_path_buf(), false)
    } else {
        (work_dir, true)
    }
}

fn ensure_web_dist(manifest_dir: &Path) {
    let web_dir = manifest_dir.join("web");
    let web_src_dir = web_dir.join("src");
    let web_dist_dir = web_dir.join("dist");
    let web_config_files = [
        web_dir.join("index.html"),
        web_dir.join("package.json"),
        web_dir.join("package-lock.json"),
        web_dir.join("tsconfig.json"),
        web_dir.join("vite.config.ts"),
    ];

    // Always track web sources & configs so `cargo run` / `cargo build`
    // re-runs this script whenever frontend files change.
    emit_rerun_tree(&web_src_dir);
    for cfg in &web_config_files {
        if cfg.exists() {
            println!("cargo:rerun-if-changed={}", cfg.display());
        }
    }
    println!("cargo:rerun-if-env-changed=MDIT_SKIP_WEB_BUILD");
    println!("cargo:rerun-if-env-changed=MDIT_WEB_NODE_MODULES_DIR");

    let dist_index = web_dist_dir.join("index.html");
    let skip_web = env::var("MDIT_SKIP_WEB_BUILD")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false);
    if skip_web && dist_index.is_file() {
        emit_rerun_tree(&web_dist_dir);
        return;
    }

    let dist_mtime = fs::metadata(&dist_index)
        .ok()
        .and_then(|m| m.modified().ok());
    let mut src_newest = newest_mtime(&web_src_dir);
    for cfg in &web_config_files {
        if let Some(t) = newest_mtime(cfg) {
            src_newest = Some(match src_newest {
                Some(cur) => cur.max(t),
                None => t,
            });
        }
    }

    let needs_build = match (dist_mtime, src_newest) {
        (None, _) => true,
        (Some(d), Some(s)) => s > d,
        (Some(_), None) => false,
    };
    if !needs_build {
        return;
    }

    let (work_dir, use_shadow) = resolve_web_work_dir(&web_dir);
    if use_shadow {
        sync_dir_clean(&web_src_dir, &work_dir.join("src"));
        for cfg in &web_config_files {
            if cfg.is_file() {
                if let Some(name) = cfg.file_name() {
                    copy_if_changed(cfg, &work_dir.join(name));
                }
            }
        }
    }

    let node_modules = work_dir.join("node_modules");
    let lockfile = work_dir.join("package-lock.json");
    let installed_lock = node_modules.join(".package-lock.json");
    let needs_install = !node_modules.is_dir()
        || match (
            fs::metadata(&lockfile).ok().and_then(|m| m.modified().ok()),
            fs::metadata(&installed_lock)
                .ok()
                .and_then(|m| m.modified().ok()),
        ) {
            (Some(l), Some(i)) => l > i,
            (Some(_), None) => true,
            _ => false,
        };
    if needs_install {
        if lockfile.is_file() {
            run_npm(&work_dir, &["ci"]);
        } else {
            run_npm(&work_dir, &["install"]);
        }
    }

    // Runs `tsc -b && vite build` (typecheck + production bundle).
    run_npm(&work_dir, &["run", "build"]);

    if use_shadow {
        sync_dir_clean(&work_dir.join("dist"), &web_dist_dir);
        // Refresh index.html mtime even if bundle contents were byte-identical
        // so subsequent builds see web/dist/index.html >= web/src/* mtime.
        if let Ok(bytes) = fs::read(&dist_index) {
            let _ = fs::write(&dist_index, bytes);
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let is_msvc = target.contains("msvc");

    let csrc_dir = manifest_dir.join("csrc");

    ensure_web_dist(&manifest_dir);
    emit_rerun_tree(&csrc_dir);
    println!("cargo:rerun-if-env-changed=MDIT_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=HF_ENDPOINT");
    println!("cargo:rerun-if-env-changed=MDIT_QWEN_TOKENIZER_REPO");
    println!("cargo:rerun-if-env-changed=MDIT_QWEN_TOKENIZER_DIR");
    println!("cargo:rerun-if-env-changed=MDIT_QWEN35_TOKENIZER_REPO");
    println!("cargo:rerun-if-env-changed=MDIT_QWEN35_TOKENIZER_DIR");

    fetch_and_compress_tokenizer(
        &manifest_dir,
        &out_dir,
        "qwen_tokenizer",
        "Qwen/Qwen3-VL-4B-Instruct",
        "MDIT_QWEN_TOKENIZER_REPO",
        "MDIT_QWEN_TOKENIZER_DIR",
    );
    fetch_and_compress_tokenizer(
        &manifest_dir,
        &out_dir,
        "qwen35_tokenizer",
        "Qwen/Qwen3.5-9B",
        "MDIT_QWEN35_TOKENIZER_REPO",
        "MDIT_QWEN35_TOKENIZER_DIR",
    );
    let cuda_archs = collect_cuda_archs();
    let cuda_root = find_cuda_root();
    let cuda_include = cuda_root.join("include");
    let cuda_lib_dir = if cfg!(target_os = "windows") {
        cuda_root.join("lib").join("x64")
    } else {
        cuda_root.join("lib64")
    };

    // 1. Configure & build C++/CUDA static libraries via CMake in a stable cache
    //    directory under `<target_dir>/cmake-cache/` so Cargo OUT_DIR hash churn
    //    (Cargo.toml/build.rs edits, test vs build profiles) never discards compiled
    //    CUDA kernels.
    let target_dir = match env::var_os("CARGO_TARGET_DIR") {
        Some(v) if !v.is_empty() => {
            let p = PathBuf::from(v);
            if p.is_absolute() {
                p
            } else {
                manifest_dir.join(p)
            }
        }
        _ => manifest_dir.join("target"),
    };
    let arch_key: String = cuda_archs
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    // CMake always builds C++/CUDA in Release mode, so share one cache across
    // Cargo debug (`cargo check`/`test`/`rust-analyzer`) and `--release`.
    let cmake_build_dir = target_dir
        .join("cmake-cache")
        .join(format!("{target}_{arch_key}"));
    let use_ninja = has_ninja(&target);

    let sig_path = cmake_build_dir.join(".mdit-cmake-sig");
    let expected_sig = format!(
        "src={}\narchs={}\ncuda={}\nninja={}\nmsvc={}\nvslang=1033\nper_arch_objs=1\n",
        csrc_dir.display(),
        cuda_archs,
        cuda_root.display(),
        use_ninja,
        is_msvc
    );
    let build_file_ready = if use_ninja {
        cmake_build_dir.join("build.ninja").is_file()
    } else {
        cmake_build_dir.join("mdit.sln").is_file() || cmake_build_dir.join("Makefile").is_file()
    };
    let needs_configure = !cmake_build_dir.join("CMakeCache.txt").is_file()
        || !build_file_ready
        || fs::read_to_string(&sig_path).ok().as_deref() != Some(expected_sig.as_str());

    if needs_configure {
        let mut cfg = Command::new("cmake");
        apply_msvc_env(&mut cfg, &target);
        cfg.arg("-S")
            .arg(&csrc_dir)
            .arg("-B")
            .arg(&cmake_build_dir)
            .arg(format!("-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}"))
            .arg("-DCMAKE_BUILD_TYPE=Release");
        if use_ninja {
            cfg.arg("-G").arg("Ninja");
        }
        if is_msvc {
            cfg.arg("-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL");
        }
        let status = cfg.status().expect("Failed to invoke cmake configure");
        assert!(status.success(), "CMake configure failed");
        let _ = fs::write(&sig_path, &expected_sig);
    }

    // On localized (e.g. zh-CN CP936) MSVC + Ninja builds, CMake writes UTF-8
    // `msvc_deps_prefix` into rules.ninja while `cl.exe /showIncludes` emits
    // system-codepage bytes, causing Ninja to miss `.hpp` header changes on
    // `.cpp.obj` targets. Invalidate any `.cpp.obj` older than the newest C++
    // header under `csrc/` (fast ~2s `.cpp` rebuild; keeps slow `.cu.obj` cached).
    if is_msvc && use_ninja {
        if let Some(hdr_mtime) = newest_header_mtime(&csrc_dir) {
            remove_stale_cpp_objs(&cmake_build_dir, hdr_mtime);
        }
    }

    let mut bld = Command::new("cmake");
    apply_msvc_env(&mut bld, &target);
    bld.arg("--build")
        .arg(&cmake_build_dir)
        .arg("--config")
        .arg("Release")
        .arg("--parallel");
    let status = bld.status().expect("Failed to invoke cmake build");
    assert!(status.success(), "CMake build failed");

    // 2. Compile cxx bridges (core + per-family recipe bridges)
    let bridge_rs_files = vec![
        "src/ffi/core.rs",
        "src/ffi/krea2.rs",
        "src/ffi/flux3_klein.rs",
        "src/ffi/moss_image.rs",
        "src/ffi/minimax_h3.rs",
        "src/ffi/qwen21.rs",
    ];
    let bridge_cpp_files = vec![
        csrc_dir.join("mdit").join("bridge_core.cpp"),
        csrc_dir
            .join("mdit-recipes")
            .join("qwen_image21")
            .join("bridge.cpp"),
        csrc_dir
            .join("mdit-recipes")
            .join("krea2")
            .join("bridge.cpp"),
        csrc_dir
            .join("mdit-recipes")
            .join("flux3_klein")
            .join("bridge.cpp"),
        csrc_dir
            .join("mdit-recipes")
            .join("moss_image")
            .join("bridge.cpp"),
        csrc_dir
            .join("mdit-recipes")
            .join("minimax_h3")
            .join("bridge.cpp"),
    ];

    let mut cxx_b = cxx_build::bridges(bridge_rs_files);
    for cpp in &bridge_cpp_files {
        cxx_b.file(cpp);
    }
    cxx_b
        .include(&csrc_dir)
        .include(csrc_dir.join("mdit"))
        .include(&cuda_include)
        .define("MDIT_HAS_SM80", if env::var_os("CARGO_FEATURE_SM80").is_some() { "1" } else { "0" })
        .define("MDIT_HAS_SM86", if env::var_os("CARGO_FEATURE_SM86").is_some() { "1" } else { "0" })
        .define("MDIT_HAS_SM89", if env::var_os("CARGO_FEATURE_SM89").is_some() { "1" } else { "0" })
        .define("MDIT_HAS_SM120", if env::var_os("CARGO_FEATURE_SM120").is_some() { "1" } else { "0" });

    if is_msvc {
        cxx_b
            .static_crt(false)
            .flag("/std:c++20")
            .flag("/utf-8")
            .flag("/Zc:preprocessor")
            .flag("/Zc:__cplusplus")
            .flag("/EHsc")
            .define("NOMINMAX", None)
            .define("WIN32_LEAN_AND_MEAN", None);
    } else {
        cxx_b
            .flag("-std=c++20")
            // Silence known upstream cxx + GCC false positive in generated
            // rust::Vec<T>::Vec() passing uninitialized `this` to `const*`.
            .flag_if_supported("-Wno-maybe-uninitialized");
    }
    cxx_b.compile("mdit-cxx-bridge");

    // 3. Link static C++/CUDA libraries + CUDA runtime/driver/cuBLAS
    let release_subdir = cmake_build_dir.join("Release");
    if release_subdir.is_dir() {
        println!("cargo:rustc-link-search=native={}", release_subdir.display());
    }
    println!("cargo:rustc-link-search=native={}", cmake_build_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    let cuda_stubs = cuda_lib_dir.join("stubs");
    if cuda_stubs.is_dir() {
        println!("cargo:rustc-link-search=native={}", cuda_stubs.display());
    }

    println!("cargo:rustc-link-lib=static=mdit_recipe_krea2");
    println!("cargo:rustc-link-lib=static=mdit_recipe_flux3_klein");
    println!("cargo:rustc-link-lib=static=mdit_recipe_moss_image");
    println!("cargo:rustc-link-lib=static=mdit_recipe_minimax_h3");
    println!("cargo:rustc-link-lib=static=mdit_core");
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cuda");

    if is_msvc {
        // Unify CRT linkage onto dynamic MSVCRT (/MD) and suppress LNK4098
        // when prebuilt CUDA static libs carry a defaultlib:LIBCMT directive.
        println!("cargo:rustc-link-arg=/NODEFAULTLIB:LIBCMT");
    }

    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=rt");
    }
}
