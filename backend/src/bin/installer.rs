//! 轻量安装器：把完整包装到用户目录，建开始菜单入口。
//!
//! 设计取舍：
//!
//! - 安装到 `%LOCALAPPDATA%\whiten`，**不申请管理员权限**；
//! - 安装器本身很小，完整包（exe + worker + models）从 GitHub Release 下载；
//! - 开始菜单入口是 `whiten-setup.exe` 的副本（无参数默认 `launch`），
//!   它通过 `install.json` 找到真正的安装目录，不依赖 .lnk/COM；
//! - Python/Pi/权重仍由首次 `launch` 按需准备。
//!
//! 用法：
//!   whiten-installer.exe                     # 默认装到 %LOCALAPPDATA%\whiten
//!   whiten-installer.exe --dir D:\whiten     # 指定目录
//!   whiten-installer.exe --bundle X.zip      # 离线包（也可以给 URL）
//!   whiten-installer.exe --no-launch         # 装完不自动进首次启动
//!   whiten-installer.exe --uninstall         # 卸载

use std::fs;
use std::path::{Path, PathBuf};

use clap::Parser;

use whiten_backend::download;

const BUNDLE_ASSET: &str = "whiten-windows-x64.zip";
const DEFAULT_BUNDLE_URL: &str =
    "https://github.com/githuBlijingai/photochange/releases/latest/download/whiten-windows-x64.zip";
const APP_NAME: &str = "人像精修";

#[derive(Parser)]
#[command(name = "whiten-installer", version, about = "人像精修 Windows 安装器")]
struct Cli {
    /// 安装目录（默认 %LOCALAPPDATA%\whiten）
    #[arg(long)]
    dir: Option<PathBuf>,
    /// 完整包：本地 zip 路径或 URL（默认从 GitHub Release 最新版下载）
    #[arg(long)]
    bundle: Option<String>,
    /// 安装完不自动启动首次配置
    #[arg(long)]
    no_launch: bool,
    /// 卸载
    #[arg(long)]
    uninstall: bool,
}

fn main() {
    let cli = Cli::parse();
    let dir = cli.dir.unwrap_or_else(default_install_dir);
    let result = if cli.uninstall {
        uninstall(&dir)
    } else {
        install(&dir, cli.bundle.as_deref(), cli.no_launch)
    };
    match result {
        Ok(()) => {}
        Err(message) => {
            eprintln!("错误：{message}");
            std::process::exit(1);
        }
    }
}

fn default_install_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("whiten");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local").join("share").join("whiten");
    }
    PathBuf::from("whiten")
}

fn install(dir: &Path, bundle: Option<&str>, no_launch: bool) -> Result<(), String> {
    println!("安装目录：{}", dir.display());
    let tmp = std::env::temp_dir().join(format!("whiten-install-{}", std::process::id()));
    if tmp.exists() {
        fs::remove_dir_all(&tmp).map_err(|e| format!("清理 {} 失败：{e}", tmp.display()))?;
    }
    fs::create_dir_all(&tmp).map_err(|e| format!("创建 {} 失败：{e}", tmp.display()))?;

    let source = bundle.unwrap_or(DEFAULT_BUNDLE_URL);
    let archive = tmp.join(BUNDLE_ASSET);
    if Path::new(source).is_file() {
        println!("使用本地完整包：{source}");
        fs::copy(source, &archive).map_err(|e| format!("复制完整包失败：{e}"))?;
    } else {
        println!("下载完整包（约 300MB，仅首次安装）：{source}");
        download::fetch(source, &archive)?;
    }

    println!("解压……");
    let extract = tmp.join("extract");
    fs::create_dir_all(&extract).map_err(|e| format!("创建 {} 失败：{e}", extract.display()))?;
    extract_zip(&archive, &extract)?;

    for required in [
        "whiten-server.exe",
        "whiten-setup.exe",
        "worker/whiten_worker/__main__.py",
    ] {
        if !extract.join(required).is_file() {
            return Err(format!("完整包缺少 {required}；下载的包可能不完整"));
        }
    }

    fs::create_dir_all(dir).map_err(|e| format!("创建 {} 失败：{e}", dir.display()))?;
    copy_tree(&extract, dir)?;
    write_install_json(dir, source)?;
    install_menu_launcher(dir)?;
    install_uninstaller(dir)?;
    register_uninstall(dir)?;

    println!("已安装到 {}", dir.display());
    if no_launch {
        println!("下一步：在安装目录运行 whiten-setup.exe launch");
    } else {
        launch_setup(dir)?;
    }
    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

fn launch_setup(dir: &Path) -> Result<(), String> {
    let setup = dir.join("whiten-setup.exe");
    println!("启动首次配置……");
    let status = std::process::Command::new(&setup)
        .arg("launch")
        .current_dir(dir)
        .status()
        .map_err(|e| format!("启动 {} 失败：{e}", setup.display()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("首次配置退出码 {:?}；可稍后手动运行 {}", status.code(), setup.display()))
    }
}

fn write_install_json(dir: &Path, source: &str) -> Result<(), String> {
    let path = dir.join("install.json");
    let body = serde_json::json!({
        "app": APP_NAME,
        "version": env!("CARGO_PKG_VERSION"),
        "bundle": source,
        "install_dir": dir.display().to_string(),
        "installed_at": chrono::Local::now().to_rfc3339(),
    });
    let text = serde_json::to_string_pretty(&body).map_err(|e| format!("写 install.json 失败：{e}"))?;
    fs::write(&path, text).map_err(|e| format!("写 {} 失败：{e}", path.display()))?;
    Ok(())
}

fn install_menu_launcher(dir: &Path) -> Result<(), String> {
    let Some(menu) = start_menu_dir() else {
        println!("未找到开始菜单目录，跳过快捷入口");
        return Ok(());
    };
    fs::create_dir_all(&menu).map_err(|e| format!("创建 {} 失败：{e}", menu.display()))?;
    let source = dir.join("whiten-setup.exe");
    if !source.is_file() {
        return Err("安装目录里没有 whiten-setup.exe".into());
    }
    let target = menu.join(format!("{APP_NAME}.exe"));
    fs::copy(&source, &target).map_err(|e| format!("写开始菜单入口失败：{e}"))?;
    // 入口是 whiten-setup 的副本，靠同目录的 install.json 找到真实安装目录。
    fs::copy(dir.join("install.json"), menu.join("install.json"))
        .map_err(|e| format!("写入口 install.json 失败：{e}"))?;
    println!("开始菜单入口：{}", target.display());
    Ok(())
}

fn start_menu_dir() -> Option<PathBuf> {
    let appdata = std::env::var("APPDATA").ok()?;
    Some(
        PathBuf::from(appdata)
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs")
            .join(APP_NAME),
    )
}

fn install_uninstaller(dir: &Path) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("定位安装器失败：{e}"))?;
    let target = dir.join("uninstall.exe");
    if exe != target {
        fs::copy(&exe, &target).map_err(|e| format!("复制卸载器失败：{e}"))?;
    }
    Ok(())
}

#[cfg(windows)]
fn register_uninstall(dir: &Path) -> Result<(), String> {
    use winreg::enums::{HKEY_CURRENT_USER, KEY_WRITE};
    use winreg::RegKey;

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let (key, _) = hkcu
        .create_subkey_with_flags(
            r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Whiten",
            KEY_WRITE,
        )
        .map_err(|e| format!("写卸载注册表失败：{e}"))?;
    let icon = dir.join("whiten-setup.exe").display().to_string();
    key.set_value("DisplayName", &APP_NAME.to_string()).map_err(|e| e.to_string())?;
    key.set_value("DisplayVersion", &env!("CARGO_PKG_VERSION").to_string()).map_err(|e| e.to_string())?;
    key.set_value("InstallLocation", &dir.display().to_string()).map_err(|e| e.to_string())?;
    key.set_value("DisplayIcon", &icon).map_err(|e| e.to_string())?;
    key.set_value(
        "UninstallString",
        &format!("\"{}\" --uninstall", dir.join("uninstall.exe").display()),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(not(windows))]
fn register_uninstall(_dir: &Path) -> Result<(), String> {
    Ok(())
}

fn uninstall(dir: &Path) -> Result<(), String> {
    if let Some(menu) = start_menu_dir() {
        let _ = fs::remove_dir_all(menu);
    }
    unregister_uninstall();
    if !dir.exists() {
        println!("目录不存在，视为已卸载：{}", dir.display());
        return Ok(());
    }
    let running = std::env::current_exe().ok();
    let exe_in_dir = running.as_ref().and_then(|p| p.canonicalize().ok());
    let exe_in_dir = exe_in_dir.filter(|p| p.starts_with(dir));
    for entry in fs::read_dir(dir).map_err(|e| format!("读 {} 失败：{e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        // Windows 的 canonicalize 会带 \\?\ 前缀，两边都规范化后再比。
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        if exe_in_dir.as_ref().is_some_and(|exe| canonical == *exe) {
            continue;
        }
        if path.is_dir() {
            fs::remove_dir_all(&path).map_err(|e| format!("删 {} 失败：{e}", path.display()))?;
        } else {
            fs::remove_file(&path).map_err(|e| format!("删 {} 失败：{e}", path.display()))?;
        }
    }
    if let Some(exe) = running {
        schedule_delete(&exe);
        println!("卸载完成；卸载器自身将在下次重启时删除");
    } else {
        let _ = fs::remove_dir(dir);
        println!("卸载完成");
    }
    Ok(())
}

#[cfg(windows)]
fn unregister_uninstall() {
    use winreg::enums::HKEY_CURRENT_USER;
    use winreg::RegKey;
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let _ = hkcu.delete_subkey_all(r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Whiten");
}

#[cfg(not(windows))]
fn unregister_uninstall() {}

#[cfg(windows)]
fn schedule_delete(path: &Path) {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(existing: *const u16, new_name: *const u16, flags: u32) -> i32;
    }
    const MOVEFILE_DELAY_UNTIL_REBOOT: u32 = 0x4;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    unsafe {
        MoveFileExW(wide.as_ptr(), std::ptr::null(), MOVEFILE_DELAY_UNTIL_REBOOT);
    }
}

#[cfg(not(windows))]
fn schedule_delete(_path: &Path) {}

fn extract_zip(archive: &Path, dest: &Path) -> Result<(), String> {
    let file = fs::File::open(archive).map_err(|e| format!("打开 {} 失败：{e}", archive.display()))?;
    let mut zip =
        zip::ZipArchive::new(file).map_err(|e| format!("读取 {} 失败：{e}", archive.display()))?;
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index).map_err(|e| format!("读取 zip 条目失败：{e}"))?;
        let Some(relative) = safe_zip_path(entry.name()) else {
            continue;
        };
        let out = dest.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&out).map_err(|e| format!("创建 {} 失败：{e}", out.display()))?;
            continue;
        }
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("创建 {} 失败：{e}", parent.display()))?;
        }
        let mut target =
            fs::File::create(&out).map_err(|e| format!("创建 {} 失败：{e}", out.display()))?;
        std::io::copy(&mut entry, &mut target)
            .map_err(|e| format!("写 {} 失败：{e}", out.display()))?;
    }
    Ok(())
}

fn safe_zip_path(name: &str) -> Option<PathBuf> {
    let mut safe = PathBuf::new();
    for component in Path::new(name).components() {
        match component {
            std::path::Component::Normal(part) => safe.push(part),
            _ => return None,
        }
    }
    if safe.as_os_str().is_empty() {
        None
    } else {
        Some(safe)
    }
}

fn copy_tree(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("创建 {} 失败：{e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("读 {} 失败：{e}", src.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_tree(&from, &to)?;
        } else {
            if let Some(parent) = to.parent() {
                fs::create_dir_all(parent).map_err(|e| format!("创建 {} 失败：{e}", parent.display()))?;
            }
            fs::copy(&from, &to).map_err(|e| format!("复制 {} 失败：{e}", from.display()))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zip_slip_is_rejected() {
        assert!(safe_zip_path("../../x").is_none());
        assert!(safe_zip_path("/abs").is_none());
        assert_eq!(
            safe_zip_path("worker/whiten_worker/__main__.py").unwrap(),
            PathBuf::from("worker/whiten_worker/__main__.py")
        );
    }
}
