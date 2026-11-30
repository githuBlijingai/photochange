//! 带进度与 curl 回退的下载。
//!
//! Node/Python/安装包都走这里：优先 `ureq`；有些网络对 rustls 握手不友好
//! （nodejs.org 实测会断），退到系统 `curl`。Windows 10+ 自带 curl。

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

pub fn fetch(url: &str, dest: &Path) -> Result<(), String> {
    match fetch_ureq(url, dest) {
        Ok(()) => Ok(()),
        Err(first) => {
            eprintln!("内置下载失败（{first}），改用 curl 重试……");
            fetch_curl(url, dest).map_err(|second| {
                format!("{first}；curl 也失败：{second}")
            })
        }
    }
}

fn fetch_curl(url: &str, dest: &Path) -> Result<(), String> {
    let status = Command::new("curl")
        .args(["-L", "--fail", "--silent", "--show-error", "--output"])
        .arg(dest)
        .arg(url)
        .status()
        .map_err(|e| format!("找不到 curl：{e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("curl 退出码 {:?}", status.code()))
    }
}

fn fetch_ureq(url: &str, dest: &Path) -> Result<(), String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .build();
    let response = agent
        .get(url)
        .call()
        .map_err(|e| format!("下载失败 {url}：{e}"))?;
    let total = response
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let mut reader = response.into_reader();
    let mut file = File::create(dest).map_err(|e| format!("创建 {} 失败：{e}", dest.display()))?;
    let mut buffer = vec![0u8; 128 * 1024];
    let mut done = 0u64;
    let mut next_report = 10u64;
    loop {
        let n = reader
            .read(&mut buffer)
            .map_err(|e| format!("读取下载流失败：{e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])
            .map_err(|e| format!("写 {} 失败：{e}", dest.display()))?;
        done += n as u64;
        if total > 0 {
            let percent = done * 100 / total;
            if percent >= next_report {
                println!(
                    "  {:.1}MB / {:.1}MB（{percent}%）",
                    done as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0
                );
                while next_report <= percent {
                    next_report += 10;
                }
            }
        }
    }
    file.flush()
        .map_err(|e| format!("写 {} 失败：{e}", dest.display()))?;
    if total > 0 && done != total {
        return Err(format!("下载不完整：{done} / {total} 字节"));
    }
    Ok(())
}
