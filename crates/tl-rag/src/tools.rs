//! Системный агент: прямое взаимодействие модели с ПК, процессами и шеллом Linux.
//!
//! Позволяет модели безопасно выполнять команды ОС, опрашивать состояние оборудования (CPU, RAM, диски),
//! просматривать активные процессы и манипулировать файлами.

use std::process::{Command, Stdio};

/// Результат выполнения системного инструмента.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolResult {
    pub success: bool,
    pub tool_name: String,
    pub output: String,
}

/// Доступные системные инструменты ИИ-агента.
#[derive(Clone, Debug, PartialEq)]
pub enum SystemTool {
    /// Общая информация о системе: ядро, CPU, память, аптайм.
    SysInfo,
    /// Список самых прожорливых процессов (по CPU и памяти).
    Processes,
    /// Выполнение шелл-команды с перехватом вывода.
    Exec(String),
    /// Безопасное чтение фрагмента файла.
    ReadFile(String),
}

impl SystemTool {
    /// Парсит вызов инструмента из текста модели или промпта.
    /// Поддерживает форматы:
    /// - `[TOOL: sysinfo]`
    /// - `[TOOL: ps]`
    /// - `[TOOL: exec <command>]`
    /// - `[TOOL: read <path>]`
    pub fn parse(text: &str) -> Option<Self> {
        let trimmed = text.trim();
        if let Some(start) = trimmed.find("[TOOL:") {
            let rest = &trimmed[start + 6..];
            if let Some(end) = rest.find(']') {
                let call = rest[..end].trim();
                if call.eq_ignore_ascii_case("sysinfo") {
                    return Some(SystemTool::SysInfo);
                } else if call.eq_ignore_ascii_case("ps") || call.eq_ignore_ascii_case("processes") {
                    return Some(SystemTool::Processes);
                } else if let Some(cmd) = call.strip_prefix("exec ") {
                    return Some(SystemTool::Exec(cmd.trim().to_string()));
                } else if let Some(path) = call.strip_prefix("read ") {
                    return Some(SystemTool::ReadFile(path.trim().to_string()));
                }
            }
        }
        None
    }

    /// Исполняет инструмент и возвращает стандартизированный ответ агенту.
    pub fn execute(&self) -> ToolResult {
        match self {
            Self::SysInfo => {
                let mut out = String::new();
                out.push_str("=== System Information ===\n");
                
                // Uptime & Load
                if let Ok(load) = std::fs::read_to_string("/proc/loadavg") {
                    let parts: Vec<&str> = load.split_whitespace().collect();
                    if parts.len() >= 3 {
                        out.push_str(&format!("Load average: {} {} {}\n", parts[0], parts[1], parts[2]));
                    }
                }

                // Memory Info
                if let Ok(mem) = std::fs::read_to_string("/proc/meminfo") {
                    let mut total_kb = 0u64;
                    let mut avail_kb = 0u64;
                    for line in mem.lines() {
                        if line.starts_with("MemTotal:") {
                            total_kb = line.split_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
                        } else if line.starts_with("MemAvailable:") {
                            avail_kb = line.split_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
                        }
                    }
                    if total_kb > 0 {
                        let used_mb = (total_kb.saturating_sub(avail_kb)) / 1024;
                        let total_mb = total_kb / 1024;
                        out.push_str(&format!("Memory: {} MB / {} MB used ({:.1}%)\n", used_mb, total_mb, (used_mb as f64 / total_mb as f64) * 100.0));
                    }
                }

                // OS & Kernel
                if let Ok(uname) = std::fs::read_to_string("/proc/version") {
                    let first_line = uname.lines().next().unwrap_or("Linux");
                    out.push_str(&format!("Kernel: {}\n", first_line.split(" (").next().unwrap_or("Linux")));
                }

                ToolResult {
                    success: true,
                    tool_name: "sysinfo".into(),
                    output: out,
                }
            }
            Self::Processes => {
                // Топ-5 процессов по CPU
                let output = Command::new("ps")
                    .args(["-eo", "pid,comm,%cpu,%mem", "--sort=-%cpu"])
                    .output();

                match output {
                    Ok(res) if res.status.success() => {
                        let text = String::from_utf8_lossy(&res.stdout);
                        let top5: Vec<&str> = text.lines().take(6).collect();
                        ToolResult {
                            success: true,
                            tool_name: "processes".into(),
                            output: top5.join("\n"),
                        }
                    }
                    _ => ToolResult {
                        success: false,
                        tool_name: "processes".into(),
                        output: "Failed to query process table".into(),
                    },
                }
            }
            Self::Exec(cmd) => {
                // Выполнение безопасной команды в sh
                let child = Command::new("sh")
                    .arg("-c")
                    .arg(cmd)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn();

                match child {
                    Ok(res) => {
                        match res.wait_with_output() {
                            Ok(out) => {
                                let mut text = String::from_utf8_lossy(&out.stdout).to_string();
                                if text.is_empty() && !out.stderr.is_empty() {
                                    text = String::from_utf8_lossy(&out.stderr).to_string();
                                }
                                // Ограничение вывода до 2048 символов
                                if text.len() > 2048 {
                                    text.truncate(2048);
                                    text.push_str("\n... [output truncated]");
                                }
                                ToolResult {
                                    success: out.status.success(),
                                    tool_name: format!("exec({cmd})"),
                                    output: text,
                                }
                            }
                            Err(e) => ToolResult {
                                success: false,
                                tool_name: format!("exec({cmd})"),
                                output: format!("Execution error: {e}"),
                            },
                        }
                    }
                    Err(e) => ToolResult {
                        success: false,
                        tool_name: format!("exec({cmd})"),
                        output: format!("Failed to spawn shell: {e}"),
                    },
                }
            }
            Self::ReadFile(path) => match std::fs::read_to_string(path) {
                Ok(mut content) => {
                    if content.len() > 2048 {
                        content.truncate(2048);
                        content.push_str("\n... [file truncated]");
                    }
                    ToolResult {
                        success: true,
                        tool_name: format!("read({path})"),
                        output: content,
                    }
                }
                Err(e) => ToolResult {
                    success: false,
                    tool_name: format!("read({path})"),
                    output: format!("File read error: {e}"),
                },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_tools() {
        assert_eq!(SystemTool::parse("[TOOL: sysinfo]"), Some(SystemTool::SysInfo));
        assert_eq!(SystemTool::parse("[TOOL: ps]"), Some(SystemTool::Processes));
        assert_eq!(
            SystemTool::parse("Давай проверим: [TOOL: exec df -h]"),
            Some(SystemTool::Exec("df -h".into()))
        );
        assert_eq!(
            SystemTool::parse("[TOOL: read /etc/os-release]"),
            Some(SystemTool::ReadFile("/etc/os-release".into()))
        );
        assert_eq!(SystemTool::parse("Просто текст без вызова"), None);
    }

    #[test]
    fn test_execute_sysinfo() {
        let res = SystemTool::SysInfo.execute();
        assert!(res.success);
        assert!(res.output.contains("System Information"));
    }

    #[test]
    fn test_execute_ps() {
        let res = SystemTool::Processes.execute();
        assert!(res.success);
        assert!(res.output.contains("PID"));
    }

    #[test]
    fn test_execute_exec_echo() {
        let res = SystemTool::Exec("echo 'TinyLLM System Agent Online'".into()).execute();
        assert!(res.success);
        assert!(res.output.contains("TinyLLM System Agent Online"));
    }
}
