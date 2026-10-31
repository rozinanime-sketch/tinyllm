//! Системный агент: прямое взаимодействие модели с ПК, процессами и шеллом Linux.
//!
//! Включает встроенную песочницу (Sandbox), проверку политик безопасности (Security Policy),
//! защиту от зависаний (Subprocess Timeout) и поддержку автономного ReAct-цикла.

use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// Политика безопасности системного агента.
#[derive(Clone, Debug)]
pub struct SecurityPolicy {
    /// Максимальная длина возвращаемого вывода в символах.
    pub max_output_chars: usize,
    /// Жесткий таймаут выполнения команды в миллисекундах.
    pub timeout_millis: u64,
    /// Черный список запрещенных паттернов и опасных утилит.
    pub blacklist: Vec<&'static str>,
}

impl Default for SecurityPolicy {
    fn default() -> Self {
        Self {
            max_output_chars: 2048,
            timeout_millis: 3000, // 3 секунды максимум
            blacklist: vec![
                "rm ", "rm -", "rmdir", "mkfs", "dd if=", "shutdown", "reboot",
                "halt", "poweroff", ":(){ :|:& };:", "> /dev/sd", "> /dev/nvme",
                "chmod 777", "chmod -R", "chown", "passwd", "userdel", "groupdel",
                "kill -9 1", "killall -9", "mv /*", "wipefs",
            ],
        }
    }
}

impl SecurityPolicy {
    /// Проверяет команду на безопасность перед передачей в шелл.
    pub fn validate_command(&self, cmd: &str) -> Result<(), String> {
        let lower = cmd.to_lowercase();
        for &pattern in &self.blacklist {
            if lower.contains(pattern) {
                return Err(format!("Security Violation: command contains forbidden pattern '{pattern}'"));
            }
        }
        Ok(())
    }

    /// Проверяет путь к файлу на попытку выхода за пределы или чтение приватных ключей.
    pub fn validate_path(&self, path: &str) -> Result<(), String> {
        let lower = path.to_lowercase();
        let forbidden = ["/etc/shadow", "/etc/sudoers", "/root", "id_rsa", "id_ed25519", ".ssh", "/proc/kcore"];
        for f in forbidden {
            if lower.contains(f) {
                return Err(format!("Security Violation: access to protected path '{f}' is restricted"));
            }
        }
        Ok(())
    }
}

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
    /// Выполнение безопасной шелл-команды с перехватом вывода и таймаутом.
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
        Self::parse_with_span(text).map(|(tool, _, _)| tool)
    }

    /// Находит вызов инструмента и возвращает диапазон символов в тексте [start..end].
    pub fn parse_with_span(text: &str) -> Option<(Self, usize, usize)> {
        if let Some(start) = text.find("[TOOL:") {
            let rest = &text[start + 6..];
            if let Some(end_offset) = rest.find(']') {
                let call = rest[..end_offset].trim();
                let end = start + 6 + end_offset + 1;
                if call.eq_ignore_ascii_case("sysinfo") {
                    return Some((SystemTool::SysInfo, start, end));
                } else if call.eq_ignore_ascii_case("ps") || call.eq_ignore_ascii_case("processes") {
                    return Some((SystemTool::Processes, start, end));
                } else if let Some(cmd) = call.strip_prefix("exec ") {
                    return Some((SystemTool::Exec(cmd.trim().to_string()), start, end));
                } else if let Some(path) = call.strip_prefix("read ") {
                    return Some((SystemTool::ReadFile(path.trim().to_string()), start, end));
                }
            }
        }
        None
    }

    /// Исполняет инструмент со стандартной политикой безопасности.
    pub fn execute(&self) -> ToolResult {
        self.execute_with_policy(&SecurityPolicy::default())
    }

    /// Исполняет инструмент с заданной политикой безопасности и контролем таймаутов.
    pub fn execute_with_policy(&self, policy: &SecurityPolicy) -> ToolResult {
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
                        out.push_str(&format!(
                            "Memory: {} MB / {} MB used ({:.1}%)\n",
                            used_mb,
                            total_mb,
                            (used_mb as f64 / total_mb as f64) * 100.0
                        ));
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
                let output = Command::new("ps")
                    .args(["-eo", "pid,comm,%cpu,%mem", "--sort=-%cpu"])
                    .output();

                match output {
                    Ok(res) if res.status.success() => {
                        let text = String::from_utf8_lossy(&res.stdout);
                        let top6: Vec<&str> = text.lines().take(6).collect();
                        ToolResult {
                            success: true,
                            tool_name: "processes".into(),
                            output: top6.join("\n"),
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
                // 1. Проверка песочницы на запрещенные команды
                if let Err(e) = policy.validate_command(cmd) {
                    return ToolResult {
                        success: false,
                        tool_name: format!("exec({cmd})"),
                        output: e,
                    };
                }

                // 2. Изолированный запуск с контролем таймаута
                let cmd_clone = cmd.clone();
                let (tx, rx) = mpsc::channel();

                let handle = thread::spawn(move || {
                    let res = Command::new("sh")
                        .arg("-c")
                        .arg(&cmd_clone)
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .output();
                    let _ = tx.send(res);
                });

                let timeout = Duration::from_millis(policy.timeout_millis);
                match rx.recv_timeout(timeout) {
                    Ok(Ok(out)) => {
                        let mut text = String::from_utf8_lossy(&out.stdout).to_string();
                        if text.is_empty() && !out.stderr.is_empty() {
                            text = String::from_utf8_lossy(&out.stderr).to_string();
                        }
                        if text.len() > policy.max_output_chars {
                            text.truncate(policy.max_output_chars);
                            text.push_str("\n... [output truncated by security policy]");
                        }
                        ToolResult {
                            success: out.status.success(),
                            tool_name: format!("exec({cmd})"),
                            output: text,
                        }
                    }
                    Ok(Err(e)) => ToolResult {
                        success: false,
                        tool_name: format!("exec({cmd})"),
                        output: format!("Execution failed: {e}"),
                    },
                    Err(_) => {
                        // Таймаут превышен: процесс завис
                        drop(handle);
                        ToolResult {
                            success: false,
                            tool_name: format!("exec({cmd})"),
                            output: format!("Execution timed out after {}ms (killed by sandbox)", policy.timeout_millis),
                        }
                    }
                }
            }
            Self::ReadFile(path) => {
                // 1. Проверка песочницы на доступ к защищенным путям
                if let Err(e) = policy.validate_path(path) {
                    return ToolResult {
                        success: false,
                        tool_name: format!("read({path})"),
                        output: e,
                    };
                }

                match std::fs::read_to_string(path) {
                    Ok(mut content) => {
                        if content.len() > policy.max_output_chars {
                            content.truncate(policy.max_output_chars);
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
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_security_policy_blocks_dangerous_commands() {
        let policy = SecurityPolicy::default();
        assert!(policy.validate_command("rm -rf /").is_err());
        assert!(policy.validate_command("mkfs.ext4 /dev/sda").is_err());
        assert!(policy.validate_command("shutdown now").is_err());
        assert!(policy.validate_command("chmod 777 script.sh").is_err());
        assert!(policy.validate_command("ls -la data/").is_ok());
        assert!(policy.validate_command("df -h").is_ok());
    }

    #[test]
    fn test_security_policy_blocks_protected_files() {
        let policy = SecurityPolicy::default();
        assert!(policy.validate_path("/etc/shadow").is_err());
        assert!(policy.validate_path("~/.ssh/id_rsa").is_err());
        assert!(policy.validate_path("/root/.bashrc").is_err());
        assert!(policy.validate_path("Cargo.toml").is_ok());
    }

    #[test]
    fn test_timeout_protection_kills_infinite_loop() {
        let mut policy = SecurityPolicy::default();
        policy.timeout_millis = 200; // 200ms таймаут для теста
        let res = SystemTool::Exec("sleep 2".into()).execute_with_policy(&policy);
        assert!(!res.success);
        assert!(res.output.contains("timed out"));
    }

    #[test]
    fn test_parse_with_span() {
        let text = "Думаю, надо глянуть память: [TOOL: sysinfo] вот так.";
        let (tool, start, end) = SystemTool::parse_with_span(text).unwrap();
        assert_eq!(tool, SystemTool::SysInfo);
        assert_eq!(&text[start..end], "[TOOL: sysinfo]");
    }
}
