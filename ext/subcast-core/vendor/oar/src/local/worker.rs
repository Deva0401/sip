//! [INPUT]: Sip 为本轮问题提供按原文排序的 JPEG 附件。
//! [OUTPUT]: 将附件传给当前进程的协议客户端。
//! [POS]: Sip 对内嵌 OAR 的本机问答适配。
//! [PROTOCOL]: Update this header on change, then check AGENTS.md
use super::*;
use base64::Engine as _;
use std::{fs, io::Write, time::SystemTime};
use tempfile::NamedTempFile;

enum Transport {
    Acp(Client<Acp>),
    Codex(Client<Codex>),
    Claude {
        client: Client<Claude>,
        instructions: String,
        model: Option<String>,
        _file: NamedTempFile,
    },
    Doubao {
        timeout: Duration,
        instructions: String,
        model: Option<String>,
        effort: Option<String>,
        conversation: Option<String>,
    },
}

pub(super) struct Worker {
    target: Target,
    transport: Transport,
    // Keep files alive through close(), also on eviction and cancellation.
    _workspace: TempDir,
    turns: u32,
}

#[derive(Clone, Copy)]
enum Dialect {
    Flag(&'static str),
    Antigravity {
        customizations: bool,
        telemetry: bool,
    },
}

type BinaryCache = HashMap<(Agent, PathBuf), (SystemTime, u64, Dialect)>;

#[derive(Default)]
pub(super) struct Compatibility(Mutex<BinaryCache>);

impl Compatibility {
    async fn connect(&self, agent: Agent, opts: Options) -> Result<Client<Acp>> {
        if !matches!(agent, Agent::Antigravity | Agent::Gemini | Agent::Qwen) {
            return Client::acp(opts, agent.acp_args().iter().copied()).await;
        }
        let key = (agent, opts.executable.clone());
        let stamp = fs::metadata(&opts.executable)
            .ok()
            .and_then(|m| Some((m.modified().ok()?, m.len())));
        let cached = self
            .0
            .lock()
            .get(&key)
            .copied()
            .filter(|(time, size, _)| stamp == Some((*time, *size)))
            .map(|(_, _, d)| d);
        let remember = |dialect| {
            if let Some((time, size)) = stamp {
                let mut cache = self.0.lock();
                if cache.len() >= 64 {
                    cache.clear();
                }
                cache.insert(key.clone(), (time, size, dialect));
            }
        };
        if agent == Agent::Antigravity {
            let dialect = if let Some(dialect) = cached {
                dialect
            } else {
                let help = discovery::query(
                    &opts.executable,
                    &opts.env,
                    &["acp", "--help"],
                    Duration::from_secs(15),
                )
                .await
                .unwrap_or_default();
                let dialect = Dialect::antigravity(&help)?;
                if !help.trim().is_empty() {
                    remember(dialect);
                }
                dialect
            };
            let args = dialect.agent_args(&opts)?;
            return Client::acp(opts, args).await;
        }

        // Only negotiate the launch switch on an explicit parser diagnostic.
        // Never retry initialization failures of other kinds or replay a turn.
        let mut flags = ["--acp", "--experimental-acp"];
        if matches!(cached, Some(Dialect::Flag("--experimental-acp"))) {
            flags.reverse();
        }
        for flag in flags {
            match Client::acp(opts.clone(), [flag]).await {
                Ok(client) => {
                    remember(Dialect::Flag(flag));
                    return Ok(client);
                }
                Err(Error::Rejected {
                    code: RejectionCode::RuntimeExited,
                    reason,
                }) if rejected_switch(&reason) => {}
                Err(err) => return Err(err),
            }
        }
        self.0.lock().remove(&key);
        Err(Error::unsupported(
            "acp",
            "neither ACP switch is supported by this CLI version",
        ))
    }
}

fn rejected_switch(message: &str) -> bool {
    message.lines().any(|line| {
        let line = line.to_ascii_lowercase();
        line.split_once("unknown argument")
            .is_some_and(|(_, rest)| {
                rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
                    .any(|s| {
                        matches!(
                            s.trim_start_matches('-'),
                            "acp" | "experimental-acp" | "experimentalacp"
                        )
                    })
            })
    })
}

impl Dialect {
    fn antigravity(help: &str) -> Result<Self> {
        let flags: HashSet<_> = help
            .split_whitespace()
            .map(|s| s.trim_end_matches(','))
            .collect();
        if !help.trim().is_empty()
            && !flags.contains("--agent")
            && !help.to_ascii_lowercase().contains("agent client protocol")
        {
            return Err(Error::unsupported(
                "acp",
                "this agy version has no ACP server",
            ));
        }
        Ok(Self::Antigravity {
            customizations: flags.contains("--include-default-customizations"),
            telemetry: flags.contains("--disable-telemetry")
                || flags.contains("--disable_telemetry"),
        })
    }

    fn agent_args(self, opts: &Options) -> Result<Vec<String>> {
        let name = &opts.client_name;
        if name.len() > 64
            || !name.starts_with(|c: char| c.is_ascii_alphanumeric())
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        {
            return Err(Error::invalid(
                "Antigravity needs a simple alphanumeric agent name",
            ));
        }
        let folder = opts.cwd.join(".agents/agents").join(name);
        fs::create_dir_all(&folder)?;
        fs::write(
            folder.join("agent.md"),
            format!(
                r#"---
name: "{name}"
description: Text response agent
mainAgent: true
subagent: false
tools: []
inheritMcp: false
inheritCustomizations: false
excludeDefaultComponents: true
---
Respond in plain text without tools.
"#
            ),
        )?;
        let mut args: Vec<_> = Agent::Antigravity
            .acp_args()
            .iter()
            .map(|s| s.to_string())
            .collect();
        args.push(name.clone());
        if let Self::Antigravity {
            customizations,
            telemetry,
        } = self
        {
            if customizations {
                args.push("--include-default-customizations=false".into());
            }
            if telemetry {
                args.push("--disable-telemetry".into());
            }
        }
        Ok(args)
    }
}

/// Some Antigravity versions return a normal stop with a final warning
/// instead of an RPC error. Only an actual trailing status line qualifies.
pub fn antigravity_error(text: &str) -> Option<&str> {
    let last = text.trim_end().lines().next_back()?.trim_start();
    let status = last.strip_prefix('⚠')?.trim_start();
    [
        "RESOURCE_EXHAUSTED",
        "PERMISSION_DENIED",
        "Verification Required",
        "Agent execution terminated",
        "Individual quota reached",
        "Third-party quota reached",
        "There was a network issue",
        "Your AI credits balance",
        "This service has been disabled",
        "Our servers are experiencing high traffic",
    ]
    .iter()
    .any(|prefix| status.starts_with(prefix))
    .then_some(last)
}

pub(super) async fn cancelled(flag: &AtomicBool) {
    while !flag.load(Ordering::Acquire) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

impl Worker {
    pub(super) async fn start(
        target: &Target,
        settings: &PoolOptions,
        cache: &Compatibility,
        prompt: Prompt<'_>,
    ) -> Result<Self> {
        target.validate()?;
        let workspace = workspace()?;
        let mut opts = Options::new(&target.executable, workspace.path());
        opts.client_name.clone_from(&settings.client_name);
        opts.client_version.clone_from(&settings.client_version);
        opts.timeout = settings.timeout;
        opts.env.clone_from(&target.env);
        target.agent.configure(&mut opts.env);
        let transport = match target.agent {
            Agent::Claude => {
                let mut file = tempfile::Builder::new().suffix(".txt").tempfile()?;
                file.write_all(prompt.instructions.as_bytes())?;
                Transport::Claude {
                    client: Client::claude(opts, file.path(), prompt.model)?,
                    instructions: prompt.instructions.to_owned(),
                    model: prompt.model.map(str::to_owned),
                    _file: file,
                }
            }
            Agent::Codex => Transport::Codex(Client::codex(opts).await?),
            Agent::Doubao => Transport::Doubao {
                timeout: settings.timeout,
                instructions: prompt.instructions.to_owned(),
                model: prompt.model.map(str::to_owned),
                effort: prompt.effort.map(str::to_owned),
                conversation: None,
            },
            agent => {
                opts.idle_timeout = settings.acp_idle_timeout;
                Transport::Acp(cache.connect(agent, opts).await?)
            }
        };
        Ok(Self {
            target: target.clone(),
            transport,
            _workspace: workspace,
            turns: 0,
        })
    }

    pub(super) fn matches(&self, target: &Target, prompt: Prompt<'_>) -> bool {
        &self.target == target
            && match &self.transport {
                Transport::Claude {
                    instructions,
                    model,
                    ..
                } => instructions == prompt.instructions && model.as_deref() == prompt.model,
                Transport::Doubao {
                    instructions,
                    model,
                    effort,
                    ..
                } => {
                    instructions == prompt.instructions
                        && model.as_deref() == prompt.model
                        && effort.as_deref() == prompt.effort
                }
                _ => true,
            }
    }

    pub(super) fn reusable(&self, settings: &PoolOptions) -> bool {
        match &self.transport {
            Transport::Claude { client, .. } => {
                self.turns < settings.claude_turns && client.is_alive()
            }
            Transport::Acp(c) => c.is_alive(),
            Transport::Codex(c) => c.is_alive(),
            Transport::Doubao { .. } => true,
        }
    }

    pub(super) fn prepare(&mut self) {
        if let Transport::Acp(client) = &mut self.transport {
            client.prepare();
        }
    }

    pub(super) async fn close(self) {
        let _ = match self.transport {
            Transport::Claude { client, _file, .. } => client.close().await,
            Transport::Codex(client) => client.close().await,
            Transport::Acp(client) => client.close().await,
            Transport::Doubao { .. } => Ok(()),
        };
    }

    pub(super) async fn models(mut self) -> Result<Vec<Model>> {
        let result = match &mut self.transport {
            Transport::Codex(client) => client.models().await.map(|m| Model::from_codex(&m)),
            Transport::Acp(client) => client
                .session()
                .await
                .map(|session| Model::from_acp(session.metadata())),
            Transport::Claude { .. } => Ok(Vec::new()),
            Transport::Doubao { .. } => doubao_models(&self.target).await,
        };
        self.close().await;
        result
    }

    pub(super) async fn ask(
        &mut self,
        prompt: Prompt<'_>,
        flag: &AtomicBool,
        delta: impl FnMut(&str),
    ) -> Result<String> {
        self.turns = self.turns.saturating_add(1);
        match &mut self.transport {
            Transport::Codex(c) => c.prompt(prompt, cancelled(flag), delta).await,
            Transport::Claude { client, .. } => {
                client.prompt_with_images(prompt.text, prompt.images, cancelled(flag), delta).await
            }
            Transport::Acp(client) => {
                let open = async {
                    let session = client.session().await?;
                    session.configure(self.target.agent, prompt).await?;
                    Ok::<_, Error>(session)
                };
                let session = tokio::select! {
                    biased;
                    _ = cancelled(flag) => return Err(Error::Cancelled),
                    session = open => session?,
                };
                let combined;
                let input = if prompt.instructions.is_empty() {
                    prompt.text
                } else {
                    combined = format!("{}\n\n---\n\n{}", prompt.instructions, prompt.text);
                    &combined
                };
                let answer = session.prompt_with_images(input, prompt.images, cancelled(flag), delta).await?;
                if self.target.agent == Agent::Antigravity
                    && let Some(line) = antigravity_error(&answer)
                {
                    return Err(Error::protocol(client.diagnostic(line)));
                }
                Ok(answer)
            }
            Transport::Doubao {
                timeout,
                conversation,
                ..
            } => {
                doubao_ask(
                    &self.target,
                    &self._workspace,
                    *timeout,
                    prompt,
                    conversation,
                    flag,
                    delta,
                )
                .await
            }
        }
    }
}

const DOUBAO_EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];
const DOUBAO_MAX_INLINE_MESSAGE: usize = 6000;

fn first_json(text: &str) -> Option<Value> {
    let start = text.find('{')?;
    serde_json::Deserializer::from_str(&text[start..])
        .into_iter::<Value>()
        .next()?
        .ok()
}

fn doubao_reason(value: &Value, fallback: &str) -> String {
    let message = value["message"]
        .as_str()
        .or_else(|| value["error"].as_str())
        .unwrap_or_default()
        .replace('_', " ");
    let reason = if message.trim().is_empty() {
        fallback.trim()
    } else {
        message.trim()
    };
    reason.chars().take(1000).collect()
}

/// Sip 的 `flatten()` 把完整历史拼成带标题的对话文本；复用会话时只取最后一轮。
fn doubao_latest_user(text: &str) -> &str {
    const HEADER: &str = "以下是到目前为止的对话，请回答最后一个问题。\n\n";
    let Some(rest) = text.strip_prefix(HEADER) else {
        return text;
    };
    let Some(pos) = rest.rfind("【用户】\n") else {
        return text;
    };
    rest[pos + "【用户】\n".len()..].trim_end()
}

fn doubao_conversation_gone(value: &Value) -> bool {
    let code = value["error"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_lowercase();
    if matches!(
        code.as_str(),
        "conversation_not_found"
            | "conversation_not_exist"
            | "conversation_expired"
            | "session_not_found"
    ) {
        return true;
    }
    let message = value["message"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_lowercase();
    doubao_stale_message(&message)
}

fn doubao_raw_conversation_gone(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower
        .lines()
        .any(|line| doubao_stale_message(line.trim()))
}

fn doubao_stale_message(message: &str) -> bool {
    let message = message.trim_start_matches("doubao:").trim_start();
    let message = message.strip_prefix("doubao ").unwrap_or(message).trim_start();
    message.starts_with("conversation")
        && ["not found", "not exist", "expired", "missing"]
            .iter()
            .any(|needle| message.contains(needle))
}

async fn doubao_models(target: &Target) -> Result<Vec<Model>> {
    let result = discovery::run_command(
        &target.executable,
        &target.env,
        None,
        ["headless", "models", "--json"],
        Duration::from_secs(30),
        None,
    )
    .await?;
    if result.timed_out {
        return Err(Error::Timeout("model list".into()));
    }
    let value = first_json(&result.output);
    if !result.success {
        return Err(Error::Rejected {
            code: RejectionCode::RuntimeExited,
            reason: value
                .as_ref()
                .map(|value| doubao_reason(value, &result.output))
                .unwrap_or_else(|| result.output.trim().chars().take(1000).collect()),
        });
    }
    let value = value.ok_or_else(|| Error::protocol("missing Doubao model list"))?;
    let entries = value["models"]
        .as_array()
        .ok_or_else(|| Error::protocol("missing Doubao model list"))?;
    Ok(entries
        .iter()
        .filter(|entry| entry["available"] != false)
        .filter(|entry| {
            entry["modes"].as_array().is_none_or(|modes| {
                modes.iter().any(|mode| mode.as_str() == Some("work"))
            })
        })
        .filter_map(|entry| {
            // `sessions create --model` takes the display name, not the numeric id.
            let name = entry["name"]
                .as_str()
                .or_else(|| entry["id"].as_str())?
                .trim();
            if name.is_empty() {
                return None;
            }
            Some(Model {
                id: name.to_owned(),
                name: name.to_owned(),
                efforts: DOUBAO_EFFORTS.iter().map(|s| s.to_string()).collect(),
                default_effort: None,
            })
        })
        .collect())
}

async fn doubao_ask(
    target: &Target,
    workspace: &TempDir,
    timeout: Duration,
    prompt: Prompt<'_>,
    conversation: &mut Option<String>,
    flag: &AtomicBool,
    mut delta: impl FnMut(&str),
) -> Result<String> {
    let create_text = if prompt.instructions.is_empty() {
        prompt.text.to_owned()
    } else {
        format!("{}\n\n---\n\n{}", prompt.instructions, prompt.text)
    };
    // 复用豆包会话时只发最后一轮用户消息，避免把完整历史在服务端重复累积。
    let send_text = doubao_latest_user(prompt.text).to_owned();
    let budget = timeout.max(Duration::from_secs(5));
    let mut retried = false;
    loop {
        let sending = conversation.is_some();
        let text = if sending { &send_text } else { &create_text };
        let mut attachments = Vec::new();
        let message = if text.chars().count() <= DOUBAO_MAX_INLINE_MESSAGE {
            text.clone()
        } else {
            let path = workspace.path().join("prompt.txt");
            fs::write(&path, text)?;
            attachments.push(path.to_string_lossy().into_owned());
            "请阅读附件，并严格按附件中的全部要求完成任务，只输出最终回答。".to_owned()
        };
        for (index, data) in prompt.images.iter().enumerate() {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data.trim())
                .map_err(|_| Error::invalid("Doubao image attachment is not valid base64"))?;
            let path = workspace.path().join(format!("image-{index}.jpg"));
            fs::write(&path, bytes)?;
            attachments.push(path.to_string_lossy().into_owned());
        }
        let mut args: Vec<String> = vec!["headless".into(), "sessions".into()];
        if let Some(id) = conversation.as_deref() {
            args.push("send".into());
            args.push(id.to_owned());
        } else {
            args.push("create".into());
        }
        for path in &attachments {
            args.push("--attach".into());
            args.push(path.clone());
        }
        args.extend(["--runtime".into(), "cloud".into()]);
        if !sending {
            args.extend(["--mode".into(), "work".into()]);
        }
        if let Some(model) = prompt.model.filter(|m| !m.trim().is_empty()) {
            args.push("--model".into());
            args.push(model.to_owned());
        }
        if let Some(effort) = prompt.effort.filter(|e| !e.trim().is_empty()) {
            args.push("--reasoning".into());
            args.push(effort.to_owned());
        }
        args.extend(["--wait".into(), "--json".into()]);
        args.push("--timeout".into());
        args.push(budget.as_secs().max(1).to_string());
        // A leading dash would be parsed as an option; `--` ends option parsing.
        args.push("--".into());
        args.push(message);
        let result = tokio::select! {
            biased;
            _ = cancelled(flag) => return Err(Error::Cancelled),
            result = discovery::run_command(
                &target.executable,
                &target.env,
                Some(workspace.path()),
                args,
                budget + Duration::from_secs(10),
                None,
            ) => result?,
        };
        if result.timed_out {
            return Err(Error::Timeout("response".into()));
        }
        let value = first_json(&result.output);
        if let Some(value) = &value
            && value["status"].as_str() == Some("completed")
        {
            if let Some(id) = value["conversationId"].as_str().filter(|id| !id.is_empty()) {
                *conversation = Some(id.to_owned());
            }
            let answer = value["reply"]["text"].as_str().unwrap_or_default().trim();
            if !answer.is_empty() {
                delta(answer);
            }
            return Ok(answer.to_owned());
        }
        let stale = match &value {
            Some(value) => doubao_conversation_gone(value),
            None => doubao_raw_conversation_gone(&result.output),
        };
        if sending && !retried && stale {
            *conversation = None;
            retried = true;
            continue;
        }
        if let Some(value) = &value {
            let status = value["status"].as_str().unwrap_or_default();
            let error = value["error"].as_str().unwrap_or_default();
            if error == "timeout" || status == "timeout" {
                return Err(Error::Timeout("response".into()));
            }
            if !result.success || !status.is_empty() {
                return Err(Error::Rejected {
                    code: RejectionCode::RuntimeExited,
                    reason: doubao_reason(value, &result.output),
                });
            }
        }
        if !result.success {
            return Err(Error::Rejected {
                code: RejectionCode::RuntimeExited,
                reason: result.output.trim().chars().take(1000).collect(),
            });
        }
        return Err(Error::protocol(
            result.output.trim().chars().take(1000).collect::<String>(),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAKE: &str = r##"
const fs = require("node:fs");
const args = process.argv.slice(2);
const log = process.env.DOUBAO_FAKE_LOG;
if (log) fs.appendFileSync(log, JSON.stringify(args) + "\n");
const mode = process.env.DOUBAO_FAKE_MODE || "ok";
if (args.join(" ") === "--version") {
    console.log("0.23.4");
    process.exit(0);
}
if (args[0] === "headless" && args[1] === "status") {
    console.log(JSON.stringify({ platform: "headless", loggedIn: mode !== "logged-out" }));
    process.exit(0);
}
if (args[0] === "headless" && args[1] === "models") {
    console.log(JSON.stringify({
        platform: "headless",
        models: [
            { id: "9", name: "自动", available: true, modes: ["work"] },
            { id: "seed-2-2", name: "Seed", available: true, modes: ["work"] },
            { id: "chat", name: "ChatOnly", available: true, modes: ["chat"] },
            { id: "hidden", name: "Hidden", available: false, modes: ["work"] },
        ],
    }));
    process.exit(0);
}
if (args[0] === "headless" && args[1] === "sessions" && (args[2] === "create" || args[2] === "send")) {
    if (mode === "fail") {
        console.error("login required");
        process.exit(3);
    }
    if (mode === "bad-status") {
        console.log(JSON.stringify({ status: "failed", error: "rate_limit", message: "rate_limit reached" }));
        process.exit(1);
    }
    if (mode === "timeout") {
        console.log(JSON.stringify({ status: "unknown", error: "timeout", message: "Headless request timed out" }));
        process.exit(1);
    }
    if (mode === "stale" && args[2] === "send") {
        console.error("doubao: Doubao conversation was not found");
        process.exit(1);
    }
    const attachments = [];
    for (let i = 0; i < args.length; i++) {
        if (args[i] === "--attach") attachments.push(args[i + 1]);
    }
    const marker = args.indexOf("--");
    const message = marker >= 0 ? args[marker + 1] : "";
    const state = process.env.DOUBAO_FAKE_STATE;
    const previous = state && fs.existsSync(state) ? fs.readFileSync(state, "utf8") : "";
    if (state) fs.writeFileSync(state, message);
    const send = args[2] === "send";
    const id = send ? args[3] : "conv-1";
    let text;
    if (attachments.some((p) => p.endsWith(".jpg"))) {
        text = "IMAGE";
    } else if (attachments.length > 0) {
        text = "ATTACH:" + attachments.map((p) => fs.readFileSync(p, "utf8")).join("~");
    } else if (send) {
        text = `SEND:${id}:${message}|PREV:${previous}`;
    } else {
        text = "ECHO:" + message;
    }
    console.log(JSON.stringify({ status: "completed", conversationId: id, reply: { text } }));
    process.exit(0);
}
console.error("unexpected args: " + args.join(" "));
process.exit(2);
"##;

    fn fake_target(mode: &str, log: &Path) -> (TempDir, Target) {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path();
        fs::write(bin.join("fake.cjs"), FAKE).unwrap();
        let exe = if cfg!(windows) {
            let shim = bin.join("doubao.cmd");
            fs::write(&shim, "@node \"%~dp0fake.cjs\" %*\r\n").unwrap();
            shim
        } else {
            let shim = bin.join("doubao");
            fs::write(
                &shim,
                "#!/bin/sh\nexec node \"$(dirname \"$0\")/fake.cjs\" \"$@\"\n",
            )
            .unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = fs::metadata(&shim).unwrap().permissions();
                perms.set_mode(0o755);
                fs::set_permissions(&shim, perms).unwrap();
            }
            shim
        };
        let mut target = Target::new(Agent::Doubao, exe);
        target
            .env
            .insert("DOUBAO_FAKE_MODE".into(), Some(mode.to_owned()));
        target.env.insert(
            "DOUBAO_FAKE_LOG".into(),
            Some(log.to_string_lossy().into_owned()),
        );
        target.env.insert(
            "DOUBAO_FAKE_STATE".into(),
            Some(log.with_extension("state").to_string_lossy().into_owned()),
        );
        (dir, target)
    }

    fn logged(log: &Path) -> Vec<Vec<String>> {
        fs::read_to_string(log)
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn session_args(log: &Path) -> Vec<String> {
        logged(log)
            .into_iter()
            .rfind(|args| args.get(0).map(String::as_str) == Some("headless")
                && args.get(1).map(String::as_str) == Some("sessions"))
            .expect("no sessions create invocation")
    }

    #[tokio::test]
    async fn probe_models_and_complete() {
        let logs = tempfile::tempdir().unwrap();
        let log = logs.path().join("args.jsonl");
        let (_dir, target) = fake_target("ok", &log);
        let pool = Pool::default();
        assert!(matches!(pool.probe(&target).await.unwrap(), Login::Ready));
        let models = pool.models(&target).await.unwrap();
        assert_eq!(
            models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["自动", "Seed"]
        );
        assert_eq!(models[0].name, "自动");
        assert_eq!(
            models[0].efforts,
            ["low", "medium", "high", "xhigh", "max"]
        );
        let mut chunks = Vec::new();
        let answer = pool
            .complete(
                &target,
                Prompt {
                    text: "你好",
                    model: Some("Seed"),
                    effort: Some("high"),
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |s| chunks.push(s.to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(answer, "ECHO:你好");
        assert_eq!(chunks.concat(), answer);
        let args = session_args(&log);
        assert_eq!(args[args.len() - 2], "--");
        assert_eq!(args[args.len() - 1], "你好");
        for expected in [
            "--runtime", "cloud", "--mode", "work", "--model", "Seed", "--reasoning", "high",
            "--wait", "--json", "--timeout",
        ] {
            assert!(args.iter().any(|a| a == expected), "missing {expected}: {args:?}");
        }
        assert!(!args.iter().any(|a| a == "--attach"));
        let history = "以下是到目前为止的对话，请回答最后一个问题。\n\n【用户】\n你好\n\n【助手】\nECHO:你好\n\n【用户】\n- hello\n\n";
        let follow_up = pool
            .complete(
                &target,
                Prompt {
                    text: history,
                    model: Some("Seed"),
                    effort: Some("high"),
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(follow_up, "SEND:conv-1:- hello|PREV:你好");
        let sent = session_args(&log);
        assert_eq!(sent[2], "send");
        assert_eq!(sent[3], "conv-1");
        assert!(sent.contains(&"--".to_string()));
        assert!(!sent.iter().any(|a| a == "--mode"));
        pool.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn long_prompt_and_images_become_attachments() {
        let logs = tempfile::tempdir().unwrap();
        let log = logs.path().join("args.jsonl");
        let (_dir, target) = fake_target("ok", &log);
        let pool = Pool::default();
        let long = "长".repeat(DOUBAO_MAX_INLINE_MESSAGE + 10);
        let answer = pool
            .complete(
                &target,
                Prompt {
                    text: &long,
                    instructions: "系统指令",
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(answer, format!("ATTACH:系统指令\n\n---\n\n{long}"));
        let args = session_args(&log);
        assert!(args.iter().any(|a| a == "--attach"), "{args:?}");
        assert!(!args.iter().any(|a| a.contains("长长长")));
        let image = base64::engine::general_purpose::STANDARD.encode([0xFF, 0xD8, 0xFF, 0xD9]);
        let answer = pool
            .complete(
                &target,
                Prompt {
                    text: "看图",
                    images: std::slice::from_ref(&image),
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(answer, "IMAGE");
        pool.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn logged_out_and_failed_runs_are_reported() {
        let logs = tempfile::tempdir().unwrap();
        let log = logs.path().join("args.jsonl");
        let (_dir, target) = fake_target("logged-out", &log);
        let pool = Pool::default();
        assert!(matches!(
            pool.probe(&target).await.unwrap(),
            Login::NeedsLogin
        ));
        let (_dir2, failed) = fake_target("fail", &log);
        let err = pool
            .complete(
                &failed,
                Prompt {
                    text: "hi",
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&err, Error::Rejected { code: RejectionCode::RuntimeExited, reason } if reason.contains("login required")),
            "{err:?}"
        );
        let (_dir3, bad) = fake_target("bad-status", &log);
        let err = pool
            .complete(
                &bad,
                Prompt {
                    text: "hi",
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&err, Error::Rejected { code: RejectionCode::RuntimeExited, reason } if reason.contains("rate limit")),
            "{err:?}"
        );
        let (_dir4, timed_out) = fake_target("timeout", &log);
        let err = pool
            .complete(
                &timed_out,
                Prompt {
                    text: "hi",
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Timeout(_)), "{err:?}");
        let stale_log = logs.path().join("stale.jsonl");
        let (_dir5, stale) = fake_target("stale", &stale_log);
        let first = pool
            .complete(
                &stale,
                Prompt {
                    text: "first",
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(first, "ECHO:first");
        let second = pool
            .complete(
                &stale,
                Prompt {
                    text: "second",
                    ..Prompt::default()
                },
                Default::default(),
                |_| {},
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(second, "ECHO:second");
        let sessions: Vec<_> = logged(&stale_log)
            .into_iter()
            .filter(|args| args.get(1).map(String::as_str) == Some("sessions"))
            .collect();
        assert_eq!(
            sessions.iter().filter(|args| args[2] == "send").count(),
            1
        );
        assert_eq!(
            sessions.iter().filter(|args| args[2] == "create").count(),
            2
        );
        pool.shutdown(Duration::from_secs(2)).await;
    }
}
