use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const EMBEDDING_BACKEND_ENV: &str = "CLAUDE_MEMORY_EMBEDDING_BACKEND";
const EMBEDDING_MODEL_ENV: &str = "CLAUDE_MEMORY_EMBEDDING_MODEL";
const VECTOR_SIZE_ENV: &str = "CLAUDE_MEMORY_VECTOR_SIZE";
const COLLECTION_ENV: &str = "CLAUDE_MEMORY_COLLECTION";
const QUERY_INSTRUCTION_ENV: &str = "CLAUDE_MEMORY_QUERY_INSTRUCTION";

static CONFIG: OnceLock<Config> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingBackend {
    Ollama,
    OpenRouter,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingConfig {
    pub backend: EmbeddingBackend,
    pub model: String,
    pub vector_size: u64,
    pub collection: String,
    pub query_instruction: Option<String>,
    /// OpenRouter provider slugs a request may route to; empty allows any provider.
    pub providers: Vec<String>,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            backend: EmbeddingBackend::Ollama,
            model: "qwen3-embedding:0.6b-ctx2048".to_string(),
            vector_size: 1024,
            collection: "claude-session-history".to_string(),
            query_instruction: None,
            providers: Vec::new(),
        }
    }
}

pub fn embedding_config() -> Result<EmbeddingConfig> {
    resolve_embedding_config_for_config(load(), |key| std::env::var(key).ok())
}

pub fn resolve_embedding_config<F>(get: F) -> Result<EmbeddingConfig>
where
    F: Fn(&str) -> Option<String>,
{
    resolve_embedding_config_for_config(&Config::default(), get)
}

fn resolve_embedding_config_for_config<F>(config: &Config, get: F) -> Result<EmbeddingConfig>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(error) = &config.embedding_error {
        bail!("{error}");
    }

    let mut embedding = config.embedding.clone().unwrap_or_default();

    if let Some(value) = get(EMBEDDING_BACKEND_ENV) {
        embedding.backend = parse_backend(&value, EMBEDDING_BACKEND_ENV)?;
    }
    if let Some(value) = get(EMBEDDING_MODEL_ENV) {
        validate_nonblank(EMBEDDING_MODEL_ENV, &value)?;
        embedding.model = value;
    }
    if let Some(value) = get(VECTOR_SIZE_ENV) {
        embedding.vector_size = parse_vector_size(&value, VECTOR_SIZE_ENV)?;
    }
    if let Some(value) = get(COLLECTION_ENV) {
        validate_nonblank(COLLECTION_ENV, &value)?;
        embedding.collection = value;
    }
    if let Some(value) = get(QUERY_INSTRUCTION_ENV) {
        validate_nonblank(QUERY_INSTRUCTION_ENV, &value)?;
        embedding.query_instruction = Some(value);
    }

    Ok(embedding)
}

fn parse_embedding_config(table: &toml::Table) -> Result<Option<EmbeddingConfig>> {
    let Some(value) = table.get("embedding") else {
        return Ok(None);
    };
    let section = value
        .as_table()
        .ok_or_else(|| anyhow::anyhow!("invalid [embedding]: expected a table"))?;

    let backend_value = required_file_string(section, "backend")?;
    let model = required_file_string(section, "model")?;
    let vector_size = required_file_vector_size(section, "vector_size")?;
    let collection = required_file_string(section, "collection")?;
    let query_instruction = optional_file_string(section, "query_instruction")?;
    let providers = optional_file_string_list(section, "providers")?;

    Ok(Some(EmbeddingConfig {
        backend: parse_backend(&backend_value, "embedding.backend")?,
        model,
        vector_size,
        collection,
        query_instruction,
        providers,
    }))
}

fn required_file_string(table: &toml::Table, key: &str) -> Result<String> {
    let value = table
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("invalid embedding.{key}: value is required"))?;
    parse_file_string(value, &format!("embedding.{key}"))
}

fn optional_file_string(table: &toml::Table, key: &str) -> Result<Option<String>> {
    table
        .get(key)
        .map(|value| parse_file_string(value, &format!("embedding.{key}")))
        .transpose()
}

fn optional_file_string_list(table: &toml::Table, key: &str) -> Result<Vec<String>> {
    let Some(value) = table.get(key) else {
        return Ok(Vec::new());
    };
    let key = format!("embedding.{key}");
    let values = value
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("invalid {key}: expected an array of strings"))?;
    if values.is_empty() {
        bail!("invalid {key}: expected at least one value");
    }
    values
        .iter()
        .map(|value| parse_file_string(value, &key))
        .collect()
}

fn parse_file_string(value: &toml::Value, key: &str) -> Result<String> {
    let value = value
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("invalid {key}: expected a string"))?;
    validate_nonblank(key, value)?;
    Ok(value.to_string())
}

fn required_file_vector_size(table: &toml::Table, key: &str) -> Result<u64> {
    let value = table
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("invalid embedding.{key}: value is required"))?;
    let value = value
        .as_integer()
        .ok_or_else(|| anyhow::anyhow!("invalid embedding.{key}: expected a positive integer"))?;
    if value <= 0 {
        bail!("invalid embedding.{key}: expected a positive integer");
    }
    Ok(value as u64)
}

fn parse_backend(value: &str, key: &str) -> Result<EmbeddingBackend> {
    match value {
        "ollama" => Ok(EmbeddingBackend::Ollama),
        "openrouter" => Ok(EmbeddingBackend::OpenRouter),
        _ => bail!("invalid {key}: expected `ollama` or `openrouter`, got `{value}`"),
    }
}

fn parse_vector_size(value: &str, key: &str) -> Result<u64> {
    let vector_size = value
        .parse::<u64>()
        .map_err(|_| anyhow::anyhow!("invalid {key}: expected a positive integer"))?;
    if vector_size == 0 {
        bail!("invalid {key}: expected a positive integer");
    }
    Ok(vector_size)
}

fn validate_nonblank(key: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        bail!("invalid {key}: value must not be blank");
    }
    Ok(())
}

#[derive(Debug)]
pub struct Config {
    pub search: SearchConfig,
    embedding: Option<EmbeddingConfig>,
    embedding_error: Option<String>,
    qdrant_api_key_file: std::result::Result<Option<PathBuf>, String>,
    projects: std::result::Result<ProjectsConfig, String>,
}

/// `[projects]`: optional registry file plus per-project cwd prefixes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProjectsConfig {
    pub registry: Option<PathBuf>,
    pub prefixes: BTreeMap<String, Vec<String>>,
}

/// The Qdrant API key from `[qdrant] api_key_file`; `None` when not configured.
pub fn qdrant_api_key() -> Result<Option<String>> {
    match &load().qdrant_api_key_file {
        Err(error) => bail!("{error}"),
        Ok(None) => Ok(None),
        Ok(Some(path)) => read_api_key_file(path).map(Some),
    }
}

/// The env-file line the Qdrant unit loads via `EnvironmentFile`.
const QDRANT_API_KEY_VAR: &str = "QDRANT__SERVICE__API_KEY=";

/// Read the `QDRANT__SERVICE__API_KEY=` value from the Qdrant env file.
/// Errors name the path, never the contents.
pub fn read_api_key_file(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read qdrant.api_key_file {}", path.display()))?;
    let key = raw
        .lines()
        .find_map(|line| line.trim().strip_prefix(QDRANT_API_KEY_VAR))
        .map(str::trim)
        .unwrap_or("");
    if key.is_empty() {
        bail!(
            "qdrant.api_key_file {} has no non-blank {QDRANT_API_KEY_VAR} line",
            path.display()
        );
    }
    Ok(key.to_string())
}

pub fn projects_config() -> Result<ProjectsConfig> {
    load()
        .projects
        .clone()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

fn parse_qdrant_config(table: &toml::Table) -> Result<Option<PathBuf>> {
    let Some(section) = optional_section(table, "qdrant")? else {
        return Ok(None);
    };
    section
        .get("api_key_file")
        .map(|value| parse_file_string(value, "qdrant.api_key_file").map(PathBuf::from))
        .transpose()
}

fn parse_projects_config(table: &toml::Table) -> Result<ProjectsConfig> {
    let Some(section) = optional_section(table, "projects")? else {
        return Ok(ProjectsConfig::default());
    };
    let registry = section
        .get("registry")
        .map(|value| parse_file_string(value, "projects.registry").map(PathBuf::from))
        .transpose()?;
    let mut prefixes = BTreeMap::new();
    if let Some(value) = section.get("prefixes") {
        let table = value
            .as_table()
            .context("invalid [projects.prefixes]: expected a table")?;
        for (project, list) in table {
            let key = format!("projects.prefixes.{project}");
            let list = list
                .as_array()
                .with_context(|| format!("invalid {key}: expected an array of strings"))?;
            let values = list
                .iter()
                .map(|value| parse_file_string(value, &key))
                .collect::<Result<Vec<_>>>()?;
            prefixes.insert(project.clone(), values);
        }
    }
    Ok(ProjectsConfig { registry, prefixes })
}

fn optional_section<'a>(table: &'a toml::Table, name: &str) -> Result<Option<&'a toml::Table>> {
    table
        .get(name)
        .map(|value| {
            value
                .as_table()
                .with_context(|| format!("invalid [{name}]: expected a table"))
        })
        .transpose()
}

#[derive(Debug)]
pub struct SearchConfig {
    pub enabled: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            search: SearchConfig { enabled: false },
            embedding: None,
            embedding_error: None,
            qdrant_api_key_file: Ok(None),
            projects: Ok(ProjectsConfig::default()),
        }
    }
}

pub fn load() -> &'static Config {
    CONFIG.get_or_init(load_inner)
}

pub fn search_enabled() -> bool {
    load().search.enabled
}

fn load_inner() -> Config {
    let Some(config_dir) = dirs::config_dir() else {
        return Config::default();
    };
    let path = config_dir.join("claude-memory/config.toml");
    let raw = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Config::default(),
        Err(e) => {
            log_warn(&format!("config read error {}: {e}", path.display()));
            return Config::default();
        }
    };
    parse_config(&raw)
}

fn parse_config(raw: &str) -> Config {
    let table = match toml::from_str::<toml::Table>(raw) {
        Ok(table) => table,
        Err(e) => {
            log_warn(&format!("config parse error: {e}"));
            return Config::default();
        }
    };
    let (embedding, embedding_error) = match parse_embedding_config(&table) {
        Ok(embedding) => (embedding, None),
        Err(error) => (None, Some(format!("{error:#}"))),
    };
    Config {
        search: SearchConfig {
            enabled: table_enabled(&table, "search"),
        },
        embedding,
        embedding_error,
        qdrant_api_key_file: parse_qdrant_config(&table).map_err(|error| format!("{error:#}")),
        projects: parse_projects_config(&table).map_err(|error| format!("{error:#}")),
    }
}

fn table_enabled(table: &toml::Table, section: &str) -> bool {
    table
        .get(section)
        .and_then(|v| v.get("enabled"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

pub(crate) const LOG_PATH: &str = "/tmp/claude/claude-memory.log";

fn log_warn(msg: &str) {
    use std::io::Write;
    let log_path = LOG_PATH;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    {
        let _ = writeln!(f, "[claude-memory config] WARN: {msg}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_search_disabled() {
        let cfg = Config::default();
        assert!(!cfg.search.enabled);
    }

    #[test]
    fn parse_search_enabled_true() {
        let cfg = parse_config("[search]\nenabled = true");
        assert!(cfg.search.enabled);
    }

    #[test]
    fn parse_malformed_toml_returns_default() {
        let cfg = parse_config("not = [ valid toml !!!@#");
        assert!(!cfg.search.enabled);
    }

    #[test]
    fn embedding_config_uses_current_defaults() {
        let cfg = resolve_embedding_config(|_| None).unwrap();

        assert_eq!(cfg.backend, EmbeddingBackend::Ollama);
        assert_eq!(cfg.model, "qwen3-embedding:0.6b-ctx2048");
        assert_eq!(cfg.vector_size, 1024);
        assert_eq!(cfg.collection, "claude-session-history");
        assert_eq!(cfg.query_instruction, None);
        assert!(cfg.providers.is_empty());
    }

    #[test]
    fn embedding_config_uses_file_profile() {
        let config = parse_config(
            "[embedding]\nbackend = \"openrouter\"\nmodel = \"qwen/qwen3-embedding-8b\"\nvector_size = 4096\ncollection = \"claude-session-history-8b\"\nquery_instruction = \"Represent this query for retrieval\"",
        );

        let cfg = resolve_embedding_config_for_config(&config, |_| None).unwrap();

        assert_eq!(cfg.backend, EmbeddingBackend::OpenRouter);
        assert_eq!(cfg.model, "qwen/qwen3-embedding-8b");
        assert_eq!(cfg.vector_size, 4096);
        assert_eq!(cfg.collection, "claude-session-history-8b");
        assert_eq!(
            cfg.query_instruction.as_deref(),
            Some("Represent this query for retrieval")
        );
    }

    #[test]
    fn embedding_config_reads_file_provider_allowlist() {
        let config = parse_config(
            "[embedding]\nbackend = \"openrouter\"\nmodel = \"qwen/qwen3-embedding-8b\"\nvector_size = 4096\ncollection = \"c\"\nproviders = [\"nebius\", \"deepinfra\"]",
        );

        let cfg = resolve_embedding_config_for_config(&config, |_| None).unwrap();

        assert_eq!(cfg.providers, vec!["nebius", "deepinfra"]);
    }

    #[test]
    fn embedding_config_rejects_empty_or_blank_providers() {
        for providers in ["[]", "[\"nebius\", \" \"]", "\"nebius\""] {
            let config = parse_config(&format!(
                "[embedding]\nbackend = \"openrouter\"\nmodel = \"m\"\nvector_size = 4\ncollection = \"c\"\nproviders = {providers}"
            ));

            let error = resolve_embedding_config_for_config(&config, |_| None).unwrap_err();

            assert!(
                format!("{error:#}").contains("embedding.providers"),
                "{providers}"
            );
        }
    }

    #[test]
    fn embedding_config_environment_overrides_file_profile() {
        let config = parse_config(
            "[embedding]\nbackend = \"ollama\"\nmodel = \"file-model\"\nvector_size = 1024\ncollection = \"file-collection\"\nquery_instruction = \"file instruction\"",
        );
        let values = std::collections::HashMap::from([
            ("CLAUDE_MEMORY_EMBEDDING_BACKEND", "openrouter"),
            ("CLAUDE_MEMORY_EMBEDDING_MODEL", "env-model"),
            ("CLAUDE_MEMORY_VECTOR_SIZE", "4096"),
            ("CLAUDE_MEMORY_COLLECTION", "env-collection"),
            ("CLAUDE_MEMORY_QUERY_INSTRUCTION", "env instruction"),
        ]);

        let cfg = resolve_embedding_config_for_config(&config, |key| {
            values.get(key).map(|value| (*value).to_string())
        })
        .unwrap();

        assert_eq!(cfg.backend, EmbeddingBackend::OpenRouter);
        assert_eq!(cfg.model, "env-model");
        assert_eq!(cfg.vector_size, 4096);
        assert_eq!(cfg.collection, "env-collection");
        assert_eq!(cfg.query_instruction.as_deref(), Some("env instruction"));
    }

    #[test]
    fn embedding_config_rejects_invalid_file_backend() {
        let config = parse_config(
            "[embedding]\nbackend = \"unsupported\"\nmodel = \"model\"\nvector_size = 1024\ncollection = \"collection\"",
        );

        let error = resolve_embedding_config_for_config(&config, |_| None).unwrap_err();

        assert!(format!("{error:#}").contains("embedding.backend"));
    }

    #[test]
    fn embedding_config_applies_environment_overrides() {
        let values = std::collections::HashMap::from([
            ("CLAUDE_MEMORY_EMBEDDING_BACKEND", "openrouter"),
            ("CLAUDE_MEMORY_EMBEDDING_MODEL", "qwen/qwen3-embedding-8b"),
            ("CLAUDE_MEMORY_VECTOR_SIZE", "4096"),
            ("CLAUDE_MEMORY_COLLECTION", "claude-session-history-8b"),
            (
                "CLAUDE_MEMORY_QUERY_INSTRUCTION",
                "Represent this query for retrieval",
            ),
        ]);

        let cfg = resolve_embedding_config(|key| values.get(key).map(|value| (*value).to_string()))
            .unwrap();

        assert_eq!(cfg.backend, EmbeddingBackend::OpenRouter);
        assert_eq!(cfg.model, "qwen/qwen3-embedding-8b");
        assert_eq!(cfg.vector_size, 4096);
        assert_eq!(cfg.collection, "claude-session-history-8b");
        assert_eq!(
            cfg.query_instruction.as_deref(),
            Some("Represent this query for retrieval")
        );
    }

    #[test]
    fn embedding_config_rejects_invalid_backend() {
        let values =
            std::collections::HashMap::from([("CLAUDE_MEMORY_EMBEDDING_BACKEND", "unsupported")]);

        let error =
            resolve_embedding_config(|key| values.get(key).map(|value| (*value).to_string()))
                .unwrap_err();

        assert!(format!("{error:#}").contains("CLAUDE_MEMORY_EMBEDDING_BACKEND"));
    }

    #[test]
    fn embedding_config_rejects_blank_model() {
        let values = std::collections::HashMap::from([("CLAUDE_MEMORY_EMBEDDING_MODEL", "  ")]);

        let error =
            resolve_embedding_config(|key| values.get(key).map(|value| (*value).to_string()))
                .unwrap_err();

        assert!(format!("{error:#}").contains("CLAUDE_MEMORY_EMBEDDING_MODEL"));
    }

    #[test]
    fn embedding_config_rejects_nonpositive_vector_size() {
        let values = std::collections::HashMap::from([("CLAUDE_MEMORY_VECTOR_SIZE", "0")]);

        let error =
            resolve_embedding_config(|key| values.get(key).map(|value| (*value).to_string()))
                .unwrap_err();

        assert!(format!("{error:#}").contains("CLAUDE_MEMORY_VECTOR_SIZE"));
    }

    #[test]
    fn embedding_config_rejects_blank_collection() {
        let values = std::collections::HashMap::from([("CLAUDE_MEMORY_COLLECTION", "  ")]);

        let error =
            resolve_embedding_config(|key| values.get(key).map(|value| (*value).to_string()))
                .unwrap_err();

        assert!(format!("{error:#}").contains("CLAUDE_MEMORY_COLLECTION"));
    }

    #[test]
    fn qdrant_and_projects_sections_parse() {
        let config = parse_config(
            "[qdrant]\napi_key_file = \"/k\"\n[projects]\nregistry = \"/r\"\n[projects.prefixes]\npi-rust = [\"/a\", \"/b-*\"]",
        );

        assert_eq!(config.qdrant_api_key_file, Ok(Some(PathBuf::from("/k"))));
        let projects = config.projects.unwrap();
        assert_eq!(projects.registry, Some(PathBuf::from("/r")));
        assert_eq!(projects.prefixes["pi-rust"], vec!["/a", "/b-*"]);
    }

    #[test]
    fn absent_qdrant_and_projects_sections_mean_no_key_and_no_prefixes() {
        let config = parse_config("[search]\nenabled = true");

        assert_eq!(config.qdrant_api_key_file, Ok(None));
        assert_eq!(config.projects, Ok(ProjectsConfig::default()));
    }

    #[test]
    fn invalid_project_prefixes_are_reported() {
        let config = parse_config("[projects.prefixes]\npi-rust = \"/a\"");

        assert!(
            config
                .projects
                .unwrap_err()
                .contains("projects.prefixes.pi-rust")
        );
    }

    #[test]
    fn api_key_is_read_from_env_line_and_blank_or_missing_files_fail_without_contents() {
        let dir = std::env::temp_dir().join(format!("cm-key-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let key = dir.join("key");
        std::fs::write(&key, "# qdrant\nQDRANT__SERVICE__API_KEY= secret-value\n").unwrap();
        let blank = dir.join("blank");
        std::fs::write(&blank, "QDRANT__SERVICE__API_KEY=\n").unwrap();

        let read = read_api_key_file(&key).unwrap();
        let blank_error = format!("{:#}", read_api_key_file(&blank).unwrap_err());
        let missing_error = format!("{:#}", read_api_key_file(&dir.join("missing")).unwrap_err());
        std::fs::remove_dir_all(&dir).unwrap();

        assert_eq!(read, "secret-value");
        assert!(blank_error.contains("no non-blank"), "{blank_error}");
        assert!(!blank_error.contains("secret"));
        assert!(missing_error.contains("failed to read qdrant.api_key_file"));
    }

    #[test]
    fn embedding_config_rejects_blank_query_instruction() {
        let values = std::collections::HashMap::from([("CLAUDE_MEMORY_QUERY_INSTRUCTION", "  ")]);

        let error =
            resolve_embedding_config(|key| values.get(key).map(|value| (*value).to_string()))
                .unwrap_err();

        assert!(format!("{error:#}").contains("CLAUDE_MEMORY_QUERY_INSTRUCTION"));
    }
}
