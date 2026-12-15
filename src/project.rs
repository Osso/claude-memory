//! Resolve session working directories and Claude project directory names to project ids.
//!
//! Prefix entries come from `[projects.prefixes]` and from registry roots. An entry
//! ending in `*` is a raw string prefix; any other entry matches the directory itself
//! or anything below it. The longest matching prefix wins.

use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::config::ProjectsConfig;

/// One `<id> <uid> <root>` line of the project registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryEntry {
    pub id: String,
    pub root: PathBuf,
}

#[derive(Debug, Clone)]
struct ProjectPrefix {
    project: String,
    prefix: String,
    wildcard: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ProjectResolver {
    prefixes: Vec<ProjectPrefix>,
}

impl ProjectResolver {
    pub fn new(prefixes: &BTreeMap<String, Vec<String>>, registry: &[RegistryEntry]) -> Self {
        let configured = prefixes.iter().flat_map(|(project, entries)| {
            entries
                .iter()
                .map(move |entry| parse_prefix(project, entry))
        });
        let roots = registry.iter().map(|entry| ProjectPrefix {
            project: entry.id.clone(),
            prefix: entry.root.to_string_lossy().into_owned(),
            wildcard: false,
        });
        Self {
            prefixes: configured.chain(roots).collect(),
        }
    }

    /// Project whose prefix matches a working directory.
    pub fn resolve_cwd(&self, cwd: &str) -> Option<&str> {
        self.longest_match(|entry| {
            let matched = if entry.wildcard {
                cwd.starts_with(&entry.prefix)
            } else {
                cwd == entry.prefix
                    || cwd
                        .strip_prefix(&entry.prefix)
                        .is_some_and(|rest| rest.starts_with('/'))
            };
            matched.then_some(entry.prefix.len())
        })
    }

    /// Project whose encoded prefix matches a Claude project directory name.
    pub fn resolve_encoded(&self, dir_name: &str) -> Option<&str> {
        self.longest_match(|entry| {
            let encoded = encode_claude_dir_name(&entry.prefix);
            let matched = if entry.wildcard {
                dir_name.starts_with(&encoded)
            } else {
                dir_name == encoded
                    || dir_name
                        .strip_prefix(&encoded)
                        .is_some_and(|rest| rest.starts_with('-'))
            };
            matched.then_some(encoded.len())
        })
    }

    fn longest_match(&self, match_len: impl Fn(&ProjectPrefix) -> Option<usize>) -> Option<&str> {
        let mut best: Option<(usize, &str)> = None;
        for entry in &self.prefixes {
            if let Some(len) = match_len(entry)
                && best.is_none_or(|(best_len, _)| len > best_len)
            {
                best = Some((len, entry.project.as_str()));
            }
        }
        best.map(|(_, project)| project)
    }
}

fn parse_prefix(project: &str, entry: &str) -> ProjectPrefix {
    let (prefix, wildcard) = match entry.strip_suffix('*') {
        Some(prefix) => (prefix, true),
        None => (entry, false),
    };
    ProjectPrefix {
        project: project.to_string(),
        prefix: prefix.to_string(),
        wildcard,
    }
}

/// Encode a cwd the way Claude Code names `~/.claude/projects` directories:
/// every non-alphanumeric character becomes `-`.
pub fn encode_claude_dir_name(path: &str) -> String {
    path.chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect()
}

/// Claude project directory name encoded in an archive file name
/// (`<dir-name>_<uuid>.jsonl.zst`). Encoded names start with `-` because
/// Claude cwds are absolute; this rejects Pi `<timestamp>_<id>` names.
pub fn claude_archive_dir_name(file_name: &str) -> Option<&str> {
    let (prefix, _uuid) = file_name.rsplit_once('_')?;
    prefix.starts_with('-').then_some(prefix)
}

/// Parse registry lines `<id> <uid> <root>`; blank and `#` lines are ignored.
pub fn parse_registry(text: &str) -> Result<Vec<RegistryEntry>> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .map(|(index, line)| {
            parse_registry_line(line).with_context(|| format!("line {}", index + 1))
        })
        .collect()
}

fn parse_registry_line(line: &str) -> Result<RegistryEntry> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let [id, uid, root] = fields.as_slice() else {
        bail!("expected `<id> <uid> <root>`, got `{line}`");
    };
    uid.parse::<u32>()
        .with_context(|| format!("invalid uid `{uid}`"))?;
    if !root.starts_with('/') {
        bail!("root `{root}` must be absolute");
    }
    Ok(RegistryEntry {
        id: id.to_string(),
        root: PathBuf::from(root),
    })
}

pub fn load_registry(path: &Path) -> Result<Vec<RegistryEntry>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read project registry {}", path.display()))?;
    parse_registry(&text).with_context(|| format!("invalid project registry {}", path.display()))
}

/// Registry entries from `[projects] registry`; empty when not configured.
pub fn configured_registry(config: &ProjectsConfig) -> Result<Vec<RegistryEntry>> {
    config
        .registry
        .as_deref()
        .map(load_registry)
        .transpose()
        .map(Option::unwrap_or_default)
}

/// Resolver for the configured prefixes and registry roots.
pub fn load_project_resolver() -> Result<ProjectResolver> {
    let config = crate::config::projects_config()?;
    let registry = configured_registry(&config)?;
    Ok(ProjectResolver::new(&config.prefixes, &registry))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolver() -> ProjectResolver {
        let prefixes = BTreeMap::from([
            (
                "pi-rust".to_string(),
                vec![
                    "/home/osso/Projects/pi-rust".to_string(),
                    "/home/osso/.worktrees/pi-rust-*".to_string(),
                ],
            ),
            ("home".to_string(), vec!["/home/osso".to_string()]),
            (
                "pi-rust-docs".to_string(),
                vec!["/home/osso/Projects/pi-rust/docs".to_string()],
            ),
        ]);
        let registry = parse_registry(
            "# id uid root\nfile-manager 42001 /srv/pi-projects/file-manager\n\nbrowser 42008 /srv/pi-projects/browser\n",
        )
        .unwrap();
        ProjectResolver::new(&prefixes, &registry)
    }

    #[test]
    fn plain_prefix_matches_directory_and_children_only() {
        let resolver = resolver();

        assert_eq!(
            resolver.resolve_cwd("/home/osso/Projects/pi-rust"),
            Some("pi-rust")
        );
        assert_eq!(
            resolver.resolve_cwd("/home/osso/Projects/pi-rust/src"),
            Some("pi-rust")
        );
        assert_eq!(
            resolver.resolve_cwd("/home/osso/Projects/pi-rust-old"),
            Some("home"),
            "sibling with the same string prefix falls back to the shorter match"
        );
        assert_eq!(resolver.resolve_cwd("/tmp"), None);
    }

    #[test]
    fn wildcard_prefix_is_a_raw_string_prefix() {
        let resolver = resolver();

        assert_eq!(
            resolver.resolve_cwd("/home/osso/.worktrees/pi-rust-repin"),
            Some("pi-rust")
        );
        assert_eq!(
            resolver.resolve_cwd("/home/osso/.worktrees/pi-desktop-x"),
            Some("home")
        );
    }

    #[test]
    fn longest_prefix_wins_and_registry_roots_are_plain_prefixes() {
        let resolver = resolver();

        assert_eq!(
            resolver.resolve_cwd("/home/osso/Projects/pi-rust/docs/specs"),
            Some("pi-rust-docs")
        );
        assert_eq!(
            resolver.resolve_cwd("/srv/pi-projects/file-manager/src"),
            Some("file-manager")
        );
        assert_eq!(
            resolver.resolve_cwd("/srv/pi-projects/file-manager-2"),
            None
        );
    }

    #[test]
    fn encoding_matches_real_claude_project_directory_names() {
        assert_eq!(
            encode_claude_dir_name("/home/osso/.worktrees/pi-rust-repin-lossless-content"),
            "-home-osso--worktrees-pi-rust-repin-lossless-content"
        );
        assert_eq!(
            encode_claude_dir_name("/x/2026-10-08T11_11.100Z"),
            "-x-2026-10-08T11-11-100Z"
        );
    }

    #[test]
    fn encoded_names_resolve_with_longest_match() {
        let resolver = resolver();

        assert_eq!(
            resolver.resolve_encoded("-home-osso--worktrees-pi-rust-repin-lossless-content"),
            Some("pi-rust")
        );
        assert_eq!(
            resolver.resolve_encoded("-home-osso-Projects-pi-rust"),
            Some("pi-rust")
        );
        assert_eq!(
            resolver.resolve_encoded("-home-osso-Projects-pi-rust-docs-specs"),
            Some("pi-rust-docs")
        );
        assert_eq!(
            resolver.resolve_encoded("-srv-pi-projects-browser"),
            Some("browser")
        );
        assert_eq!(resolver.resolve_encoded("-home-ossox"), None);
        assert_eq!(resolver.resolve_encoded("-tmp"), None);
    }

    #[test]
    fn archive_file_names_yield_the_encoded_directory() {
        assert_eq!(
            claude_archive_dir_name(
                "-home-osso-claude_96f4a0d2-0d50-42a0-988f-b54fe9d42962.jsonl.zst"
            ),
            Some("-home-osso-claude")
        );
        assert_eq!(claude_archive_dir_name("no-separator.jsonl.zst"), None);
        assert_eq!(
            claude_archive_dir_name("2026-09-16T08-45-09-661Z_01a0a964.jsonl"),
            None
        );
    }

    #[test]
    fn registry_rejects_malformed_lines_with_line_numbers() {
        let error = parse_registry("ok 1 /srv/ok\nbad-line\n").unwrap_err();
        assert!(format!("{error:#}").contains("line 2"), "{error:#}");
        assert!(parse_registry("x notanumber /srv/x").is_err());
        assert!(parse_registry("x 1 relative/root").is_err());
    }
}
