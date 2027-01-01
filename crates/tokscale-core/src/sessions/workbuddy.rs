//! WorkBuddy session usage parser.
//!
//! WorkBuddy stores detailed token usage in `~/.workbuddy/projects/**/*.jsonl`.
//! Older installs also expose an aggregate `~/.workbuddy/workbuddy.db`; that
//! database is kept as a fallback when detailed token sources are unavailable.
//! Session titles live only in that database, so they are resolved once the
//! cached messages are in hand, by [`apply_session_titles`].

use super::utils::{open_readonly_sqlite_opt, sqlite_for_each_row, sqlite_for_each_row_on};
use super::{normalize_workspace_key, workspace_label_from_key, SharedStr, UnifiedMessage};
use crate::{provider_identity, TokenBreakdown};
use rusqlite::{params, Connection};
use std::collections::HashMap;
use std::path::Path;

const DEFAULT_MODEL: &str = "workbuddy";

pub fn parse_workbuddy_file(path: &Path) -> Vec<UnifiedMessage> {
    if is_detailed_workbuddy_source(path) {
        if super::tencent_buddy::is_extension_log_source(path) {
            return super::tencent_buddy::parse_extension_log_file(
                "workbuddy",
                DEFAULT_MODEL,
                path,
            );
        }
        return super::tencent_buddy::parse_jsonl_file("workbuddy", DEFAULT_MODEL, path);
    }

    parse_workbuddy_sqlite(path)
}

pub fn is_detailed_workbuddy_source(path: &Path) -> bool {
    super::tencent_buddy::is_jsonl_source(path)
        || super::tencent_buddy::is_extension_log_source(path)
}

#[derive(Debug)]
struct WorkBuddyUsageRow {
    session_id: String,
    used: i64,
    updated_at: i64,
    model: Option<String>,
    cwd: Option<String>,
}

pub fn parse_workbuddy_sqlite(db_path: &Path) -> Vec<UnifiedMessage> {
    let query = r#"
        SELECT
            su.session_id,
            su.used,
            su.updated_at,
            s.model,
            s.cwd
        FROM session_usage su
        LEFT JOIN sessions s ON s.id = su.session_id
        WHERE su.used IS NOT NULL
          AND su.used > 0
          AND su.updated_at IS NOT NULL
          AND su.updated_at > 0
        "#;

    let mut messages = Vec::new();
    sqlite_for_each_row(db_path, query, Some("WorkBuddy usage"), &mut |row| {
        messages.push(usage_row_to_message(WorkBuddyUsageRow {
            session_id: row.get(0)?,
            used: row.get::<_, Option<i64>>(1)?.unwrap_or(0),
            updated_at: row.get::<_, Option<i64>>(2)?.unwrap_or(0),
            model: row.get(3)?,
            cwd: row.get(4)?,
        }));
        Ok(())
    });

    messages
}

fn usage_row_to_message(row: WorkBuddyUsageRow) -> UnifiedMessage {
    let model_id = row
        .model
        .as_deref()
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .unwrap_or("auto")
        .to_string();
    let provider_id = provider_identity::inferred_provider_from_model(&model_id)
        .unwrap_or("workbuddy")
        .to_string();

    let mut message = UnifiedMessage::new(
        "workbuddy",
        model_id,
        provider_id,
        row.session_id.clone(),
        normalize_timestamp_ms(row.updated_at),
        TokenBreakdown {
            input: row.used.max(0),
            output: 0,
            cache_read: 0,
            cache_write: 0,
            cache_write_1h: 0,
            reasoning: 0,
        },
        0.0,
    );
    // Include `updated_at` so distinct usage rows for the same session (e.g.
    // per-date or incremental writes) are not collapsed by the dedup key.
    message.dedup_key = Some(format!("workbuddy:{}:{}", row.session_id, row.updated_at));

    if let Some(workspace_key) = row.cwd.as_deref().and_then(normalize_workspace_key) {
        let workspace_label = workspace_label_from_key(&workspace_key);
        message.set_workspace(Some(workspace_key), workspace_label);
    }

    message
}

fn normalize_timestamp_ms(timestamp: i64) -> i64 {
    if timestamp > 10_000_000_000 {
        timestamp
    } else {
        timestamp.saturating_mul(1000)
    }
}

/// Resolve session titles once the source cache has handed over the messages.
///
/// WorkBuddy records a session's title in `workbuddy.db`, not in the transcript
/// that carries its usage: the user's `custom_title` when set, otherwise the
/// generated `title`. One database backs every session under its directory, so
/// it is deliberately left out of the per-file cache fingerprints — watched
/// there, renaming one session would invalidate every transcript. Reading it
/// here costs one query per database, and a cache-served message still gets the
/// current title.
///
/// `stores` pairs each scanned `workbuddy.db` with the aggregate rows it
/// produced, and `transcripts` each detailed source with its messages. A
/// transcript is resolved against the deepest store whose directory contains
/// it, which covers `~/.workbuddy`, `~/.workbuddy-ai` and nested profile
/// databases alike. Only WorkBuddy messages are touched.
pub fn apply_session_titles<'a>(
    stores: impl IntoIterator<Item = (&'a Path, &'a mut [UnifiedMessage])>,
    transcripts: impl IntoIterator<Item = (&'a Path, &'a mut [UnifiedMessage])>,
) {
    let stores: Vec<_> = stores.into_iter().collect();
    let titles: Vec<(Option<&Path>, HashMap<String, SharedStr>)> = stores
        .iter()
        .map(|(store, _)| (store.parent(), load_session_titles(store)))
        .collect();
    for ((_, messages), (_, session_titles)) in stores.into_iter().zip(&titles) {
        apply_titles(session_titles, messages);
    }
    for (path, messages) in transcripts {
        // The deepest store whose directory contains the transcript owns it.
        let session_titles = titles
            .iter()
            .filter_map(|(dir, titles)| dir.map(|dir| (dir, titles)))
            .filter(|(dir, _)| path.starts_with(dir))
            .max_by_key(|(dir, _)| dir.components().count())
            .map(|(_, titles)| titles);
        if let Some(session_titles) = session_titles {
            apply_titles(session_titles, messages);
        }
    }
}

/// Write a database's titles onto its WorkBuddy messages, replacing whatever
/// title a message already carries so the database stays authoritative.
fn apply_titles(titles: &HashMap<String, SharedStr>, messages: &mut [UnifiedMessage]) {
    for message in messages {
        if message.client == "workbuddy" {
            message.session_title = titles.get(message.session_id.as_str()).cloned();
        }
    }
}

/// Read `sessions.id` -> title from one WorkBuddy database.
///
/// The first non-blank value of `custom_title`, then `title`, wins. Older
/// schemas predate `custom_title`, and the earliest have neither column; a
/// database without titles yields an empty map rather than a failed query.
fn load_session_titles(db_path: &Path) -> HashMap<String, SharedStr> {
    let mut titles = HashMap::new();
    let Some(conn) = open_readonly_sqlite_opt(db_path) else {
        return titles;
    };
    let column =
        |name: &str| sessions_has_column(&conn, name).then(|| format!("NULLIF(TRIM({name}), '')"));
    let sql = match (column("custom_title"), column("title")) {
        (Some(custom_title), Some(title)) => {
            format!("SELECT id, COALESCE({custom_title}, {title}) FROM sessions")
        }
        (Some(title), None) | (None, Some(title)) => {
            format!("SELECT id, {title} FROM sessions")
        }
        (None, None) => return titles,
    };
    sqlite_for_each_row_on(
        &conn,
        db_path,
        &sql,
        Some("WorkBuddy session titles"),
        &mut |row| {
            let id: String = row.get(0)?;
            let title: Option<String> = row.get(1)?;
            if let Some(title) = title {
                titles.insert(id, SharedStr::from(title));
            }
            Ok(())
        },
    );
    titles
}

fn sessions_has_column(conn: &Connection, column: &str) -> bool {
    conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('sessions') WHERE name = ?1",
        params![column],
        |row| row.get::<_, i64>(0),
    )
    .unwrap_or(0)
        > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_workbuddy_sqlite_returns_empty_for_missing_database() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.db");
        assert!(parse_workbuddy_sqlite(&missing).is_empty());
    }

    fn create_workbuddy_db(path: &Path) -> Connection {
        create_db(
            path,
            "id TEXT PRIMARY KEY, cwd TEXT, model TEXT, title TEXT, custom_title TEXT",
        );
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(
            r#"
            CREATE TABLE session_usage (
                session_id TEXT PRIMARY KEY,
                used INTEGER,
                size INTEGER,
                updated_at INTEGER,
                credit_json TEXT
            );
            "#,
        )
        .unwrap();
        conn
    }

    /// Create `workbuddy.db` with the given `sessions` columns, which is all
    /// the title lookup reads.
    fn create_db(path: &Path, sessions_columns: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(&format!("CREATE TABLE sessions ({sessions_columns});"))
            .unwrap();
    }

    /// One transcript message per session id, shaped like the ones
    /// `parse_jsonl_file` hands over.
    fn transcript_messages(session_ids: &[&str]) -> Vec<UnifiedMessage> {
        session_ids
            .iter()
            .enumerate()
            .map(|(index, session_id)| {
                UnifiedMessage::new(
                    "workbuddy",
                    "glm-5.2",
                    "zai",
                    *session_id,
                    1_780_000_000_000 + index as i64,
                    TokenBreakdown {
                        input: 10,
                        output: 5,
                        ..TokenBreakdown::default()
                    },
                    0.0,
                )
            })
            .collect()
    }

    #[test]
    fn parse_workbuddy_sqlite_reads_session_usage() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("workbuddy.db");
        let conn = create_workbuddy_db(&db_path);
        conn.execute(
            "INSERT INTO sessions (id, cwd, model) VALUES (?1, ?2, ?3)",
            params!["session-1", "/Users/alice/project", "deepseek-v4-pro"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO session_usage (session_id, used, size, updated_at, credit_json) VALUES (?1, ?2, ?3, ?4, ?5)",
            params!["session-1", 1234, 1000000, 1_780_000_000_000_i64, "{}"],
        )
        .unwrap();
        drop(conn);

        let messages = parse_workbuddy_sqlite(&db_path);

        assert_eq!(messages.len(), 1);
        let message = &messages[0];
        assert_eq!(message.client, "workbuddy");
        assert_eq!(message.model_id, "deepseek-v4-pro");
        assert_eq!(message.provider_id, "deepseek");
        assert_eq!(message.session_id, "session-1");
        assert_eq!(message.tokens.input, 1234);
        assert_eq!(message.tokens.output, 0);
        assert_eq!(message.message_count, 1);
        assert_eq!(message.workspace_label.as_deref(), Some("project"));
        assert_eq!(
            message.dedup_key.as_deref(),
            Some("workbuddy:session-1:1780000000000")
        );
    }

    #[test]
    fn parse_workbuddy_sqlite_skips_zero_usage() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("workbuddy.db");
        let conn = create_workbuddy_db(&db_path);
        conn.execute(
            "INSERT INTO session_usage (session_id, used, size, updated_at, credit_json) VALUES (?1, ?2, ?3, ?4, ?5)",
            params!["empty-session", 0, 1000000, 1_780_000_000_000_i64, "{}"],
        )
        .unwrap();
        drop(conn);

        assert!(parse_workbuddy_sqlite(&db_path).is_empty());
    }

    #[test]
    fn parse_workbuddy_file_reads_jsonl_function_call_usage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session-1.jsonl");
        std::fs::write(
            &path,
            // The reported total proves prompt_tokens includes the cached hit,
            // so the parser can safely split the cache-exclusive input.
            r#"{"id":"call-1","timestamp":1780000000100,"type":"function_call","sessionId":"session-1","cwd":"/Users/alice/admin-panel","providerData":{"requestModelId":"glm-5.2","messageId":"msg-1","rawUsage":{"prompt_tokens":140732,"completion_tokens":635,"total_tokens":141367,"prompt_cache_hit_tokens":76032}}}"#,
        )
        .unwrap();

        let messages = parse_workbuddy_file(&path);

        assert_eq!(messages.len(), 1);
        let message = &messages[0];
        assert_eq!(message.client, "workbuddy");
        assert_eq!(message.model_id, "glm-5.2");
        assert_eq!(message.tokens.input, 64700);
        assert_eq!(message.tokens.output, 635);
        assert_eq!(message.tokens.cache_read, 76032);
        assert_eq!(message.tokens.total(), 141367);
        assert_eq!(message.workspace_label.as_deref(), Some("admin-panel"));
    }

    #[test]
    fn apply_session_titles_prefers_the_custom_title() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("workbuddy.db");
        let conn = create_workbuddy_db(&db_path);
        conn.execute_batch(
            r#"
            INSERT INTO sessions (id, title, custom_title) VALUES
                ('renamed', 'Generated title', 'Renamed by the user'),
                ('generated', 'Generated title', NULL),
                ('blank-custom', 'Generated title', '  '),
                ('untitled', '', NULL);
            "#,
        )
        .unwrap();
        drop(conn);
        let transcript = dir.path().join("projects/project-a/renamed.jsonl");
        let mut messages = transcript_messages(&[
            "renamed",
            "generated",
            "blank-custom",
            "untitled",
            "unknown",
        ]);
        // The parser never sets one, but a stale title must not survive either.
        messages[3].session_title = Some("Stale title".to_string().into());
        let mut aggregate = Vec::new();

        apply_session_titles(
            [(db_path.as_path(), aggregate.as_mut_slice())],
            [(transcript.as_path(), messages.as_mut_slice())],
        );

        let titles: Vec<&str> = messages
            .iter()
            .filter_map(|message| message.session_title.as_deref())
            .collect();
        assert_eq!(
            titles,
            ["Renamed by the user", "Generated title", "Generated title"]
        );
        assert_eq!(messages[3].session_title, None);
        assert_eq!(messages[4].session_title, None);
    }

    #[test]
    fn apply_session_titles_leaves_other_clients_alone() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("workbuddy.db");
        let conn = create_workbuddy_db(&db_path);
        conn.execute_batch(
            "INSERT INTO sessions (id, custom_title) VALUES ('session', 'Renamed by the user');",
        )
        .unwrap();
        drop(conn);
        let transcript = dir.path().join("projects/project-a/session.jsonl");
        let mut messages = transcript_messages(&["session"]);
        let mut foreign = messages[0].clone();
        foreign.client = "codex".to_string().into();
        foreign.session_title = Some("Someone else's title".to_string().into());
        messages.push(foreign);
        let mut aggregate = Vec::new();

        apply_session_titles(
            [(db_path.as_path(), aggregate.as_mut_slice())],
            [(transcript.as_path(), messages.as_mut_slice())],
        );

        assert_eq!(
            messages[0].session_title.as_deref(),
            Some("Renamed by the user")
        );
        assert_eq!(
            messages[1].session_title.as_deref(),
            Some("Someone else's title")
        );
    }

    #[test]
    fn apply_session_titles_titles_aggregate_rows_and_skips_unowned_transcripts() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join(".workbuddy/workbuddy.db");
        let conn = create_workbuddy_db(&db_path);
        conn.execute_batch(
            r#"
            INSERT INTO sessions (id, custom_title) VALUES ('session', 'Renamed by the user');
            INSERT INTO session_usage (session_id, used, size, updated_at, credit_json)
            VALUES ('session', 1234, 1000000, 1_780_000_000_000, '{}');
            "#,
        )
        .unwrap();
        drop(conn);
        let mut aggregate = parse_workbuddy_sqlite(&db_path);
        assert_eq!(aggregate.len(), 1);
        let elsewhere = dir.path().join("elsewhere/session.jsonl");
        let missing_db = dir.path().join("missing/workbuddy.db");
        let mut outside = transcript_messages(&["session"]);
        let mut missing = transcript_messages(&["session"]);

        apply_session_titles(
            [(db_path.as_path(), aggregate.as_mut_slice())],
            [
                (elsewhere.as_path(), outside.as_mut_slice()),
                (missing_db.as_path(), missing.as_mut_slice()),
            ],
        );

        assert_eq!(
            aggregate[0].session_title.as_deref(),
            Some("Renamed by the user")
        );
        assert_eq!(outside[0].session_title, None);
        assert_eq!(missing[0].session_title, None);
    }

    #[test]
    fn apply_session_titles_reads_older_schemas() {
        let dir = tempfile::tempdir().unwrap();
        // Before `custom_title` existed only the generated title was stored,
        // and the earliest schema has no title column at all.
        let titled = dir.path().join("titled/workbuddy.db");
        create_db(&titled, "id TEXT PRIMARY KEY, title TEXT");
        let untitled = dir.path().join("untitled/workbuddy.db");
        create_db(&untitled, "id TEXT PRIMARY KEY, cwd TEXT");
        let conn = Connection::open(&titled).unwrap();
        conn.execute_batch(
            "INSERT INTO sessions (id, title) VALUES ('session', 'Generated title');",
        )
        .unwrap();
        drop(conn);
        let titled_transcript = dir.path().join("titled/projects/project-a/session.jsonl");
        let untitled_transcript = dir.path().join("untitled/projects/project-a/session.jsonl");
        let mut titled_messages = transcript_messages(&["session"]);
        let mut untitled_messages = transcript_messages(&["session"]);
        let mut titled_scratch = Vec::new();
        let mut untitled_scratch = Vec::new();

        apply_session_titles(
            [
                (titled.as_path(), titled_scratch.as_mut_slice()),
                (untitled.as_path(), untitled_scratch.as_mut_slice()),
            ],
            [
                (titled_transcript.as_path(), titled_messages.as_mut_slice()),
                (
                    untitled_transcript.as_path(),
                    untitled_messages.as_mut_slice(),
                ),
            ],
        );

        assert_eq!(
            titled_messages[0].session_title.as_deref(),
            Some("Generated title")
        );
        assert_eq!(untitled_messages[0].session_title, None);
    }

    #[test]
    fn apply_session_titles_resolves_the_deepest_store() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join(".workbuddy");
        let profile = root.join("other/profile");
        let root_db = root.join("workbuddy.db");
        let profile_db = profile.join("workbuddy.db");
        create_db(&root_db, "id TEXT PRIMARY KEY, title TEXT");
        create_db(&profile_db, "id TEXT PRIMARY KEY, title TEXT");
        for (db, title) in [(&root_db, "Root title"), (&profile_db, "Profile title")] {
            let conn = Connection::open(db).unwrap();
            conn.execute_batch(&format!(
                "INSERT INTO sessions (id, title) VALUES ('shared', '{title}');"
            ))
            .unwrap();
        }
        let root_transcript = root.join("projects/project-a/shared.jsonl");
        let profile_transcript = profile.join("projects/project-a/shared.jsonl");
        let mut root_messages = transcript_messages(&["shared"]);
        let mut profile_messages = transcript_messages(&["shared"]);
        let mut root_scratch = Vec::new();
        let mut profile_scratch = Vec::new();

        apply_session_titles(
            [
                (root_db.as_path(), root_scratch.as_mut_slice()),
                (profile_db.as_path(), profile_scratch.as_mut_slice()),
            ],
            [
                (root_transcript.as_path(), root_messages.as_mut_slice()),
                (
                    profile_transcript.as_path(),
                    profile_messages.as_mut_slice(),
                ),
            ],
        );

        assert_eq!(
            root_messages[0].session_title.as_deref(),
            Some("Root title")
        );
        assert_eq!(
            profile_messages[0].session_title.as_deref(),
            Some("Profile title")
        );
    }
}
