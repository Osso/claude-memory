use anyhow::{Context, Result};
use qdrant_client::Qdrant;
use qdrant_client::qdrant::{
    Condition, Filter, PayloadIncludeSelector, PointId, RetrievedPoint, ScrollPointsBuilder,
    SearchPointsBuilder,
};
use std::collections::BTreeSet;

use super::SearchResult;
use super::search_results::build_search_results;
use crate::config::{self, EmbeddingConfig, embedding_config};
use crate::embed::Embedder;
use crate::extract::HistoryType;
use crate::qdrant_hybrid::require_collection;

const SESSION_ID_PAGE_SIZE: u32 = 1000;

pub(crate) struct PromptAnswerSearchResults {
    pub prompts: Result<Vec<SearchResult>>,
    pub answers: Result<Vec<SearchResult>>,
}

impl PromptAnswerSearchResults {
    fn empty() -> Self {
        Self {
            prompts: Ok(Vec::new()),
            answers: Ok(Vec::new()),
        }
    }
}

pub(crate) async fn search_prompt_and_answer_sources(
    query: &str,
    limit: usize,
    sources: &[&str],
) -> Result<PromptAnswerSearchResults> {
    if !config::search_enabled() {
        return Ok(PromptAnswerSearchResults::empty());
    }

    let (client, embedding) = connect_configured_history_collection().await?;
    let embedder = Embedder::new()?;
    search_prompt_and_answer_sources_with(
        &client,
        &embedder,
        &embedding.collection,
        query,
        limit,
        sources,
        None,
    )
    .await
}

/// `project` restricts both groups to points with that `project` payload.
pub(crate) async fn search_prompt_and_answer_sources_with(
    client: &Qdrant,
    embedder: &Embedder,
    collection: &str,
    query: &str,
    limit: usize,
    sources: &[&str],
    project: Option<&str>,
) -> Result<PromptAnswerSearchResults> {
    let query_vec = embedder.embed(query).await?;
    let prompt_search = history_search(
        collection,
        query_vec.clone(),
        limit,
        Some(HistoryType::Prompt),
        sources,
        &[],
        project,
    );
    let answer_search = history_search(
        collection,
        query_vec,
        limit,
        Some(HistoryType::Answer),
        sources,
        &[],
        project,
    );
    let (prompts, answers) = tokio::join!(
        client.search_points(prompt_search),
        client.search_points(answer_search),
    );
    Ok(PromptAnswerSearchResults {
        prompts: prompts
            .context("prompt search failed")
            .map(|response| build_search_results(response.result)),
        answers: answers
            .context("answer search failed")
            .map(|response| build_search_results(response.result)),
    })
}

/// Search prompts and answers in one globally ranked query.
/// `project` restricts results to points with that `project` payload.
pub async fn search_all(
    query: &str,
    limit: usize,
    source: Option<&str>,
    session: Option<&str>,
    project: Option<&str>,
) -> Result<Vec<SearchResult>> {
    search_collection(query, limit, source, None, session, project).await
}

/// Search user prompts from session history.
pub async fn search_prompts(
    query: &str,
    limit: usize,
    source: Option<&str>,
    session: Option<&str>,
    project: Option<&str>,
) -> Result<Vec<SearchResult>> {
    search_collection(
        query,
        limit,
        source,
        Some(HistoryType::Prompt),
        session,
        project,
    )
    .await
}

/// Search answers (assistant responses).
pub async fn search_answers(
    query: &str,
    limit: usize,
    source: Option<&str>,
    session: Option<&str>,
    project: Option<&str>,
) -> Result<Vec<SearchResult>> {
    search_collection(
        query,
        limit,
        source,
        Some(HistoryType::Answer),
        session,
        project,
    )
    .await
}

pub async fn search_prompt_sources(
    query: &str,
    limit: usize,
    sources: &[&str],
) -> Result<Vec<SearchResult>> {
    search_sources(query, limit, sources, HistoryType::Prompt).await
}

pub async fn search_answer_sources(
    query: &str,
    limit: usize,
    sources: &[&str],
) -> Result<Vec<SearchResult>> {
    search_sources(query, limit, sources, HistoryType::Answer).await
}

async fn search_sources(
    query: &str,
    limit: usize,
    sources: &[&str],
    history_type: HistoryType,
) -> Result<Vec<SearchResult>> {
    search_collection(
        query,
        limit,
        sources.iter().copied(),
        Some(history_type),
        None,
        None,
    )
    .await
}

async fn search_collection<'a>(
    query: &str,
    limit: usize,
    sources: impl IntoIterator<Item = &'a str>,
    history_type: Option<HistoryType>,
    session: Option<&str>,
    project: Option<&str>,
) -> Result<Vec<SearchResult>> {
    if !config::search_enabled() {
        return Ok(Vec::new());
    }

    let (client, embedding) = connect_configured_history_collection().await?;
    let sources: Vec<&str> = sources.into_iter().collect();
    let request = HistoryQuery {
        query,
        limit,
        sources: &sources,
        history_type,
        session,
        project,
    };
    search_history_with(&client, &Embedder::new()?, &embedding.collection, &request).await
}

/// One session-history search; every field narrows the result set.
pub struct HistoryQuery<'a> {
    pub query: &'a str,
    pub limit: usize,
    pub sources: &'a [&'a str],
    pub history_type: Option<HistoryType>,
    /// Session-ID substring; matching IDs are looked up within `project`.
    pub session: Option<&'a str>,
    /// Restricts results to points with this `project` payload.
    pub project: Option<&'a str>,
}

/// Search `collection` with an explicit client and embedder.
pub async fn search_history_with(
    client: &Qdrant,
    embedder: &Embedder,
    collection: &str,
    request: &HistoryQuery<'_>,
) -> Result<Vec<SearchResult>> {
    let session_ids = match request.session {
        Some(substring) => {
            query_matching_session_ids(
                client,
                collection,
                request.history_type,
                request.sources,
                request.project,
                substring,
            )
            .await?
        }
        None => Vec::new(),
    };
    if request.session.is_some() && session_ids.is_empty() {
        return Ok(Vec::new());
    }

    let query_vec = embedder.embed(request.query).await?;
    let search = history_search(
        collection,
        query_vec,
        request.limit,
        request.history_type,
        request.sources,
        &session_ids,
        request.project,
    );
    let results = client
        .search_points(search)
        .await
        .context("search failed")?;
    Ok(build_search_results(results.result))
}

/// Read-only: fails when the configured collection is missing instead of creating it.
pub(crate) async fn connect_configured_history_collection() -> Result<(Qdrant, EmbeddingConfig)> {
    let client = super::connect_qdrant()?;
    let embedding = embedding_config()?;
    require_collection(&client, &embedding.collection).await?;
    Ok((client, embedding))
}

fn history_search(
    collection: &str,
    query_vec: Vec<f32>,
    limit: usize,
    history_type: Option<HistoryType>,
    sources: &[&str],
    session_ids: &[String],
    project: Option<&str>,
) -> SearchPointsBuilder {
    SearchPointsBuilder::new(collection, query_vec, limit as u64)
        .vector_name("dense")
        .with_payload(true)
        .filter(history_filter_for_sessions(
            history_type,
            sources,
            session_ids,
            project,
        ))
}

pub fn history_filter(history_type: HistoryType, sources: &[&str]) -> Filter {
    history_filter_for_sessions(Some(history_type), sources, &[], None)
}

pub fn global_history_filter(sources: &[&str]) -> Filter {
    history_filter_for_sessions(None, sources, &[], None)
}

/// History filter; `project` restricts points to that `project` payload value.
pub(crate) fn history_filter_for_sessions(
    history_type: Option<HistoryType>,
    sources: &[&str],
    session_ids: &[String],
    project: Option<&str>,
) -> Filter {
    let type_condition = history_type
        .map(|history_type| Condition::matches("type", history_type.as_str().to_string()));
    let project_condition =
        project.map(|project| Condition::matches(super::PROJECT_FIELD, project.to_string()));
    let must: Vec<Condition> = type_condition
        .into_iter()
        .chain(sources_condition(sources))
        .chain(session_condition(session_ids))
        .chain(project_condition)
        .collect();
    Filter::must(must)
}

pub(crate) async fn query_matching_session_ids(
    client: &Qdrant,
    collection: &str,
    history_type: Option<HistoryType>,
    sources: &[&str],
    project: Option<&str>,
    substring: &str,
) -> Result<Vec<String>> {
    let filter = history_filter_for_sessions(history_type, sources, &[], project);
    let mut matches = BTreeSet::new();
    let mut offset = None;

    loop {
        let page = scroll_session_id_page(client, collection, filter.clone(), offset).await?;
        collect_matching_session_ids(&mut matches, &page.result, substring);
        offset = page.next_page_offset;
        if offset.is_none() {
            break;
        }
    }

    Ok(matches.into_iter().collect())
}

async fn scroll_session_id_page(
    client: &Qdrant,
    collection: &str,
    filter: Filter,
    offset: Option<PointId>,
) -> Result<qdrant_client::qdrant::ScrollResponse> {
    let payload = PayloadIncludeSelector::new(vec!["session_id".to_string()]);
    let mut scroll = ScrollPointsBuilder::new(collection)
        .filter(filter)
        .limit(SESSION_ID_PAGE_SIZE)
        .with_payload(payload)
        .with_vectors(false);
    if let Some(offset) = offset {
        scroll = scroll.offset(offset);
    }

    client
        .scroll(scroll)
        .await
        .context("failed to scan session IDs")
}

fn collect_matching_session_ids(
    matches: &mut BTreeSet<String>,
    points: &[RetrievedPoint],
    substring: &str,
) {
    for point in points {
        let Some(session_id) = point.payload.get("session_id") else {
            continue;
        };
        let Some(qdrant_client::qdrant::value::Kind::StringValue(session_id)) = &session_id.kind
        else {
            continue;
        };
        if session_id.contains(substring) {
            matches.insert(session_id.clone());
        }
    }
}

fn session_condition(session_ids: &[String]) -> Option<Condition> {
    if session_ids.is_empty() {
        return None;
    }
    Some(Condition::matches("session_id", session_ids.to_vec()))
}

fn sources_condition(sources: &[&str]) -> Option<Condition> {
    match sources {
        [] => None,
        [source] => Some(source_condition(source)),
        _ => Some(Filter::should(sources.iter().map(|source| source_condition(source))).into()),
    }
}

fn source_condition(source: &str) -> Condition {
    Condition::matches("source", source.to_string())
}
