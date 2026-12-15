use anyhow::{Context, Result};
use qdrant_client::Qdrant;
use qdrant_client::qdrant::{
    GetPointsBuilder, PayloadIncludeSelector, PointId, PointStruct, ScrollPointsBuilder,
    UpsertPointsBuilder, Value,
};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

use crate::embed::Embedder;
use crate::extract::IndexedChunk;
use crate::qdrant_hybrid::build_named_vectors;

pub(crate) fn filter_new(chunks: &[IndexedChunk], existing: &HashSet<String>) -> Vec<IndexedChunk> {
    let mut seen = HashSet::new();
    chunks
        .iter()
        .filter(|chunk| is_unseen_chunk(chunk, existing, &mut seen))
        .cloned()
        .collect()
}

fn is_unseen_chunk(
    chunk: &IndexedChunk,
    existing: &HashSet<String>,
    seen: &mut HashSet<String>,
) -> bool {
    let hash = history_hash(chunk);
    !existing.contains(&hash) && seen.insert(hash)
}

/// Query only the deterministic point IDs that this file can write.
pub(super) async fn fetch_file_hashes(
    client: &Qdrant,
    collection: &str,
    chunks: &[IndexedChunk],
) -> Result<HashSet<String>> {
    const IDS_PER_REQUEST: usize = 1000;
    let unique: HashSet<_> = chunks.iter().map(point_id_for_chunk).collect();
    let ids: Vec<PointId> = unique.into_iter().map(PointId::from).collect();
    let mut hashes = HashSet::new();
    for batch in ids.chunks(IDS_PER_REQUEST) {
        let request = GetPointsBuilder::new(collection, batch.to_vec())
            .with_payload(PayloadIncludeSelector::new(vec!["hash".to_string()]))
            .with_vectors(false);
        let page = client
            .get_points(request)
            .await
            .context("failed to fetch file hashes")?;
        collect_hashes_from_page(&mut hashes, &page.result);
    }
    Ok(hashes)
}

/// Get all existing chunk hashes from Qdrant.
pub(crate) async fn get_existing_hashes(
    client: &Qdrant,
    collection: &str,
) -> Result<HashSet<String>> {
    let mut hashes = HashSet::new();
    let mut offset: Option<qdrant_client::qdrant::PointId> = None;

    loop {
        let result = scroll_hash_page(client, collection, offset).await?;
        collect_hashes_from_page(&mut hashes, &result.result);

        offset = result.next_page_offset;
        if offset.is_none() {
            break;
        }
    }

    Ok(hashes)
}

async fn scroll_hash_page(
    client: &Qdrant,
    collection: &str,
    offset: Option<qdrant_client::qdrant::PointId>,
) -> Result<qdrant_client::qdrant::ScrollResponse> {
    let mut scroll = ScrollPointsBuilder::new(collection)
        .limit(1000)
        .with_payload(true);

    if let Some(offset) = offset {
        scroll = scroll.offset(offset);
    }

    client.scroll(scroll).await.context("failed to scroll")
}

fn collect_hashes_from_page(
    hashes: &mut HashSet<String>,
    points: &[qdrant_client::qdrant::RetrievedPoint],
) {
    for point in points {
        if let Some(hash) = point.payload.get("hash")
            && let Some(qdrant_client::qdrant::value::Kind::StringValue(value)) = &hash.kind
        {
            hashes.insert(value.clone());
        }
    }
}

pub(crate) async fn index_chunks(
    client: &Qdrant,
    embedder: &Embedder,
    chunks: &[IndexedChunk],
    batch_size: usize,
    collection: &str,
    delay_ms: u64,
) -> Result<usize> {
    let mut indexed = 0;
    let delay = std::time::Duration::from_millis(delay_ms);

    for batch in chunks.chunks(batch_size) {
        wait_before_next_batch(delay, delay_ms, indexed).await;

        let points = embed_batch_points(embedder, batch).await?;

        client
            .upsert_points(UpsertPointsBuilder::new(collection, points))
            .await
            .context("failed to upsert points")?;

        indexed += batch.len();
    }

    Ok(indexed)
}

async fn wait_before_next_batch(delay: std::time::Duration, delay_ms: u64, indexed: usize) {
    if delay_ms > 0 && indexed > 0 {
        tokio::time::sleep(delay).await;
    }
}

async fn embed_batch_points(
    embedder: &Embedder,
    batch: &[IndexedChunk],
) -> Result<Vec<PointStruct>> {
    let texts: Vec<&str> = batch
        .iter()
        .map(|chunk| chunk.chunk.text.as_str())
        .collect();
    let embeddings = embedder.embed_batch(&texts).await?;
    Ok(build_points(batch, embeddings))
}

fn build_points(batch: &[IndexedChunk], embeddings: Vec<Vec<f32>>) -> Vec<PointStruct> {
    batch
        .iter()
        .zip(embeddings)
        .map(|(chunk, embedding)| build_single_point(chunk, embedding))
        .collect()
}

fn build_single_point(chunk: &IndexedChunk, embedding: Vec<f32>) -> PointStruct {
    let id = point_id_for_chunk(chunk);
    let named = build_named_vectors(embedding, &chunk.chunk.text);
    PointStruct::new(id, named, point_payload(chunk))
}

fn point_id_for_chunk(chunk: &IndexedChunk) -> String {
    point_id_for_history_hash(&history_hash(chunk))
}

fn point_id_for_history_hash(history_hash: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(history_hash.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0_u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    Uuid::from_bytes(bytes).to_string()
}

pub(crate) fn history_hash(chunk: &IndexedChunk) -> String {
    format!(
        "{}:{}:{}",
        chunk.history_type.as_str(),
        chunk.source,
        chunk.chunk.hash
    )
}

#[cfg(test)]
fn fixture_prompt(n: usize) -> IndexedChunk {
    IndexedChunk {
        chunk: crate::chunk::chunk_text(&format!("synthetic prompt {n}")).remove(0),
        history_type: crate::extract::HistoryType::Prompt,
        source: "session".into(),
        path: "fixture.jsonl".into(),
        session_id: None,
        project: None,
    }
}

#[tokio::test]
async fn file_lookup_returns_only_existing_candidates_across_batches() {
    let client = super::connect_qdrant().unwrap();
    let collection = format!("test-file-lookup-{}", Uuid::new_v4());
    crate::qdrant_hybrid::ensure_hybrid_collection_with_vector_size(&client, &collection, 4)
        .await
        .unwrap();
    let mut chunks: Vec<_> = (0..1002).map(fixture_prompt).collect();
    let points: Vec<_> = chunks
        .iter()
        .map(|chunk| build_single_point(chunk, vec![1.0; 4]))
        .collect();
    client
        .upsert_points(UpsertPointsBuilder::new(&collection, points).wait(true))
        .await
        .unwrap();
    chunks.pop();
    let expected: HashSet<_> = chunks.iter().map(history_hash).collect();
    chunks.push(fixture_prompt(0));
    let mut answer = fixture_prompt(1);
    answer.history_type = crate::extract::HistoryType::Answer;
    chunks.push(answer);
    let mut archived = fixture_prompt(2);
    archived.source = "archive".into();
    chunks.push(archived);
    let found = fetch_file_hashes(&client, &collection, &chunks).await;
    client.delete_collection(&collection).await.unwrap();
    assert_eq!(found.unwrap(), expected);
}

#[test]
fn payload_includes_project_only_when_resolved() {
    let unresolved = point_payload(&fixture_prompt(0));
    let mut chunk = fixture_prompt(0);
    chunk.project = Some("pi-rust".into());
    let resolved = point_payload(&chunk);

    assert!(!unresolved.contains_key("project"));
    assert_eq!(resolved.get("project"), Some(&Value::from("pi-rust")));
    assert_eq!(resolved.len(), unresolved.len() + 1);
}

fn point_payload(chunk: &IndexedChunk) -> HashMap<String, Value> {
    let project = chunk
        .project
        .as_ref()
        .map(|project| ("project", project.clone().into()));
    [
        ("text", chunk.chunk.text.clone().into()),
        ("type", chunk.history_type.as_str().into()),
        ("source", chunk.source.clone().into()),
        ("path", chunk.path.clone().into()),
        (
            "session_id",
            chunk.session_id.clone().unwrap_or_default().into(),
        ),
        ("hash", history_hash(chunk).into()),
    ]
    .into_iter()
    .chain(project)
    .map(|(key, value): (&str, Value)| (key.to_string(), value))
    .collect()
}
