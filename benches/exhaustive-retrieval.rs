use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use annpack::search::{SearchEngine, SearchMode, SearchOptions};
use annpack::{
    format::{PackReader, SectionType},
    model::VectorProfileSection,
};
use serde_json::json;

fn value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn percentile(samples: &[Duration], percentile: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = ((sorted.len() - 1) as f64 * percentile).ceil() as usize;
    sorted[index.min(sorted.len() - 1)].as_secs_f64() * 1_000.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help") || args.is_empty() {
        eprintln!(
            "Usage: cargo bench --bench exhaustive-retrieval -- --pack PATH --query TEXT [--mode lexical|vector|hybrid] [--vector JSON] [--vector-profile ID] [--limit 10] [--candidate-depth 50] [--probes 4] [--iterations 25]"
        );
        return Ok(());
    }
    let pack = PathBuf::from(value(&args, "--pack").ok_or("--pack is required")?);
    let query = value(&args, "--query").ok_or("--query is required")?;
    let mode = match value(&args, "--mode").as_deref().unwrap_or("lexical") {
        "lexical" => SearchMode::Lexical,
        "vector" => SearchMode::Vector,
        "hybrid" => SearchMode::Hybrid,
        other => return Err(format!("unknown mode {other:?}").into()),
    };
    let query_vector = value(&args, "--vector")
        .map(fs::read)
        .transpose()?
        .map(|bytes| serde_json::from_slice::<Vec<f32>>(&bytes))
        .transpose()?;
    let limit = value(&args, "--limit")
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(10);
    let candidate_depth = value(&args, "--candidate-depth")
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(50);
    let vector_probes = value(&args, "--probes")
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    let iterations = value(&args, "--iterations")
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(25)
        .max(1);
    let options = SearchOptions {
        limit,
        mode,
        query_vector,
        vector_profile: value(&args, "--vector-profile"),
        candidate_depth,
        vector_probes,
        debug: true,
        ..SearchOptions::default()
    };

    let pack_bytes = fs::metadata(&pack)?.len();
    let pack_reader = PackReader::open_path(&pack)?;
    let manifest = pack_reader.manifest()?;
    let vector_dimensions = pack_reader
        .first_entry(SectionType::VectorProfile)
        .map(|entry| {
            let bytes = pack_reader.read_section(entry.section_id)?;
            let profile: VectorProfileSection = serde_json::from_slice(&bytes)?;
            Ok::<u32, annpack::error::AnnpackError>(profile.profile.dimensions)
        })
        .transpose()?;
    let provider = SearchEngine::open_path(&pack)?;
    let provider_start = Instant::now();
    let response = provider.search(&query, &options)?;
    let provider_ms = provider_start.elapsed().as_secs_f64() * 1_000.0;
    let response_bytes = serde_json::to_vec(&response)?.len();

    let open_start = Instant::now();
    let verifier = SearchEngine::open_path(&pack)?;
    let verifier_open_ms = open_start.elapsed().as_secs_f64() * 1_000.0;
    let cold_start = Instant::now();
    let cold_result =
        verifier.verify_search_response(&response, &query, &options, &response.pack.root_hash);
    let cold_verify_ms = cold_start.elapsed().as_secs_f64() * 1_000.0;
    let ranking_agreement = cold_result.is_ok();
    let rejection = cold_result.err().map(|error| error.to_string());

    let mut warm_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        verifier.verify_search_response(&response, &query, &options, &response.pack.root_hash)?;
        warm_samples.push(start.elapsed());
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "pack": pack,
            "pack_bytes": pack_bytes,
            "documents": manifest.document_count,
            "passages": manifest.passage_count,
            "vector_dimensions": vector_dimensions,
            "mode": mode,
            "os": env::consts::OS,
            "architecture": env::consts::ARCH,
            "build_profile": "cargo bench (optimized)",
            "query": query,
            "limit": limit,
            "candidate_depth": candidate_depth,
            "provider_search_ms": provider_ms,
            "verifier_open_ms": verifier_open_ms,
            "cold_engine_first_verification_ms": cold_verify_ms,
            "warm_verification_iterations": iterations,
            "warm_verification_p50_ms": percentile(&warm_samples, 0.50),
            "warm_verification_p95_ms": percentile(&warm_samples, 0.95),
            "response_bytes": response_bytes,
            "ranking_agreement": ranking_agreement,
            "rejection": rejection,
            "note": "Cold means a fresh SearchEngine with runtime caches empty; OS page cache is uncontrolled. Verification requires the full pinned pack locally; response_bytes is not a compact proof."
        }))?
    );
    Ok(())
}
