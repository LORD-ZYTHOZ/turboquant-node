/**
 * Two-stage compressed vector search using TurboQuant native bindings.
 *
 * Stage 1 (fast): innerProductEstimate pre-filter over TurboCode compressed vectors.
 * Stage 2 (accurate): Cosine rerank on full embeddings for top candidates.
 *
 * This is the pattern used in Theorex for searching 4320+ concept embeddings.
 * Adjust COMPRESS_* constants to match your embedding model and storage setup.
 */

import { NativeQuantizer } from "../rust-bindings/index.js";

// ── Configuration ─────────────────────────────────────────────────────────────
// Must match the values used during backfill — the seed is baked into stored codes.
const COMPRESS_DIM   = 768;   // nomic-embed-text-v1.5 output dimension
const COMPRESS_BITS  = 8;     // 8 = recall@10 mode (less compression, better recall)
const COMPRESS_PROJ  = 192;   // projections = dim/4
const COMPRESS_SEED  = 42n;   // BigInt seed

// ── Singleton quantizer ────────────────────────────────────────────────────────
let _quantizer: NativeQuantizer | null = null;

function getQuantizer(): NativeQuantizer {
  if (!_quantizer) {
    _quantizer = new NativeQuantizer(COMPRESS_DIM, COMPRESS_BITS, COMPRESS_PROJ, COMPRESS_SEED);
  }
  return _quantizer;
}

// ── Types ──────────────────────────────────────────────────────────────────────

interface ConceptRow {
  id: string;
  label: string;
  compressed_vector: Buffer | Uint8Array;
  embedding: string | null; // Postgres vector stored as "{0.1,0.2,...}"
}

interface SearchResult {
  id: string;
  label: string;
  innerProductScore: number;
  cosineScore: number;
}

// ── Helpers ────────────────────────────────────────────────────────────────────

function parseVec(raw: string): Float32Array {
  return new Float32Array(raw.slice(1, -1).split(",").map(Number));
}

function parseCode(raw: Buffer | Uint8Array): Buffer {
  return raw instanceof Buffer ? raw : Buffer.from(raw);
}

function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot   += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB) + 1e-10);
}

// ── Stage 1: inner product pre-filter ─────────────────────────────────────────

function preFilter(
  rows: ConceptRow[],
  queryVec: Float32Array,
  topN: number,
): Array<ConceptRow & { innerProductScore: number }> {
  const quantizer = getQuantizer();

  const scored = rows
    .filter(r => r.compressed_vector && r.compressed_vector.length >= 64)
    .map(r => ({
      ...r,
      innerProductScore: quantizer.innerProductEstimate(parseCode(r.compressed_vector), queryVec),
    }));

  return scored
    .sort((a, b) => b.innerProductScore - a.innerProductScore)
    .slice(0, topN);
}

// ── Stage 2: cosine rerank ─────────────────────────────────────────────────────

function cosineRerank(
  candidates: Array<ConceptRow & { innerProductScore: number }>,
  queryVec: Float32Array,
  topK: number,
): SearchResult[] {
  return candidates
    .filter(c => c.embedding !== null)
    .map(c => ({
      id: c.id,
      label: c.label,
      innerProductScore: c.innerProductScore,
      cosineScore: cosine(queryVec, parseVec(c.embedding!)),
    }))
    .sort((a, b) => b.cosineScore - a.cosineScore)
    .slice(0, topK);
}

// ── Public API ─────────────────────────────────────────────────────────────────

/**
 * Search concepts using two-stage TurboQuant compression.
 *
 * Pass in rows from your database (compressed_vector + embedding columns).
 * Returns top-K results ranked by cosine similarity.
 *
 * @example
 * const queryEmbedding = await embed("transformer attention mechanism");
 * const rows = await db`SELECT id, label, compressed_vector, embedding FROM concepts`;
 * const results = search(rows, queryEmbedding, { preFilterN: 200, topK: 10 });
 */
export function search(
  rows: ConceptRow[],
  queryVec: Float32Array,
  options?: { preFilterN?: number; topK?: number },
): SearchResult[] {
  const preFilterN = options?.preFilterN ?? 200;
  const topK = options?.topK ?? 10;

  const candidates = preFilter(rows, queryVec, preFilterN);
  return cosineRerank(candidates, queryVec, topK);
}

export { getQuantizer, parseCode };
export type { ConceptRow, SearchResult };
