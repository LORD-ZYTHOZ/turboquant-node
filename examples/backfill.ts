/**
 * Backfill script — compress existing embeddings with TurboQuant.
 *
 * Reads all rows with an embedding, encodes each with NativeQuantizer,
 * and writes the compressed_vector back to Postgres.
 *
 * Run with Bun:
 *   THEOREX_PG_HOST=your-pg-host bun examples/backfill.ts
 *
 * Environment variables:
 *   THEOREX_PG_HOST   — Postgres host (default: localhost)
 *   THEOREX_PG_PORT   — Postgres port (default: 5432)
 *   THEOREX_PG_USER   — Postgres user (default: postgres)
 *   THEOREX_PG_DB     — Postgres database name (default: theorex)
 *
 * Schema expected:
 *   CREATE TABLE concepts (
 *     id               UUID PRIMARY KEY,
 *     embedding        TEXT,          -- "{0.1,0.2,...}" Postgres vector format
 *     compressed_vector BYTEA          -- TurboCode output (nullable before backfill)
 *   );
 */

import { NativeQuantizer } from "../rust-bindings/index.js";

const DIM         = 768;
const BITS        = 8;
const PROJECTIONS = 192;
const SEED        = 42n;
const BATCH_SIZE  = 100;

const sql = new Bun.SQL({
  host:     process.env.THEOREX_PG_HOST ?? "localhost",
  port:     Number(process.env.THEOREX_PG_PORT ?? 5432),
  user:     process.env.THEOREX_PG_USER ?? "postgres",
  database: process.env.THEOREX_PG_DB   ?? "theorex",
});

function parseVec(raw: unknown): Float32Array {
  if (typeof raw !== "string") throw new Error(`Expected string, got ${typeof raw}`);
  const nums = raw.slice(1, -1).split(",").map(Number);
  if (nums.length !== DIM) throw new Error(`Expected ${DIM}d vector, got ${nums.length}d`);
  return new Float32Array(nums);
}

async function main() {
  console.log(`Initializing NativeQuantizer(${DIM}, ${BITS}, ${PROJECTIONS}, ${SEED})...`);
  const quantizer = new NativeQuantizer(DIM, BITS, PROJECTIONS, SEED);

  const [{ n }] = await sql`SELECT COUNT(*) AS n FROM concepts WHERE embedding IS NOT NULL`;
  const total = Number(n);
  console.log(`Backfilling ${total} concepts...`);

  let done = 0, failed = 0, offset = 0;

  while (true) {
    const rows = await sql`
      SELECT id, embedding FROM concepts
      WHERE embedding IS NOT NULL
      ORDER BY created_at
      LIMIT ${BATCH_SIZE} OFFSET ${offset}
    `;

    if (rows.length === 0) break;

    for (const row of rows) {
      try {
        const vec  = parseVec(row.embedding);
        const code = quantizer.encode(vec);
        await sql`UPDATE concepts SET compressed_vector = ${code} WHERE id = ${row.id}`;
        done++;
      } catch (err) {
        console.error(`Failed id=${row.id}:`, err);
        failed++;
      }
    }

    offset += BATCH_SIZE;

    if (done % 500 < BATCH_SIZE || done + failed >= total) {
      console.log(`  ${done}/${total} done, ${failed} failed`);
    }
  }

  console.log(`\nDone. ${done} re-encoded, ${failed} failed.`);
  await sql.end();
}

main().catch(err => {
  console.error("Fatal:", err);
  process.exit(1);
});
