#![deny(clippy::all)]

use napi::bindgen_prelude::*;
use napi_derive::napi;
use turbo_quant::{TurboCode, TurboQuantizer};

/// napi-rs bridge exposing TurboQuantizer to Bun/Node.js.
///
/// Instantiate once per worker process — the projection matrices for 768d × 192
/// projections are ~600KB and cheap to keep in memory.
///
/// All methods are synchronous — TurboQuant is pure CPU math, no I/O.
#[napi]
pub struct NativeQuantizer {
    inner: TurboQuantizer,
}

#[napi]
impl NativeQuantizer {
    /// Create a new quantizer.
    ///
    /// Standard config for 768d semantic search (e.g. nomic-embed-text-v1.5):
    ///   new NativeQuantizer(768, 8, 192, 42n)
    ///
    /// Parameters:
    ///   dim         — embedding dimension (e.g. 768)
    ///   bits        — bits per component (2–8; 8 = best recall, less compression)
    ///   projections — QJL projection count (dim/4 recommended for recall@10)
    ///   seed        — BigInt seed, must match the seed used when encoding stored vectors
    #[napi(constructor)]
    pub fn new(dim: u32, bits: u8, projections: u32, seed: BigInt) -> napi::Result<Self> {
        let (_, seed_val, _) = seed.get_u64();
        TurboQuantizer::new(dim as usize, bits, projections as usize, seed_val)
            .map(|inner| NativeQuantizer { inner })
            .map_err(|e| napi::Error::from_reason(e.to_string()))
    }

    /// Compress a Float32Array embedding into a TurboCode Buffer.
    ///
    /// Zero-copy input via napi typed array bridging.
    /// Output is bincode-serialised TurboCode — store as BYTEA in Postgres.
    ///
    /// The seed used to create this quantizer is baked into the output.
    /// You must use the same seed when calling innerProductEstimate.
    #[napi]
    pub fn encode(&self, embedding: Float32Array) -> napi::Result<Buffer> {
        let code: TurboCode = self
            .inner
            .encode(embedding.as_ref())
            .map_err(|e| napi::Error::from_reason(e.to_string()))?;

        bincode::serialize(&code)
            .map(Buffer::from)
            .map_err(|e| napi::Error::from_reason(e.to_string()))
    }

    /// Estimate inner product between a stored compressed code and a raw query vector.
    ///
    /// Asymmetric: `code` is the BYTEA buffer from Postgres, `query` is the raw
    /// Float32Array at search time. No decompression needed.
    ///
    /// Higher score = more similar.
    #[napi]
    pub fn inner_product_estimate(
        &self,
        code: Buffer,
        query: Float32Array,
    ) -> napi::Result<f64> {
        let turbo_code: TurboCode = bincode::deserialize(code.as_ref())
            .map_err(|e| napi::Error::from_reason(e.to_string()))?;

        self.inner
            .inner_product_estimate(&turbo_code, query.as_ref())
            .map(|s| s as f64)
            .map_err(|e| napi::Error::from_reason(e.to_string()))
    }

    /// Estimate squared L2 distance between a stored compressed code and a raw query.
    ///
    /// Lower score = more similar.
    #[napi]
    pub fn l2_distance_estimate(
        &self,
        code: Buffer,
        query: Float32Array,
    ) -> napi::Result<f64> {
        let turbo_code: TurboCode = bincode::deserialize(code.as_ref())
            .map_err(|e| napi::Error::from_reason(e.to_string()))?;

        self.inner
            .l2_distance_estimate(&turbo_code, query.as_ref())
            .map(|s| s as f64)
            .map_err(|e| napi::Error::from_reason(e.to_string()))
    }
}
