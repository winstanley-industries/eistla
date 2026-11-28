//! Deterministic HIR serializer embedding [`CompiledSpec`] in a compact
//! binary byte string decoded via [`CompiledSpec::from_bytes`], alongside
//! span/integer formatting helpers for generated Rust emitters.

use std::fmt::Write as _;

use eistla_ir::{CompiledSpec, Span};

pub(crate) fn write_span(out: &mut String, span: Span) {
    let _ = write!(
        out,
        "Span::new(ModuleId({}), {}, {}, {}, {})",
        span.module.0, span.start_line, span.start_col, span.end_line, span.end_col
    );
}

pub(crate) fn write_i64_lit(out: &mut String, val: i64) {
    if val == i64::MIN {
        out.push_str("i64::MIN");
    } else {
        let _ = write!(out, "{val}_i64");
    }
}

pub(crate) fn write_compiled_spec_builders(out: &mut String, spec: &CompiledSpec) {
    let bytes = spec.to_bytes();
    out.push_str("static SPEC_BYTES: &[u8] = b\"");
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && i % 40 == 0 {
            out.push_str("\\\n    ");
        }
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            0x21..=0x7e => out.push(char::from(b)),
            _ => {
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out.push_str("\";\n\n");
    out.push_str("/// Builds the [`CompiledSpec`] metadata and HIR for this specification.\n");
    out.push_str("pub fn build_compiled_spec() -> CompiledSpec {\n");
    out.push_str("    CompiledSpec::from_bytes(SPEC_BYTES)\n");
    out.push_str("}\n");
}
