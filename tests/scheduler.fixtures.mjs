// A manifest with the shape of Qwen3.6 35B-A3B (Q4_0): 40 layers of 256 experts, eight
// used per token, and a drafting block whose experts are 8-bit. Built rather than
// downloaded, because the planner only needs the tensor table and that is the same for
// every copy of the file.

const F32 = 0, Q4_0 = 2, Q4_1 = 3, Q8_0 = 8, Q6_K = 14;

export function moeManifest() {
  const dim = 2048, inner = 4096, kv = 512, q = 4096, ffn = 512, experts = 256, heads = 32, vocab = 248320;
  const tensors = {};
  let at = 11_000_000;
  const put = (name, type, shape) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const bytes = Math.round(n * ({ [F32]: 4, [Q4_0]: 18 / 32, [Q4_1]: 20 / 32, [Q8_0]: 34 / 32, [Q6_K]: 210 / 256 })[type]);
    tensors[name] = [type, shape, at, bytes];
    at += bytes;
  };
  put("output.weight", Q6_K, [vocab, dim]);
  put("token_embd.weight", Q4_0, [vocab, dim]);
  put("output_norm.weight", F32, [dim]);
  for (let i = 0; i <= 40; i++) {
    const b = `blk.${i}.`, draft = i === 40, attention = draft || (i + 1) % 4 === 0;
    put(b + "attn_norm.weight", F32, [dim]);
    put(b + "post_attention_norm.weight", F32, [dim]);
    put(b + "ffn_gate_inp.weight", F32, [experts, dim]);
    put(b + "ffn_gate_inp_shexp.weight", F32, [dim]);
    put(b + "ffn_gate_exps.weight", draft ? Q8_0 : Q4_0, [experts, ffn, dim]);
    put(b + "ffn_up_exps.weight", draft ? Q8_0 : Q4_0, [experts, ffn, dim]);
    put(b + "ffn_down_exps.weight", draft ? Q8_0 : i < 5 ? Q4_1 : Q4_0, [experts, dim, ffn]);
    for (const p of ["gate", "up"]) put(b + `ffn_${p}_shexp.weight`, Q8_0, [ffn, dim]);
    put(b + "ffn_down_shexp.weight", Q8_0, [dim, ffn]);
    if (attention) {
      put(b + "attn_q.weight", draft ? Q8_0 : Q6_K, [2 * q, dim]);
      put(b + "attn_k.weight", Q8_0, [kv, dim]);
      put(b + "attn_v.weight", Q8_0, [kv, dim]);
      put(b + "attn_output.weight", draft ? Q8_0 : Q4_0, [dim, q]);
      put(b + "attn_q_norm.weight", F32, [256]);
      put(b + "attn_k_norm.weight", F32, [256]);
    } else {
      put(b + "attn_qkv.weight", Q4_0, [8192, dim]);
      put(b + "attn_gate.weight", Q4_0, [inner, dim]);
      put(b + "ssm_out.weight", Q8_0, [dim, inner]);
      put(b + "ssm_alpha.weight", F32, [heads, dim]);
      put(b + "ssm_beta.weight", F32, [heads, dim]);
      put(b + "ssm_conv1d.weight", F32, [8192, 4]);
      for (const [n, len] of [["ssm_a", heads], ["ssm_dt.bias", heads], ["ssm_norm.weight", 128]]) put(b + n, F32, [len]);
    }
    if (draft) {
      put(b + "nextn.eh_proj.weight", Q8_0, [dim, 2 * dim]);
      for (const n of ["enorm", "hnorm", "shared_head_norm"]) put(b + `nextn.${n}.weight`, F32, [dim]);
    }
  }
  const k = {
    block_count: 41, nextn_predict_layers: 1, context_length: 262144, embedding_length: dim, full_attention_interval: 4,
    "attention.head_count": 16, "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256,
    expert_count: experts, expert_used_count: 8, expert_feed_forward_length: ffn, expert_shared_feed_forward_length: ffn,
    "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": heads, "ssm.inner_size": inner, "ssm.conv_kernel": 4,
  };
  return {
    format: 1, id: "test-35b-experts", file: { bytes: at, sha256: "", headerBytes: 11_000_000 },
    meta: { "general.architecture": "qwen35moe", "general.name": "experts", ...Object.fromEntries(Object.entries(k).map(([n, v]) => ["qwen35." + n, v])) },
    tensors,
  };
}
