// Imported from Pooled (formerly SwarmLLM) — https://github.com/Nehanth/pooled
// Copyright (c) 2026 Nehanth Narendrula. MIT License; see THIRD_PARTY_NOTICES.md.
// Upstream commit ea43f0d61b529695cce636f6f38bf06e063cb00a. Functionally unmodified; this header is the only addition.

// Sampling helpers.

export function argmax(a) {
  let bi = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[bi]) bi = i;
  return bi;
}
