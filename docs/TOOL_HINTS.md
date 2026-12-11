# Tool hints (G6)

Progressive tool discovery, from basic-memory: every MCP tool is tagged
with behavior hints so an agent picks the right tool without trying
everything. Hints are `ToolAnnotations` on the wire
(`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`)
plus this matrix for humans. Hints are advice, not enforcement — the
server still enforces scope, tier and approval rules.

| Tool | read-only | destructive | idempotent | open-world | Deskripsi singkat |
|---|---|---|---|---|---|
| `brief` | ✅ | ❌ | ✅ | ❌ | Ringkasan awal sesi (±1.000 token). Baca saja. |
| `recall` | ✅ | ❌ | ✅ | ❌ | Cari fakta+catatan. Baca saja. Jangan pakai untuk menulis. |
| `history` | ✅ | ❌ | ✅ | ❌ | Riwayat satu fakta/entitas. Baca saja. |
| `remember` | ❌ | ❌ | ❌ | ❌ | Simpan fakta (langsung, atau proposal bila `require_approval`). Kalau teks sama persis → dedup, bukan duplikat. |
| `supersede` | ❌ | ❌ | ❌ | ❌ | Tutup lama, taut ke baru. Bisa di-undo. |
| `confirm` | ❌ | ❌ | ❌ | ❌ | Tandai masih benar (alasan wajib). Memajukan tanggal tinjau. |
| `retract` | ❌ | ❌ | ❌ | ❌ | Tarik fakta yang tak pernah benar (tombstone). Bisa di-undo. |
| `forget` | ❌ | ✅ | ❌ | ❌ | Hapus permanen sampai ke byte. **Tidak bisa di-undo.** Agen hanya tier `agent`; bisnis/global via CLI. |
| `rate` *(opt-in)* | ❌ | ❌ | ❌ | ❌ | Nilai helpful/misleading. Butuh `[feedback] enabled`. |
| `consolidate` / `consolidate_done` *(opt-in)* | ❌ | ❌ | ❌ | ❌ | Housekeeping dreaming. Butuh `[consolidate] enabled`. |

## Pilihan tool untuk agen (cheat sheet)

- Butuh konteks awal sesi → `brief` dulu, baru `recall` bila `brief` tidak cukup.
- Mencari sesuatu → `recall` (jangan `remember` dulu). Kata kunci + entitas
  membantu ranking; kata dasar (`kirim`) ditemukan juga dari imbuhan (`dikirim Enlight`).
- Menyimpan sesuatu yang baru → `remember` dengan `keywords` + `entities` bila ada.
  Teks hampir sama → baca `similar` di balasan, selesaikan dengan `supersede` /
  `confirm` (jangan auto-close).
- Fakta usang → `supersede`. Fakta tak pernah benar → `retract`. Fakta yang
  diragukan tapi masih benar → `confirm` (sebutkan id pasangannya bila relevan).
- Menghapus → hanya bila user eksplisit meminta: `forget` (dan ingat ia
  permanen). Jangan pakai `forget` untuk “memperbaiki” — pakai `supersede`.
- Ragu kenapa sesuatu berubah → `history(id)`.

## Desain

- `idempotentHint=true` faqat untuk tool baca (`brief`, `recall`, `history`).
  Tool tulis sengaja dibiarkan `None` agar klien tidak menganggap retry
  selalu aman (`remember` dengan `dedup=true` memang mengembalikan fakta
  lama untuk teks sama persis — itu didokumentasikan, bukan dijamin dari
  hint).
- `openWorldHint` selalu `False`: Ingatan tidak memanggil dunia luar
  kecuali embedding/LLM jarak jauh yang user aktifkan sendiri, dan itu
  tidak tercermin sebagai tool terpisah.
- Delta skema dari G6: 0 byte di deskripsi (hanya annotations) — diukur
  oleh `tests/mcp/test_read_only.py` pengunci skema.
