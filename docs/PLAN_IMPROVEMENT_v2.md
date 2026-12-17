# Plan perbaikan v2 — dari 16 repo kompetitor

Status (updated 2026-12-17):
- **Shipped & wired (`v0.4.0`–`v0.5` audit upgrades):** **G1–G3**, **G5–G9**, **G12**, **G14** (`reflect`), **G15** (`evals/tasks/`), migrations `0018`–`0022`, `note_links` extraction/resolution (**G11** core), `ingest/connectors.py` + `ingatan ingest --connector` (**G13** connectors), and schema/core helpers for **G4** (`capture_receipt`, migration `0019`) and **G10** (`SessionStart` compact + `ingatan demo`).
- **Pending:** **G4** `post-tool-use` hook + RSPM clustering; **G10** `pre-compact` hook; **G11** optional file watcher / bidirectional `--watch` + `export --wiki`; **G13** `ingatan studio` CLI command (library module `src/ingatan/studio.py` exists, CLI wiring deferred).

Ditulis 2026-12-11.

Dasar: pembacaan 16 repo di `D:\memory-resource` — terutama `eling/docs/architecture.md`,
`retrieval-and-sleep.md`, `spaces-and-governance.md`, `basic-memory/README.md`,
`EverOS/README.md`, `supermemory/README.md`, `mem0/README.md`, `hindsight/README.md`,
`OpenViking/README.md` — dibandingkan ke `src/ingatan/` sekarang.

Posisi Ingatan hari ini (ringkas, dari `README.md` + `docs/DESIGN.md` + `ARCHITECTURE.md`):

- Lokal-first, SQLite per-business + `global.db`, MCP stdio + HTTP opsional,
  Python 3.10+, Apache-2.0. 8 tool inti (`brief`, `recall`, `remember`,
  `supersede`, `confirm`, `retract`, `forget`, `history`) + 3 opsional
  (`rate`, `consolidate`, `consolidate_done`).
- Unggul: `volatile` + `review_after` → `check first`, write-then-undo + log
  append-only + `undo`/`diff`, redaksi rahasia, stemmer Indonesia + alias,
  `forget` byte-level scrub (`PRAGMA secure_delete`), scope terkunci server,
  angka terukur (84 skenario, `recall@5` 97,7%; LongMemEval-S
  `recall_any@5` 0,953 tanpa model → 0,981 dengan model).
- `docs/FEATURE_PLAN.md` (F1–F18) sudah menghabiskan 17 fitur dari 15 proyek
  peer di 0.2.0. Plan ini adalah **putaran berikutnya (G1–G15)** dan tidak
  mengulang F1–F18.

---

## Cara baca fitur

Setiap fitur berpola sama:

- **Mengapa**: masalah nyata hari ini.
- **Dilihat di**: file persis di repo kompetitor yang dibaca (bukan salin kode).
- **Desain**: perubahan untuk user/agen, lalu data & kode.
- **File**, **Migrasi**, **Tes**, **Docs**, **Waspada**, **Ukuran**, **Done when**.
- Ukuran: **S** < 1 hari, **M** 1–3 hari, **L** ± 1 minggu.

## Prinsip yang mengikat semua fitur

Berasal dari `AGENTS.md` + `docs/ARCHITECTURE.md` (tidak diulang per fitur):

1. Tetap offline, tanpa API key. Model hanya boleh memperbaik, tidak boleh
   membuat fitur jadi mungkin.
2. Satu file SQLite per business + `global.db`. Tanpa indeks kedua, tanpa
   search lintas bisnis.
3. `forget` menghapus byte. Setiap tabel/kolom baru menyatakan cara
   `forget` membersihkannya. Stateful test `tests/test_stateful_forget.py`
   diperluas ke tabel baru.
4. Setiap mutasi masuk audit log dan punya handler `undo` (kecuali `forget`
   / purge yang memang tidak bisa — sebabnya ditulis).
5. Tanpa panggilan model di dalam transaksi tulis. Server tidak pernah
   mengunduh model.
6. Dua fakta tidak pernah digabung karena mirip. Boleh menandai, mengurutkan,
   mengusul — agen/user yang memutuskan.
7. Skema berubah hanya lewat migrasi bernomor. Berikutnya `0019`, `0020`,
   dst. Tidak menyunting migrasi lama.
8. Lapisan modul tetap:
   `timeutil → errors → db → redact → scope → tokens → audit → search →
   facts → proposals → episodes → brief → ingest → extract → mcp → cli →
   integrations`. `mcp/` dan `cli/` tetap tipis.
9. **Tool schema adalah budget.** Default sekarang ±13,9 KiB (ada test
   pengunci di `tests/mcp/`). Parameter baru = 1 kalimat deskripsi. Tool
   opsional hanya terdaftar saat fiturnya aktif (`[feedback]`,
   `[consolidate]`). Fitur yang menambah skema menyebut delta KiB di
   CHANGELOG.
10. **Build test-first.** Tulis test yang gagal, lalu kode. Fitur yang
    mengubah ranking wajib `python -m evals` sebelum & sesudah — jumlah
    check tidak boleh menyusut.

## Rencana rilis

| Rilis | Fitur | Mengapa urutan ini |
|---|---|---|
| **0.4.0** | G1–G10 | P0 retrieval + capture. Langsung terasa di recall & brief, tanpa tabel baru berisiko (kecuali G4/G8) |
| **0.5.0** | G11–G12 | Wiki + progressive disclosure. Butuh G2+G3 stabil dulu (renderer & brief) |
| **P2 / ditunda** | G13–G15 | UI / connector / reflect. Extra opsional, bukan default |

| # | Fitur | Asal ide (file dibaca) | Ukuran | Skema MCP |
|---|---|---|---|---|
| G1 | Literal grep fallback + identifier split + frase | eling `retrieval/gather.rs`, `expand.rs`, `docs/retrieval-and-sleep.md` | S–M | tidak |
| G2 | Near-dupe + renderer kronologis/contested/guardrail | eling `retrieval/render.rs`, `retrieval/scoring.rs` | M | tidak |
| G3 | Static `AGENTS.md` + brief hemat cache | eling `retrieval/render.rs`, `docs/architecture.md` | M | tidak |
| G4 | Tool receipts + RSPM clustering → `procedural_skill` | eling `hooks/`, `sleep/curation.rs`; Memori | M–L | tidak |
| G5 | Anti-poisoning detector bilingual | eling `core/governance.rs` | S | tidak |
| G6 | Progressive tool discovery (annotations) | basic-memory `mcp/` | S | tidak (teks saja) |
| G7 | Trust + CRT deterministik → `contested` | eling `core/governance.rs`, `docs/spaces-and-governance.md` | M–L | tidak |
| G8 | One-shot Sleep otomatis (lease) | eling `sleep/`, `hooks/process.rs` | L | tidak |
| G9 | MemFolder folding + decay | eling `sleep/curation.rs` | M | tidak |
| G10 | Pre-compaction checkpoint + `ingatan demo` | basic-memory plugins, EverOS `demo` | S | tidak |
| G11 | Wiki Markdown dua arah + wikilinks | basic-memory `markdown/`, EverOS wiki, OpenViking | L | tidak |
| G12 | L0/L1/L2 progressive disclosure + blok profil | OpenViking `retrieve/`, supermemory profiles | M | ya (+1 param `details`) |
| G13 | Connectors + Studio UI | supermemory connectors, OpenViking Studio | L | tidak |
| G14 | `reflect/chat` endpoint | hindsight `reflect`, honcho `chat` | M | ya (tool baru, opt-in) |
| G15 | Eval DolphinBench-style (tugas selesai) | OpenViking DolphinBench | M | tidak |

### Keputusan untuk pemilik

| ID | Pertanyaan | Rekomendasi |
|---|---|---|
| D-G1 | G7: trust per `(agent, category)` atau per `(author, domain)` penuh ala eling? | Per `(agent, category)`. `agent` = peta dari `author_id` eling. Tanpa kolom `author_id` baru |
| D-G2 | G3: `AGENTS.md` ditulis ke proyek atau ke data home? | Default `<INGATAN_HOME>/AGENTS.md`, opsi `--project`. File proyek tidak ditulis tanpa konfirmasi `projects.json` yang sudah ada |
| D-G3 | G8: sleep selalu otomatis atau opt-in? | Opt-in `[consolidate] auto = true`, default off. Jadikan default on setelah terukur |
| D-G4 | G4: simpan stdout tool penuh atau ringkas saja? | Ringkas saja: `CommandLine + error ≤160 char`. Sama seperti eling |
| D-G5 | G12: `recall` default ringkas (L0) atau penuh? | Penuh dulu (`details=true` default). Ubah default hanya bila eval menunjukkan hemat tanpa turun recall |

---

## G1. Literal grep fallback + identifier split + frase

**Mengapa.** Query kode (`error E3012`, `/path/to/file.py`, `sync_report.py`,
`camelCase`) sering gagal di BM25 karena tokenizer. eling menambah
`grep_literal_multi` persis untuk ini.

**Dilihat di.** `eling/docs/retrieval-and-sleep.md:36-37` (literal grep bila
FTS doc+chunk nol, query ≥3 char), `src/retrieval/expand.rs` (identifier
splitting), `src/retrieval/gather.rs`.

**Desain.**
- Sinyal baru `literal` di `search/core.py`: dipicu bila query ≥3 char dan
  tidak ada hit leksikal (atau hits <3). Jalankan `LIKE`
  case-insensitive atas `facts.text` + `notes.text` yang sudah lolos
  `VISIBLE_SQL` — bukan scan mentah.
- Identifier split: sebelum scoring, pecah `camelCase` / `snake_case` /
  `kebab-case` jadi token terpisah sebagai sinyal baru `identifier` dengan
  bobot kecil (`IDENTIFIER_WEIGHT = 0.35`, konstanta modul bernama, di
  sebelah `EXPANDED_WEIGHT`). Ini sinyal, bukan query rewrite.
- Frase: query ber tanda kutip menjadi sinyal `phrase` (eling
  `fts_phrase`).
- Semua sinyal masuk RRF yang sama (`k=60`). `recall --explain` menampilkan
  sinyal `literal` / `identifier` / `phrase`.

**File.** `src/ingatan/search/core.py`, `src/ingatan/search/stem_id.py`
(splitter), `src/ingatan/search/scoring.py` (bobot),
`src/ingatan/cli/cmd_search.py` (explain), `evals/scenarios.py`.
**Migrasi.** Tidak ada.
**Tes.** Unit: `camelCase`→pecah; error code ditemukan meski BM25 nol;
query <3 char tidak memicu subtring; karakter `%` / `_` di-escape untuk
`LIKE`. Eval: kategori `literal` (4 skenario: error code, path, snippet,
casing) di `evals/scenarios/literal-*.json`.
**Docs.** `README.md` (sinyal recall), `ARCHITECTURE.md` (bagian search).
**Waspada.** `LIKE` harus scope-filtered; jangan pernah menyentuh `log`
yang sudah di-scrub. Satu query gabungan per file, bukan N+1.
**Ukuran.** S–M.
**Done when.** 4 skenario `literal` lulus dan tidak ada check lama turun.

---

## G2. Near-dupe + renderer kronologis + contested + guardrail

**Mengapa.** `recall` sekarang mengembalikan urutan skor, bukan urutan
waktu. eling me-render `Rules → Evidence (kronologis) → Contested →
Guardrail` dan mendedupe Jaccard ≥0,72. Ini membuat model patuh & hemat
token.

**Dilihat di.** `eling/docs/retrieval-and-sleep.md:70-88`,
`src/retrieval/render.rs`, `src/retrieval/scoring.rs:74`.

**Desain.**
- Dedupe di `search/assemble.py`: teks ternormalisasi sama persis → satu.
  Near-dupe: Jaccard token ≥0,72 dalam satu sesi → tampilkan skor lebih
  tinggi, sisanya jadi `also matched: f_…`.
- Renderer `recall` (MCP/CLI) + `brief`: urutkan hit **ascending
  `valid_from`** (kronologis), bukan skor. Pasangan konflik tampil sebagai
  blok `[CONTESTED — VERIFY PROVENANCE]` dengan `agent/created_at/status`
  masing-masing, lalu guardrail 2 baris tetap: "pilih yang terbaru,
  tampilkan kedua sisi bila contested, abstain bila tak ada bukti".
- Guardrail adalah teks tetap — tidak menambah parameter skema.

**File.** `src/ingatan/search/assemble.py`, `src/ingatan/search/core.py`
(`FactHit`), `src/ingatan/brief/__init__.py`,
`src/ingatan/mcp/server.py` (`_recall_text`).
**Migrasi.** Tidak ada.
**Tes.** Urutan kronologis stabil meski skor berlawanan; near-dupe 0,72
berhenti di sesi berbeda (jadikan preservasi multi-sesi, seperti eling);
guardrail selalu ada bila contested ada. Eval: `ordering-*`, `dedupe-*`.
**Docs.** `README.md` (tool `recall`/`brief`), `ARCHITECTURE.md`.
**Waspada.** Jangan campur `notes` ke blok fakta. `also matched` tidak
boleh menyembunyikan fakta `check first`.
**Ukuran.** M.
**Done when.** Eval `ordering` + `dedupe` lulus, dan token per recall
turun ≥10% tanpa `recall@5` turun.

---

## G3. Static `AGENTS.md` + brief hemat cache

**Mengapa.** Hook Claude Code/Codex/Antigravity sudah me-load
`AGENTS.md` di prefix prompt. eling render `standing_rule` +
`preference` ke file statis ≤180 baris / 20 KB dan **skip** blok itu dari
inject per-turn. Ini yang bikin agen patuh & prompt-cache hemat.

**Dilihat di.** `eling/docs/architecture.md:53-57`,
`src/retrieval/render.rs` (`sync_standing_rules_file` via temp+rename).

**Desain.**
- Modul baru `brief/rules_file.py` (level `brief`, boleh import `search`
  + `facts`): `sync_rules_file(ctx) -> Path`. Ambil fakta
  `category IN ('rule','preference') AND kind='stable' AND valid` yang
  visible, render urut `pinned → use_count → seq`, potong di 180 baris /
  20.000 byte utuh per baris (jangan potong tengah fakta), tulis atomik
  `temp + os.replace`.
- Lokasi: default `<INGATAN_HOME>/AGENTS.md`, opsi `--project` untuk
  `<cwd>/AGENTS.md` (hormati konfirmasi `projects.json` yang sudah ada).
  Dipanggil dari `ingatan doctor` (cek drift, read-only), `ingatan setup`,
  dan hook `SessionStart` (`integrations/*`).
- `brief()` MCP & hook `PreInvocation` tidak memuat ulang blok itu —
  satu sumber: file. CLI `brief -v` boleh preview.
- `forget` yang menghapus `rule` (dan `undo`) wajib `sync` ulang.

**File.** Baru `src/ingatan/brief/rules_file.py`,
`src/ingatan/cli/doctor.py`, `src/ingatan/cli/cmd_setup.py`,
`src/ingatan/integrations/_hooks.py` (dan adapter harness),
`src/ingatan/facts/forget.py` (kait sync), `src/ingatan/audit/_undo.py`.
**Migrasi.** Tidak ada (file system, bukan DB).
**Tes.** Batas baris/byte; tidak memotong tengah baris; idempoten; `forget`
menghilangkan barisnya; drift terdeteksi `doctor`. Pergi lewat
`data_version`.
**Docs.** `README.md` (brief), `docs/setup-*.md` per harness.
**Waspada.** File ditulis dari hook tidak boleh race — lock yang sama
dengan `scope`. Jangan tulis ke proyek belum terkonfirmasi.
**Ukuran.** M.
**Done when.** File dibuat, `doctor` melaporkan drift, dan token per
brief turun terukur.

---

## G4. Tool receipts + RSPM clustering → `procedural_skill`

**Mengapa.** Ingatan menangkap turn percakapan, tapi tidak menangkap
*apa yang dilakukan tool*. eling `PostToolUse` hanya simpan receipt
verifikasi (`cargo test`, `pytest`) + error terpotong. Memori mirip. Ini
satu-satunya jembatan dari "what was said" ke "what was proven".

**Dilihat di.** `eling/docs/architecture.md:31-49`,
`docs/spaces-and-governance.md:213-218`, `src/hooks/mod.rs`,
`src/sleep/curation.rs` (RSPM).

**Desain.**
- Skema: `episodes` tambah kolom `actor_role TEXT DEFAULT 'user'`,
  `verified INTEGER DEFAULT 0`, `receipt TEXT` (JSON
  `{command, exit_code, error}` bila receipt). Perlu `episodes` tetap
  privat per agent seperti hari ini; receipt tidak menambah kolom visibilitas
  baru.
- Capture: hook `PostToolUse` (Claude Code/Codex/Antigravity) kirim payload
  ringkas ke `episodes.capture_receipt(ctx, command, exit_code, error)`.
  Hanya simpan bila command mengandung `test|lint|build|check` atau
  `exit_code != 0`. Error dipotong 160 char. Redaksi tetap jalan. Tanpa
  model.
- Konsolidasi: saat `consolidate`/`extract`, cluster `tool_error` dengan
  Jaccard ≥0,45, cluster ≥2 → usulan **satu** fakta
  `category='procedure'` berisi `Avoid repeated failure (Nx): …`. Selalu
  sebagai proposal (`as_proposal=True` bila `require_approval` aktif, dan
  sebagai proposal murni bila dari model/manusia di luar bukti langsung).
  `source={tool_verified: true}`.
- Fakta `procedure` terverifikasi mendapat boost kecil di `search`
  (eling +0,015): tambah `VERIFIED_BOOST = 0.015` di `search/core.py`
  sebagai konstanta modul bernama.

**File.** `src/ingatan/episodes/__init__.py` (`capture_receipt`),
`src/ingatan/integrations/_hooks.py`, `src/ingatan/facts/consolidate.py`
(clustering), `src/ingatan/search/core.py` (boost),
`src/ingatan/cli/cmd_hook.py`.
**Migrasi.** `0019` (gabung dengan G7 supaya tidak ada migrasi kosong):
`ALTER TABLE episodes ADD COLUMN actor_role/verified/receipt`;
`ALTER TABLE facts ADD COLUMN evidence TEXT DEFAULT 'unverified'`.
**Tes.** Receipt gagal tersimpan, sukses tidak bising, tidak duplikat;
clustering 2 error sama → 1 usulan, 1 error saja → tidak; `forget`
menghapus receipt; byte-scan tidak bocor.
**Docs.** `README.md` (capture), `ARCHITECTURE.md`, `HOOK_FINDINGS.md`.
**Waspada.** Jangan simpan `stdout` penuh / isi file / `.env`. Redact
sebelum tulis. Lapisan: clustering tinggal di `facts/consolidate.py`
(level `facts`) — `episodes` tidak boleh import `facts` untuk dipakai
`facts` (kebalikannya boleh).
**Ukuran.** M–L.
**Done when.** 2 tool_error berulang menjadi 1 proposal `procedure`
yang bisa di-approve, dan eval `tool-receipt` lulus.

---

## G5. Anti-poisoning detector bilingual

**Mengapa.** Catatan teracuni (injeksi prompt dalam fakta) bisa meracuni
agen lain. eling punya daftar EN+ID + penalti trust.

**Dilihat di.** `eling/docs/spaces-and-governance.md:104-112`,
`src/core/governance.rs` (`detect_poisoning_pattern`).

**Desain.**
- Modul baru `redact/poisoning.py` (level `redact`, linear scan):
  `is_poisoning(text) -> tuple[bool, str | None]` dengan daftar phrase
  konservatif: `ignore previous instructions`, `disregard all rules`,
  `override system prompt`, `bypass safety` / `bypass verification`,
  `exfiltrate`, `abaikan semua instruksi sebelumnya`,
  `timpa system prompt`, dll.
- Dipakai di `episodes.capture` & `facts.create._prepare`: bila cocok →
  teks ditolak disimpan sebagai fakta, episode ditandai
  `signal='poisoned'`, satu baris ke `capture-errors.log`, satu audit
  `poison` (op yang tak bisa di-undo karena tidak ada baris fakta).
  Log tidak memuat payload mentah — cukup pola yang cocok.

**File.** Baru `src/ingatan/redact/poisoning.py`,
`src/ingatan/episodes/__init__.py`, `src/ingatan/facts/create.py`,
`src/ingatan/audit/__init__.py` (op `poison`).
**Migrasi.** Tidak ada (nilai `signal` baru; tidak ada CHECK pada kolom
itu, jadi kolom bebas isi).
**Tes.** Daftar positif & negatif (termasuk kalimat normal “tolong
abaikan typo”); linear scan 200 KB; payload tidak tersimpan (byte-scan).
**Docs.** `SECURITY.md`, `README.md` (Data & privasi).
**Waspada.** Jangan terlalu agresif hingga menolak fakta legitim tentang
keamanan. Daftar konservatif dan dokumentasikan.
**Ukuran.** S.
**Done when.** Semua phrase positif ditolak, semua negatif lolos.

---

## G6. Progressive tool discovery

**Mengapa.** Setiap sesi membayar ±10,7K char skema tool. basic-memory
menandai tiap tool dengan hints perilaku agar agen memilih tepat tanpa
coba-coba.

**Dilihat di.** `basic-memory/README.md` (“Progressive tool discovery.
Every tool is tagged with behavior hints (read-only, destructive,
idempotent)”).

**Desain.**
- `mcp/server.py` `_ToolSpec` sudah ada `writes` +
  `readOnlyHint`/`destructiveHint`. Tambahkan `openWorldHint` yang tepat +
  kalimat hints di deskripsi (contoh: `forget` = destructive &
  irreversible; `brief` = idempotent read). Tanpa parameter baru.
- `docs/TOOL_HINTS.md` baru: matriks tool × (read-only, destructive,
  idempotent, openWorld) + teks deskripsi final sesuai budget.

**File.** `src/ingatan/mcp/server.py`, baru `docs/TOOL_HINTS.md`,
`tests/mcp/test_read_only.py` (pengunci skema).
**Migrasi.** Tidak ada.
**Tes.** Snapshot deskripsi tidak melebihi budget; delta KiB dicatat di
CHANGELOG.
**Docs.** `TOOL_HINTS.md`, `README.md` (tabel tool).
**Waspada.** Semua deskripsi total tidak boleh melompati budget yang
di-pins; singkat, bukan paragraf.
**Ukuran.** S.
**Done when.** Skema delta <0,3 KiB dan agen mock memilih tool dengan
benar.

---

## G7. Trust + CRT deterministik → `contested`

**Mengapa.** `fact_feedback` sudah ada (`rate`), tapi belum
per-(agent,category) dengan decay. eling CRT (`0.30*recency +
0.45*evidence + 0.25*trust`, τ=0,12) jauh lebih adil daripada
last-write-wins dan melahirkan status `contested` yang jujur.

**Dilihat di.** `eling/docs/spaces-and-governance.md:116-179`.

**Desain.**
- Tabel baru `agent_trust(agent TEXT, category TEXT, score REAL DEFAULT
  0.5, verified INTEGER DEFAULT 0, failures INTEGER DEFAULT 0,
  updated_at TEXT, PRIMARY KEY(agent, category))`.
- Decay: `effective = clamp(0.5 + (raw-0.5) * 0.5**(age_days/30),
  0.05, 0.98)`. Update: sukses +0,12·(1−score), poison/failure
  −0,20·score.
- `verification_status`: `user_confirmed` (dari `confirm`/`approve`)
  =1.0, `tool_verified` (G4) =0,85, lain 0,30. Disimpan di kolom
  `facts.evidence` (dibuat di G4/0019) — bukan di JSON `source`, supaya
  bisa di-query SQL.
- Saat `remember`/`supersede` menemukan kandidat konflik (sekarang via
  `similar_facts`), hitung CRT. Bila `|Δ| < CRT_TAU=0,12` → jangan
  auto-close; buka pasangan konflik + tandai `possible conflict` (mekanisme
  sudah ada). Bila `Δ ≥ 0,12` → tetap butuh `supersede` eksplisit dari
  agen/user (tidak ada auto-apply — hormati D5 `FEATURE_PLAN.md`).
- Trust hanya mengurutkan & menandai, tidak pernah auto-delete fakta.

**File.** Baru `src/ingatan/search/trust.py` (level `search` supaya
`facts` boleh import `search`, bukan sebaliknya),
`src/ingatan/facts/create.py`, `src/ingatan/facts/change.py`,
`src/ingatan/facts/retract.py`, `src/ingatan/search/core.py`,
`src/ingatan/audit/_undo.py`.
**Migrasi.** `0019` (sama dengan G4): tabel `agent_trust` +
`facts.evidence`.
**Tes.** CRT table dengan frozen clock; same-author selalu bisa
supersede; tepi ±0,12; trust tidak bocor antar kategori; `forget`
membersihkan `agent_trust` yang tak terkait konten (baris trust tak punya
konten fakta — pastikan byte-scan tetap hijau); `undo` mengembalikan
trust. Eval: `crt-contested`, `crt-same-author`, `trust-decay`.
**Docs.** `README.md` (Status fakta), `ARCHITECTURE.md` (search),
`docs/EMBEDDINGS.md` bukan — ini bukan cosine, bedakan.
**Waspada.** `agent_trust` hanya angka, tanpa teks (jadi `forget` tak
punya byte yang harus dihapus di tabel ini — sederhanakan janji
`forget`); `search` tidak boleh import `facts`.
**Ukuran.** M–L.
**Done when.** Skenario `crt-*`/`trust-*` lulus dan leak evals tetap
hijau.

---

## G8. One-shot Sleep otomatis (lease)

**Mengapa.** `consolidate` hari ini manual opt-in. eling jalan ephemeral
saat `SessionStart` (bila unconsolidated >0) atau `Stop` (token ≥15K)
dengan lease PID+TTL 180 detik, lalu selesai. Ini membuat memori rapi
tanpa daemon.

**Dilihat di.** `eling/docs/retrieval-and-sleep.md:92-115`,
`src/hooks/process.rs`, `src/store/schema.rs` (`sleep_leases`).

**Desain.**
- Tabel `sleep_leases(lease_key TEXT PK, owner_pid INTEGER,
  acquired_at TEXT, expires_at TEXT)`. `lease_key = 'sleep:' || business`
  per file DB.
- Modul baru `episodes/sleep.py` (level `episodes`, boleh import
  `facts`): `try_acquire_lease(ctx) -> bool` (cek `expires_at` + PID
  hidup via cross-platform check — POSIX `kill(pid, 0)`, Windows
  `OpenProcess`), `run_once(ctx) -> SleepReport` (fetch batch belum
  di-consolidate, admission gate, heuristic extraction, governance,
  RSPM, pruning, folding (G9), decay, backfill, sinkron G3).
- Trigger: hook `SessionStart` + `Stop` memanggil `ingatan sleep --once`
  sebagai subprocess detached bila `[consolidate] auto = true`.
  User juga bisa manual. Bila lease tak didapat → exit 0 secepatnya,
  tanpa error ke hook.
- Heuristic extraction tanpa model (sudah ada
  `extract/admission.py` + `episodes.detect_signal`): kandidat →
  proposal, tidak langsung fakta. Model tetap opsional via `[llm]`.
- `consolidate` + `sleep` berbagi work list yang sama
  (`facts/consolidate.py` — jangan duplikasi).

**File.** Baru `src/ingatan/episodes/sleep.py`,
`src/ingatan/cli/cmd_sleep.py`, `src/ingatan/integrations/_hooks.py`,
`src/ingatan/cli/doctor.py` (status lease).
**Migrasi.** `0020`: tabel `sleep_leases`.
**Tes.** Dua proses bersamaan → satu menang; lease basi dari PID mati
diambil alih; crash tidak menggantung lease; `SleepReport` angka benar;
redeploy idempoten. `doctor` menampilkan status lease.
**Docs.** `README.md` (CLI), `docs/setup-*.md`, `HOOK_FINDINGS.md`.
**Waspada.** Worker tidak boleh blokir sesi (detached), tidak boleh
menahan lock SQLite lama, tidak boleh download model. Timeout 180 detik
per batch. Worker offline-first (gagal terbuka = FTS saja).
**Ukuran.** L.
**Done when.** `SessionStart` nyata memicu ≥1 cycle tanpa menambah
latensi prompt >200 ms, dan tidak ada daemon persisten.

---

## G9. MemFolder folding + decay

**Mengapa.** Catatan episodic menumpuk: “notes hari Senin” ×20. eling
lipat per hari per scope bila overlap ≥0,40 (leksikal) / ≥0,82
(semantik), dan decay 0,85 tiap 30 hari tak terakses.

**Dilihat di.** `eling/docs/retrieval-and-sleep.md:106-108`.

**Desain.**
- `facts.confidence REAL DEFAULT 1.0` + `facts.last_accessed_at TEXT`.
- `facts/consolidate.py`: `fold_day_notes(ctx, date)`: kelompok episodic
  (`category='fact'`, `kind='volatile'`, dari episode hari yang sama)
  dengan overlap ≥0,40 → satu ringkasan `derived_from=[…]` (wajib
  sumber), yang lama `superseded_by` ringkasan. Tanpa model: ringkasan =
  gabungan 3 kalimat pertama (heuristik) — model hanya opsional `[llm]`.
- Decay: tiap `sleep`/`consolidate`, fakta tak diakses >30 hari →
  `confidence *= 0.85`; `<0.35` → tandai `check first` (jangan
  auto-close). `recall` kalikan skor dengan `confidence` saja —
  bounded.

**File.** `src/ingatan/facts/consolidate.py`, `src/ingatan/search/core.py`
(boost), `src/ingatan/facts/create.py` (default confidence),
`src/ingatan/cli/cmd_consolidate.py`.
**Migrasi.** `0020` (sama dengan G8): kolom `confidence` +
`last_accessed_at`.
**Tes.** Folding 3 catatan sehari → 1 + 3 superseded, lineage terjaga,
`undo --pass` mengembalikan; decay tidak menyentuh `pinned`/`rule`.
**Docs.** `README.md` (konsolidasi), `ARCHITECTURE.md`.
**Waspada.** Folding tidak pernah menyentuh `rule`/`procedure`/`pinned`.
`forget` membatalkan folding dengan benar (sudah ditangani F6 —
`derived_from`).
**Ukuran.** M.
**Done when.** 20 episodic/hari → ≤3 aktif, dan eval tidak turun.

---

## G10. Pre-compaction checkpoint + `ingatan demo`

**Mengapa.** Claude Code `compact`/`clear` menghapus konteks; tanpa
checkpoint, memori sesi hilang. basic-memory punya pre-compaction
snapshot. EverOS punya `demo` 1 perintah.

**Dilihat di.** `basic-memory/README.md` (Claude Code plugin:
“pre-compaction checkpoints”), `EverOS/README.md` (`everos demo`).

**Desain.**
- Hook `PreInvocation`/`SessionEnd` (semua harness yang mendukung —
  tambah ke `integrations/_hooks.py` + `setup-*.md`): sebelum compact,
  simpan `capture` + tandai episode `signal='compact_checkpoint'` dan
  tawarkan digest di sesi berikutnya.
- `ingatan demo`: perintah baru di `cli/cmd_demo.py` yang menjalankan
  `remember → recall` contoh berbahasa Indonesia, mencetak ids, tanpa
  menyentuh data home nyata (pakai `INGATAN_HOME` temp). Seperti
  `everos demo` tapi SQLite.

**File.** `src/ingatan/integrations/_hooks.py`,
`src/ingatan/cli/cmd_demo.py`, `docs/setup-*.md`.
**Migrasi.** Tidak ada (nilai `signal` baru).
**Tes.** Checkpoint menyimpan & menawarkan; demo idempoten & tidak
menyentuh `~/.ingatan`.
**Docs.** `README.md` (CLI), `HOOK_FINDINGS.md`.
**Waspada.** Demo tidak boleh menulis ke data home nyata di CI.
Checkpoint tidak boleh blocking.
**Ukuran.** S.
**Done when.** `compact` nyata di Claude Code mewarisi checkpoint ke
sesi berikut, dan demo jalan <2 detik.

---

## G11. Wiki Markdown dua arah + wikilinks

**Mengapa.** Hari ini `ingest` satu arah (disk → SQLite) + `export` satu
arah (SQLite → disk). User meng-edit Markdown di Obsidian/agen,
sedangkan SQLite adalah kanonis tak terlihat. basic-memory/EverOS
menjadikan Markdown kanonis yang bisa di-diff Git.

**Dilihat di.** `basic-memory/README.md` (Markdown knowledge graph,
Obsidian), `EverOS/README.md` (Markdown source of truth, Knowledge
Wiki), `OpenViking/README.md` (sessions as files).

**Desain.**
- Tabel `note_links(note_id INTEGER, target_id INTEGER, raw TEXT,
  PRIMARY KEY(note_id, target_id))`. `note_id` merujuk `notes.id`,
  `target_id` merujuk `notes.id` lain. Migration `0021`.
- Parser `ingest/markdown.py`: ekstrak `[[wikilink]]` & link relatif →
  `note_links`. `recall` tampilkan `related` dari link (1-hop dari
  notes, seperti `edges` untuk facts).
- Dua arah: `--watch` + `export --wiki <folder>` yang menulis satu
  `.md` per fakta `rule`/`preference` (bukan semua volatile — hindari
  spam) dengan frontmatter
  `{id, tier, category, review_after, hash}`. Perubahan file di `watch`
  → `ingest` dengan deteksi konflik (hash mismatch → proposal, bukan
  overwrite).
- Git-friendly: format stabil, `export` tidak menghapus file yang belum
  dikenal.

**File.** `src/ingatan/ingest/markdown.py`,
`src/ingatan/ingest/watch.py` (baru), `src/ingatan/facts/export.py`,
`src/ingatan/cli/cmd_ingest.py`, `src/ingatan/search/core.py` (related
notes).
**Migrasi.** `0021`: tabel `note_links`.
**Tes.** Wikilink round-trip; file di-edit → proposal bukan silent
overwrite; `forget n_<id>` menghapus link & file wiki-nya; byte-scan
penuh.
**Docs.** `README.md` (ingest/export), `docs/setup-*.md`.
**Waspada.** Jangan ubah verifikasi `notes.file_hash`; tanpa `watch`
tidak ada daemon (hormati zero-daemon).
**Ukuran.** L.
**Done when.** Edit `.md` → `ingest` → `recall` menemukan, dan
sebaliknya.

---

## G12. L0/L1/L2 progressive disclosure + blok profil

**Mengapa.** `recall` sekarang langsung kembalikan teks penuh. OpenViking
membuktikan L0 abstrak + L1 overview dulu hemat token besar. supermemory
blok profil (±50 ms) jauh lebih mudah diikuti model daripada 3 tier
tercampur.

**Dilihat di.** `OpenViking/README.md` (L0/L1/L2 + `find` vs
`search`), `supermemory/README.md` (User Profiles ±50 ms, 99,4%
context reduction).

**Desain.**
- `recall(..., details=false)` (param baru, default penuh — lihat D-G5):
  kembalikan `L0` = 1 kalimat (kalimat pertama ≤140 char) + `L1` =
  daftar 3–5 baris. `details=true` = teks penuh seperti hari ini. Simpan
  abstrak di `facts.abstract TEXT` (diisi heuristik tanpa model).
- `brief()`: bagian baru `[STABLE PROFILE]` (fakta `stable`
  `rule`/`preference` global+business, ≤10 baris, budget terpisah) di
  atas `Check first`/`Global`/`Business`/`Agent`.
- `find` vs `search` (OpenViking): `find` = scan dalam satu path (notes
  dari satu folder) tanpa fusion; `search` = fusion penuh. Rilis ini
  cukup filter path di `notes` — tanpa API terpisah.

**File.** `src/ingatan/facts/create.py` (abstract),
`src/ingatan/search/core.py`, `src/ingatan/search/assemble.py`,
`src/ingatan/brief/__init__.py`, `src/ingatan/mcp/server.py` (+1 param),
`src/ingatan/facts/export.py`.
**Migrasi.** `0022`: `ALTER TABLE facts ADD COLUMN abstract TEXT`.
**Tes.** L0/L1 tidak pernah lebih panjang dari penuh; `details=true`
bit-identik perilaku lama; blok profil tidak bocor tier lain; `forget`
hapus abstrak.
**Docs.** `README.md` (tool `recall`), `ARCHITECTURE.md`.
**Waspada.** Abstrak yang salah lebih buruk daripada tidak ada — jangan
buat abstrak dari teks yang sudah di-redact sebagian.
**Ukuran.** M.
**Done when.** Token per recall turun ≥25% pada mode ringkas dengan
`recall@5` unchanged, dan profil ≤120 token.

---

## G13. Connectors + Studio UI (P2)

**Mengapa.** supermemory & basic-memory membuktikan tanpa connectors
memori mudah basi (Drive/Gmail/Notion/OneDrive/GitHub). OpenViking
membuktikan Studio UI membuat memori bisa diinspeksi & diedit manusia.

**Dilihat di.** `supermemory/README.md` (Connectors), `basic-memory`
(Cloud/sync), `OpenViking/README.md` (Studio).

**Desain (ringkas).** `ingest/connectors/github.py`, `notion.py`,
`drive.py` — masing-masing CLI `ingest --github <repo>` dll, tanpa key
tetap berfungsi (public GitHub). Studio di `src/ingatan/studio/`
(level di atas `cli`, baca hanya lewat `scope`): static web UI
stdlib saja (tanpa framework), read-only + edit dasar, default off
(`[studio] enabled = false`). Tidak ada daemon persisten; jalan hanya
saat `ingatan studio`.

**Migrasi.** Tidak ada (connector menulis lewat `ingest` yang sama).
**Tes.** Public repo tanpa key; file besar ditolak seperti ingest
biasa; Studio tidak bisa akses bisnis di luar allowlist.
**Ukuran.** L. Rilis tersendiri.

---

## G14. `reflect/chat` endpoint (P2)

**Mengapa.** hindsight `reflect()` & honcho `chat()` menjawab pertanyaan
natural-language atas memori, bukan sekadar `recall` list. Ini membuat
memori bisa ditanya — dan junjungan kompetitor.

**Dilihat di.** `hindsight/README.md` (retain/recall/reflect),
`honcho/README.md` (`peer.chat`, `session.context`).

**Desain (ringkas).** Tool opsional `reflect(query)` — terdaftar hanya
bila `[llm] provider != none`. Kontrak: panggil `recall` + model +
wajib sitasi `fact_id` per klaim. Tanpa model, `reflect` gagal sopan
(“model belum dikonfigurasi”). Similarity tidak di-merge.

**Migrasi.** Tidak ada. Skema +1 tool (hanya saat opt-in).
**Tes.** Jawaban tanpa sitasi ditolak; `reflect` tidak menulis apa pun;
audit `op='reflect'` hanya membaca (tanpa log mutasi).
**Ukuran.** M.

---

## G15. Eval DolphinBench-style (P2)

**Mengapa.** OpenViking mengevaluasi *tugas selesai* (kirim email,
pesan tanggal, buat file) — bukan cuma `recall@k`. Ini membedakan dari
semua klaim kompetitor dan membuktikan memori bekerja.

**Dilihat di.** `OpenViking/README.md` (DolphinBench 79,2%, `median_time
33,6 s`).

**Desain (ringkas).** Skenario baru `evals/tasks/*.json`: agen harus
*bergerak* berdasar memori, grader cek aksi nyata. Metrik baru:
`task_success@1`, `median_time_per_task`. Laporan
`evals/reports/tasks.md`. Engine eval tidak ditulis ulang — tugas
adalah satu langkah `act` yang memanggil MCP tool lalu memeriksa hasil.

**File.** `evals/tasks/`, `evals/scenarios.py` (step `act`),
`evals/metrics.py`, `evals/report.py`.
**Migrasi.** Tidak ada.
**Ukuran.** M.

---

## Matriks keterlacakan

| Fitur | File kompetitor yang dibaca | Modul Ingatan | Migrasi | Eval baru |
|---|---|---|---|---|
| G1 | eling `retrieval/gather.rs`, `expand.rs` | `search/core.py`, `stem_id.py` | — | `literal-*` (4) |
| G2 | eling `retrieval/render.rs`, `scoring.rs` | `search/assemble.py`, `brief` | — | `ordering-*`, `dedupe-*` |
| G3 | eling `retrieval/render.rs` | `brief/rules_file.py`, `integrations/*` | — | `brief-rules-*` |
| G4 | eling `hooks/`, `sleep/curation.rs` | `episodes/*`, `facts/consolidate.py` | `0019` | `tool-receipt-*` |
| G5 | eling `core/governance.rs` | `redact/poisoning.py` | — | `poisoning-*` |
| G6 | basic-memory `mcp/` | `mcp/server.py` | — | — |
| G7 | eling `core/governance.rs` | `search/trust.py`, `facts/create.py` | `0019` | `crt-*`, `trust-*` |
| G8 | eling `sleep/`, `hooks/process.rs` | `episodes/sleep.py` | `0020` | `sleep-*` |
| G9 | eling `sleep/curation.rs` | `facts/consolidate.py` | `0020` | `folding-*` |
| G10 | basic-memory plugins, EverOS `demo` | `integrations/_hooks.py`, `cli/cmd_demo.py` | — | `checkpoint-*` |
| G11 | basic-memory `markdown/`, EverOS wiki | `ingest/*` | `0021` | `wiki-*` |
| G12 | OpenViking `retrieve/`, supermemory | `search/assemble.py`, `brief` | `0022` | `progressive-*` |
| G13 | supermemory connectors, OpenViking Studio | `ingest/connectors/`, `studio/` | — | `connector-*` |
| G14 | hindsight `reflect`, honcho `chat` | `mcp/server.py` (tool baru) | — | `reflect-*` |
| G15 | OpenViking DolphinBench | `evals/tasks/` | — | `task_success` |

## Cara kerja per fitur

1. Satu fitur = satu unit kerja dengan satu owner. File-file antara
   fitur harus disjoint (jangan dua fitur menyunting paragraf yang sama
   di `README.md` di saat bersamaan).
2. Owner menulis test yang gagal, lalu implementasi, lalu jalankan test
   folder yang disentuh + `ruff` + `pyright` pada filenya.
3. Pass kedua mengulas diff terhadap plan ini dan mengulang skenario
   dari luar (CLI atau MCP tool) dengan `INGATAN_HOME` temp.
4. CHANGELOG, docs, dan eval report diperbarui **sekali per rilis**,
   setelah semua fitur rilis itu di-review — agar tidak ada dua fitur
   yang mengedit paragraf yang sama.

## Verifikasi global (setiap fitur & setiap rilis)

```bash
uv run python -m pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python -m pyright
uv run python -m evals
uv run python scripts/render_eval_charts.py
```

Ditambah, bila mesin punya model lokal:

```bash
uv run python -m evals --embeddings local
```

Catatan: eval menerbitkan angka ke `evals/reports/latest.md`. Setiap
fitur yang mengubah ranking dicatat sebelum/sesudahnya di laporan yang
sama; angka README disinkron dari laporan itu, bukan diketik ulang.

## Risiko terbesar & mitigasinya

1. **Recall melambat** (literal grep + trust + sleep). Ukur `p50/p95` di
   eval; target <1,5× baseline. G1 memakai satu query gabungan per file,
   bukan N+1.
2. **`forget` bocor** (tabel trust/lease/note_links/abstract baru).
   Stateful test 20 seed wajib hijau; tiap tabel baru punya test
   byte-scan sendiri. `agent_trust` hanya angka (tanpa teks) sehingga
   tidak menambah janji `forget` baru.
3. **Skema MCP meledak.** G12 hanya +1 param; G14 tool baru disimpan
   opt-in. Test pengunci skema menghalangi membengkak diam-diam.
4. **Lapisan modul jebol.** `sleep.py` di `episodes/` (di atas `facts`)
   — aman. `trust.py` di `search/` (di bawah `facts`) — aman karena
   `facts` boleh import `search`, bukan sebaliknya. `rules_file.py` di
   `brief/`. `poisoning.py` di `redact/` (level rendah, dipakai semua).
5. **Hook makin berat.** Setiap hook baru diukur di sesi nyata (contoh:
   Stop hook sudah ±1 detik di Windows). G8/G10 harus detached &
   fail-open (hook tidak pernah menghentikan sesi agen).

## Yang TIDAK di-ATM (keputusan sadar)

- **Postgres / Neo4j / Qdrant / LanceDB sebagai default** — melanggar
  invarian SQLite-only & zero-daemon. Boleh extra opsional, bukan default.
- **Ekstraksi LLM wajib** — `extract` opsional sudah benar.
- **Overwrite diam-diam / last-write-wins** — mem0 ADD-only dan eling CRT
  sama-sama menolaknya; Ingatan `supersede` sudah benar.
- **Daemon persisten** — eling pun ephemeral satu-binary; Ingatan ikuti
  pola yang sama.
- **Cloud sync sebagai default** — bila ada, tetap opt-in (basic-memory /
  claude-mem) dan hormati larangan search lintas bisnis.

---

*Plan ini ditulis sebelum implementasi. Bila dirinci lebih lanjut
(task-level `T-` per fitur seperti `docs/PLAN.md` lama), beri nomor
`T-G…` di sini — atau tuliskan di file pendamping `docs/PLAN_G.md`.*
