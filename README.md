<div align="center">

<img src="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/ingatan-mark.svg" width="96" height="96" alt="Ingatan">

# Ingatan

**Memory for AI agents that knows when to doubt itself.**<br>
**Memori untuk agen AI yang tahu kapan harus meragukan dirinya sendiri.**

A local MCP server backed by plain SQLite files. Full-text search out of the box with zero API keys and no model; offline semantic search is an optional add-on.<br>
Server MCP lokal di atas berkas SQLite biasa. Pencarian teks penuh langsung jalan tanpa API key dan tanpa model; pencarian semantik offline adalah tambahan opsional.

<p>
<a href="https://pypi.org/project/ingatan/"><img src="https://img.shields.io/pypi/v/ingatan" alt="PyPI version"></a>
<img src="https://img.shields.io/badge/status-early%20release-b45309" alt="Status: early release">
<a href="https://github.com/araaking/ingatan0-mem/actions/workflows/ci.yml"><img src="https://github.com/araaking/ingatan0-mem/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
<img src="https://img.shields.io/badge/version-0.5.0-0f766e" alt="Version 0.5.0">
<img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10 or newer">
<img src="https://img.shields.io/badge/storage-SQLite%20FTS5-0f766e" alt="Storage: SQLite FTS5">
<img src="https://img.shields.io/badge/protocol-MCP%20stdio-0f766e" alt="Protocol: MCP over stdio">
<img src="https://img.shields.io/badge/license-Apache--2.0-475569" alt="License: Apache-2.0">
</p>

**[Bahasa Indonesia](#bahasa-indonesia)** &nbsp;·&nbsp; **[English](#english)**

</div>

> [!WARNING]
> **Early release (0.5.0).** Core MCP stdio usage has been exercised in real sessions. The Claude Code hooks were exercised in real headless sessions on 0.1.1, and the `SessionStart` brief runs in real interactive sessions on 0.3.0 builds; the other hook changes since then (chat directives, the Stop hook fix) and the setup for the other harnesses are covered by tests so far; the Hermes memory-provider plugin and HTTP behind a reverse proxy or private network are not yet verified end to end (`scripts/smoke_http.py` runs 7 checks against a real `ingatan serve --http` process on a loopback socket). Read [Status](#en-status) before you rely on it.<br>
> **Rilis awal (0.5.0).** Pemakaian inti MCP stdio sudah dijalankan di sesi nyata. Hook Claude Code dijalankan di sesi headless nyata pada 0.1.1, dan brief `SessionStart` berjalan di sesi interaktif nyata pada build 0.3.0; perubahan hook lain sejak itu (chat directive, perbaikan hook Stop) dan setup untuk harness lain sejauh ini baru tercakup oleh tes. Plugin memory-provider Hermes dan HTTP di balik reverse proxy/jaringan privat belum diverifikasi ujung-ke-ujung (`scripts/smoke_http.py` menjalankan 7 pemeriksaan terhadap proses `ingatan serve --http` yang nyata di socket loopback). Baca [Status](#id-status) sebelum mengandalkannya.

## Benchmarks · Ringkasan Benchmark

**SQLite + FTS5 only (zero embeddings, zero API keys)** on raw uncurated conversations — every Ingatan number below is recomputed from [`benchmarks/results/`](https://github.com/araaking/ingatan0-mem/tree/main/benchmarks/results) and verified in CI (full methodology, per-type breakdowns, and costs in [benchmarks/RESULTS.md](https://github.com/araaking/ingatan0-mem/blob/main/benchmarks/RESULTS.md)).<br>
**SQLite + FTS5 saja (tanpa embedding, tanpa API key)** pada percakapan mentah tanpa kurasi — semua angka Ingatan di bawah dihitung ulang dari [`benchmarks/results/`](https://github.com/araaking/ingatan0-mem/tree/main/benchmarks/results) dan diverifikasi otomatis di CI (metodologi lengkap, rincian per jenis pertanyaan, dan biaya di [benchmarks/RESULTS.md](https://github.com/araaking/ingatan0-mem/blob/main/benchmarks/RESULTS.md)).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/benchmark-retrieval-dark.svg">
  <img src="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/benchmark-retrieval-light.svg" width="720" alt="Public retrieval benchmarks on LongMemEval-S and LoCoMo: Ingatan word index reaches 97.2% / 97.2% recall_any@5 on LongMemEval-S and 92.0% / 89.9% on LoCoMo with zero embeddings.">
</picture>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/benchmark-qa-dark.svg">
  <img src="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/benchmark-qa-light.svg" width="720" alt="End-to-end QA accuracy vs oracle ceiling using Ingatan word index only: LoCoMo 85.9% vs 90.9% oracle and LongMemEval-S 81.3% vs 95.5% oracle on muse-ember-1.1.">
</picture>
</p>

| Benchmark / System | Mode / Backend | LongMemEval-S (470 q) | LoCoMo (1,536 q) | Notes · Catatan |
|---|---|---:|---:|---|
| **Ingatan (default · bawaan)** | SQLite FTS5 word index, **0 API keys** | **97.2%** `session` / **97.2%** `turn` (`recall_any@5`) | **92.0%** `session` / **89.9%** `turn` (`recall_any@5`) | ~11–18 ms p50 on LoCoMo · 0 embeddings |
| **Ingatan + local model** | FTS5 + `multilingual-e5-small` (offline) | **98.1%** `turn` (`recall_all@5` 87.4%) | **92.4%** `session` / **91.1%** `turn` (2026-12-25) | Optional local ONNX model |
| **Ingatan QA (`muse-ember-1.1`)** | Word index only (24k-char budget, v0.5 contexts) | **81.3%** vs 95.5% oracle (`multi-session` 59.5%, `single-session-preference` 76.7%) | **85.9%** vs 90.9% oracle (1,668/1,986 overall, 77.4% abstention) | Answerer `low` / judge `medium` · 0% without memory |
| **Ingatan QA (`claude-haiku-5-5`)** | Word index only (2026-12-06 baseline) | **78.5%** vs 94.9% oracle | **81.2%** vs 88.1% oracle | Judge `claude-sonnet-5-5` · 0% without memory |
| *Uteke v0.24.0*\* | Local embedding / default fusion | *98.3%* (`all@5` 87.9%) | *84.0%* (`all@5` 71.6%) | Self-published orientation figure\* |
| *MemPalace*\* | Raw mode | *96.6%* (`all@5` 85.7%) | — | Self-published orientation figure\* |
| *agentmemory*\* | BM25 only | *96.2%* (`all@5` 84.7%) | — | Self-published orientation figure\* |

<sub>*Orientation only (not rerun by us; read from the Uteke comparison tables — harnesses, units, and settings may differ). Offline suites (zero API keys): <b><code>Ingatan-Epistemic-v1</code> 60/60 (100%, 0 leaks, 48.9% L0 token savings)</b> · <b><code>evals.tasks</code> v2 20/20 (100%)</b> · <b>bilingual offline evals: 110 scenarios (107 pass, 2 xfail, 1 skipped, 0 fail)</b>, <code>recall@5</code> <b>98.4%</b>, <code>hit@1</code> <b>92.7%</b>, <code>stale</code> <b>0.0%</b>, <code>leak</code> <b>0.0%</b>, <code>p50</code> <b>3.3 ms</b>.</sub>

## Architecture · Arsitektur

```mermaid
flowchart LR
    subgraph agents["Agents · Agen"]
        cc["Claude Code"]
        he["Hermes Agent"]
        other["Any MCP client"]
    end

    subgraph server["ingatan (one stdio process per agent)"]
        mcp["MCP server<br/>brief · recall · remember · supersede<br/>confirm · retract · forget · history"]
        hooks["Hooks and plugin<br/>capture turns, inject the brief"]
        core["facts · search · brief<br/>proposals · episodes · audit · redact"]
    end

    user["You · Kamu"] --> cli["ingatan CLI<br/>proposals · log · diff · undo · forget"]

    cc --> mcp
    he --> mcp
    other --> mcp
    cc -. "session hooks" .-> hooks
    he -. "memory provider" .-> hooks
    mcp --> core
    hooks --> core
    cli --> core
    core --> biz[("business.db<br/>one file per business")]
    core --> glob[("global.db<br/>facts about the user")]
```

The business and the agent name are fixed when the server starts (or restricted to an explicit `allowed_businesses` list in multi-business mode), so no tool call can reach an unauthorized business. Facts save directly by default (write-then-undo: every change is logged and undoable in the CLI); opt in to `require_approval = true` if you want a manual proposal queue.

Nama bisnis dan nama agen dikunci saat server menyala (atau dibatasi ke daftar `allowed_businesses` pada mode multi-bisnis), jadi tidak ada pemanggilan tool yang bisa menjangkau bisnis di luar izin. Fakta langsung tersimpan secara bawaan (write-then-undo: setiap perubahan tercatat dan bisa di-`undo` di CLI); aktifkan `require_approval = true` bila ingin memakai antrean proposal manual.

---

<a id="bahasa-indonesia"></a>

## Bahasa Indonesia

**Daftar isi:** [Ringkasan](#id-ringkasan) · [Fitur utama](#id-fitur) · [Persyaratan](#id-persyaratan) · [Instalasi](#id-instalasi) · [Mulai cepat](#id-mulai-cepat) · [Mode HTTP](#id-http) · [Konfigurasi](#id-konfigurasi) · [Delapan tool](#id-tool) · [Tier dan antrean proposal](#id-tier) · [Status fakta](#id-status-fakta) · [Forget dan batasannya](#id-forget) · [CLI](#id-cli) · [Data dan privasi](#id-data) · [Angka terukur](#id-angka) · [Status](#id-status) · [Struktur proyek](#id-struktur) · [Pengembangan](#id-pengembangan) · [Peta jalan](#id-peta-jalan) · [Masalah umum](#id-masalah) · [Lisensi dan kredit](#id-lisensi)

**Mulai dalam tiga perintah:**

```bash
uv tool install ingatan
cd proyek-kamu
ingatan setup
```

`ingatan setup` menanyakan nama bisnis dan agen, mau memakai pencarian semantik atau tidak, dan klien mana yang disambungkan, lalu menjalankan pemeriksaan `doctor`.

<a id="id-ringkasan"></a>

### Ringkasan

Ingatan adalah memori bersama untuk agen AI. Ia berjalan sebagai server MCP lewat stdio dan menyimpan semuanya di berkas SQLite di mesinmu sendiri: satu berkas per bisnis, ditambah satu berkas untuk fakta tentang kamu.

Ingatan dibuat untuk orang yang memakai beberapa agen (asisten umum, agen SEO, agen penulis, agen coding) di beberapa bisnis, dan lelah menjelaskan konteks yang sama berulang kali.

<a id="id-fitur"></a>

### Fitur utama

| | Yang dilakukan Ingatan |
|---|---|
| **Fakta punya tanggal tinjau** | Fakta `volatile` punya tanggal tinjau (bawaan 30 hari, bisa diatur per fakta). Setelah lewat, fakta itu tampil di bagian "check first", bukan sebagai kebenaran. Aturan dan preferensi tidak kedaluwarsa kecuali diminta, dan `valid_until` memberi fakta hari terakhir berlakunya. |
| **Pencarian FTS5, semantik lokal opsional (tanpa API key)** | Pencarian berjalan di SQLite FTS5 (BM25 + trigram + imbuhan Indonesia + kamus alias) yang digabung lewat RRF, tanpa model sama sekali. Model embedding offline (`multilingual-e5-small` int8 lewat ONNX Runtime) bersifat opsional: `ingatan embeddings pull`, lalu `provider = "local"`. Ollama, endpoint kompatibel OpenAI, dan Gemini juga didukung. Apa yang ditambahkannya dan berapa biayanya diukur di [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md). |
| **Paham imbuhan Indonesia & alias** | Pelepas imbuhan ringan memperluas query ("dikirim" -> "pengiriman"), ditambah kamus alias per proyek (`ingatan alias add LP "landing page"`) untuk ekspansi dua arah. |
| **Kategori memori, pin, relasi, & time-travel** | Fakta mendukung kategori (`fact`, `rule`, `procedure`, `preference`), `pinned`, deteksi pengulangan persis, relasi antar-fakta (`related_to`, `part_of`), serta pencarian historis `recall(..., as_of="YYYY-MM-DD")`. |
| **Scope dikunci server** | Bisnis dan agen ditentukan dari berkas konfigurasi atau variabel lingkungan saat server menyala. Tidak ada tool yang menerima nama bisnis, dan tidak ada pencarian lintas bisnis. |
| **Langsung simpan, bisa di-undo** | Bawaan memakai pola *write-then-undo* (fakta `business`/`global` langsung tersimpan dan selalu bisa dibatalkan lewat `ingatan undo`). Bila ingin antrean persetujuan manual, set `require_approval = true` di config. |
| **Bisa diaudit dan dibatalkan** | Setiap perubahan masuk log append-only. Kamu bisa membaca, membandingkan, dan membatalkannya. |
| **Lupa berarti benar-benar hilang** | `forget` menghapus isi fakta sampai ke byte di berkas database dan berkas WAL. |
| **Nilai salah tidak masuk lagi** | `retract` menarik fakta yang tidak pernah benar dan menyimpannya sebagai *tombstone*: agen yang membaca sumber keliru yang sama dan mencoba menyimpannya lagi akan ditolak, disertai alasannya. |
| **Rahasia disamarkan** | Teks yang mirip API key, kata sandi, atau token diganti `[redacted]` sebelum disimpan. |

Perbandingan dengan mem0, Hindsight, Graphiti, dan claude-mem ada di [docs/DESIGN.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/DESIGN.md). Perbandingan itu dibuat dengan membaca kode sumber mereka; tidak ada yang dijalankan.

<a id="id-persyaratan"></a>

### Persyaratan

- Python 3.10 atau lebih baru.
- SQLite 3.42 atau lebih baru dengan FTS5, tokenizer trigram, dan FTS5 secure-delete. `ingatan doctor` memeriksa semuanya.
- [uv](https://docs.astral.sh/uv/) untuk instalasi dan pengembangan.
- Tidak perlu Docker, Postgres, atau layanan lain.

<a id="id-instalasi"></a>

### Instalasi

Ingatan ada di PyPI. Satu perintah memasang perintah `ingatan` di environment-nya sendiri:

```bash
uv tool install ingatan
```

Tanpa `uv`, `pipx install ingatan` atau `pip install ingatan` juga bisa. Untuk memasang dari hasil clone (misalnya untuk mengembangkan Ingatan), lihat [Pengembangan](#id-pengembangan).

> Pencarian semantik bersifat opsional dan mati secara bawaan. Untuk menyalakannya, pasang dengan extra `vector` (`uv tool install "ingatan[vector]"`; dari hasil clone tambahkan `--with numpy --with onnxruntime --with sentencepiece`), lalu jalankan `ingatan embeddings enable`. Satu perintah itu mengunduh model (123 MB, sekali saja), menulis `provider = "local"`, dan meng-embed fakta yang sudah ada. Server sendiri tidak pernah mengunduh apa pun. Rinciannya di [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md).

<a id="id-mulai-cepat"></a>

### Mulai cepat

```bash
cd proyek-kamu
ingatan setup --all   # satu perintah untuk mendeteksi & menyambungkan semua harness di mesin (atau `ingatan setup` terpandu)
```

`setup` aman dijalankan dua kali, dan setiap pertanyaannya punya opsi sehingga bisa dijalankan tanpa terminal: `ingatan setup --business tokoku --agent claude-code --no-semantic --client claude-code --yes`, atau `ingatan setup --all --yes` untuk menyambungkan Antigravity, Claude Code, Codex CLI, OpenCode, Pi Code, dan Hermes Agent secara global.

Panduan per agen (server MCP, skill, dan hook/plugin penangkap percakapan):

| Agen | Panduan | Isi |
|---|---|---|
| Antigravity | [docs/setup-antigravity.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-antigravity.md) | Server MCP global, plugin `SessionStart`/`PreInvocation`/`PostToolUse`/`Stop` + pembacaan transkrip bertahap, skill, dan `GEMINI.md` opsional |
| Claude Code | [docs/setup-claude-code.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-claude-code.md) | Server MCP (proyek/user), plus hook untuk menyuntikkan brief dan menangkap percakapan |
| Codex CLI | [docs/setup-codex.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-codex.md) | Server MCP di `~/.codex/config.toml`, `notify` / `Stop` hook, dan `developer_instructions` |
| OpenCode | [docs/setup-opencode.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-opencode.md) | Server MCP dan plugin TypeScript bawaan (`~/.config/opencode/plugins/ingatan.ts`) |
| Pi Code | [docs/setup-pi.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-pi.md) | Ekstensi TypeScript + tool native (`~/.pi/agent/extensions/ingatan.ts`) dan skill |
| Hermes Agent | [docs/setup-hermes.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-hermes.md) | Server MCP, plus plugin memory provider (tangkap turn, suntik brief, recall per-turn, cerminkan `MEMORY.md`/`USER.md`) |

Untuk proyek baru yang belum punya `.ingatan.toml`, jalankan `ingatan init --business tokoku --agent asisten` lalu `ingatan doctor`.

Begitu tersambung, agen memakai tool seperti ini:

```python
remember(
    text="Harga kopi susu naik jadi Rp 18.000 mulai Senin.",
    keywords=["harga", "naik", "kopi", "menu"],  # sinonim dan kata dasar
    entities=["kopi susu"],
)
recall(query="harga kopi susu")
```

<a id="id-http"></a>

### Mode HTTP (opsional)

Satu server Ingatan di mesin yang kamu kuasai (VPS atau server rumah) bisa melayani memori yang sama ke semua perangkat. Klien cukup memakai URL dan token; paket `ingatan` tidak perlu terpasang di sana.

```bash
ingatan token add --business tokoku --agent claude-mac [--read-only]  # token tampil sekali
ingatan serve --http [--read-only]                                    # 127.0.0.1:8765, jalur /mcp
```

Setiap token terikat ke satu bisnis dan satu agen. Tidak ada enkripsi di dalam Ingatan: pasang reverse proxy atau jaringan privat (Tailscale, WireGuard) di depannya. Hook dan plugin Hermes belum bisa lewat HTTP. Panduan lengkap: [docs/setup-http.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-http.md).

<a id="id-konfigurasi"></a>

### Konfigurasi

`.ingatan.toml` dicari di folder saat ini atau folder induk terdekat:

```toml
business = "tokoku"
agent = "claude-code"

[brief]
token_budget = 1000
# max_pinned = 20           # batas fakta tersemat per tier (bawaan: 20)
# episode_share = 0.2       # porsi anggaran yang boleh dilepas fakta demi satu episode (0 sampai 0,5)
# actr_alpha = 0.0          # opsional: peringkat ekor ACT-R saat fakta reguler melebihi anggaran (0,0 sampai 10,0)

# [recall]
# token_budget = 2000       # batas token keluaran recall bawaan (opsional)
# fusion = "rrf"            # opsional: rrf (bawaan) | interleave | magnitude
# lexical_prf = false       # opsional: ekspansi istilah RM3-lite dua-lintasan tanpa LLM (bawaan: mati)
# touch_throttle_seconds = 0.0  # HANYA di ~/.ingatan/config.toml: jeda penulisan use_count (0,0 sampai 3600,0 dtk)

# [time]
# timezone = "Asia/Jakarta" # zona waktu parser tanggal recall (bawaan: zona lokal mesin); tanpa data zona (Windows): pasang paket `tzdata` atau pakai offset tetap `+07:00`

# [server]
# read_only = true          # paksa mode baca-saja (PRAGMA query_only, tanpa tool tulis)

# [feedback]
# enabled = true            # aktifkan tool MCP `rate` & sinyal peringkat umpan balik (bawaan: mati)

# [consolidate]
# enabled = true            # aktifkan konsolidasi berkala ("dreaming") & tool `consolidate` (bawaan: mati)
# min_new_facts = 30        # minimal fakta baru sebelum konsolidasi ditawarkan
# min_hours = 24            # minimal jam sejak pass terakhir

# [stats]
# record_misses = true      # catat query recall yang 0 hasil untuk `ingatan gaps` (bawaan: mati)

# Di ~/.ingatan/config.toml (atau env) saja — bukan di .ingatan.toml proyek:
# [hooks]
# inject_recall = true      # suntikkan hingga 3 hasil recall per prompt pada Claude Code (bawaan: mati)
# directives = false        # jangan simpan prompt "ingat bahwa ..." sebagai fakta (bawaan: nyala; .ingatan.toml proyek boleh mematikannya)
# subagent_brief = false    # jangan beri subagent baru ringkasan aturan (bawaan: nyala)
# failure_recall = false    # jangan cari fakta terkait saat satu perintah gagal berulang (bawaan: nyala)
# file_recall = true        # tunjukkan fakta yang menyebut berkas yang akan diedit (bawaan: mati; jalankan lagi `ingatan hooks install`)
# usage_reminder = true     # ingatkan sesi yang lama tidak memakai memori (bawaan: mati; idem)

# Pencarian semantik opsional (bawaan: mati). Lihat docs/EMBEDDINGS.md.
# [embeddings]
# provider = "local"         # none (bawaan) | local; static | ollama | openai | gemini hanya di ~/.ingatan/config.toml
# model = "xenova/multilingual-e5-small"   # model lokal bawaan (int8, unduhan 123 MB)
# threads = 2                # thread ONNX (hanya memengaruhi kecepatan, bukan RAM)
# idle_unload_seconds = 300  # lepas model lokal dari RAM setelah diam 5 menit (0 = tetap muat)
# defer = true               # remember langsung menyimpan; server mengisi vektor & cek konflik makna belakangan
# shared = true              # satu proses memegang model untuk semua sesi (hanya 127.0.0.1), bukan satu salinan per sesi
# recall_floor = 0.83        # ambang kemiripan; bawaannya dikalibrasi per keluarga model
# static_table = "/path/ke/model.istv"     # HANYA di ~/.ingatan/config.toml / env (absolut); STATIC_PROFILE belum terkalibrasi
# reranker = "none"          # HANYA di ~/.ingatan/config.toml / env: none (bawaan) | local (cross-encoder opsional)
# reranker_model = "..."     # HANYA di ~/.ingatan/config.toml / env: subdirektori di dalam reranker_model_dir
# reranker_model_dir = "/path/ke/rerankers" # HANYA di ~/.ingatan/config.toml / env (absolut)
# reranker_multilingual = false            # HANYA di ~/.ingatan/config.toml / env (cegah rerank non-Latin/ID bila false)
# reranker_timeout_ms = 150  # HANYA di ~/.ingatan/config.toml / env (1..10000 ms, gagal-terbuka)

# Ekstraksi fakta opsional (bawaan: mati), hanya dipakai oleh `ingatan extract`:
# isi [llm] di ~/.ingatan/config.toml, bukan di sini.
# [llm]
# provider = "ollama"       # none (bawaan) | ollama | openai (endpoint apa pun yang kompatibel dengan OpenAI)
# model = "..."             # wajib diisi: Ingatan tidak memilihkan model
# api_base = "http://localhost:11434"
```

`.ingatan.toml` proyek hanya boleh **memperketat**, karena repo hasil clone belum tentu tepercaya. Pengaturan yang bisa mengirim teks keluar mesin atau melonggarkan pengamanan hanya dibaca dari `<INGATAN_HOME>/config.toml` (bawaan `~/.ingatan/config.toml`) dan variabel lingkungan: penyedia embedding jarak jauh (`ollama`, `openai`, `gemini`), `model_dir`, penyedia `[llm]`, `api_base` dan `api_key_env`, serta `[hooks].inject_recall` (berkas proyek boleh mematikannya, tetapi tidak bisa menyalakannya). Berkas proyek boleh memilih `provider = "none"` atau `"local"`, boleh menyalakan `require_approval` tetapi tidak bisa mematikannya bila config home menyalakannya, dan `allowed_businesses` di sana hanya mempersempit daftar di config home. Pengaturan yang diabaikan dilaporkan di stderr beserta tempat yang benar.

Bisnis atau agent yang dipilih `.ingatan.toml` proyek baru dipakai setelah dikonfirmasi sekali dari terminal: jalankan `ingatan status` (atau `ingatan init`) di folder itu. Hook dan server MCP stdio tidak pernah mengonfirmasinya sendiri; mereka menolak berkas yang belum dikonfirmasi dengan pesan yang menyebut perintah itu.

| Variabel lingkungan | Fungsi |
|---|---|
| `INGATAN_BUSINESS` | Menimpa `business` dari berkas konfigurasi |
| `INGATAN_AGENT` | Menimpa `agent` dari berkas konfigurasi |
| `INGATAN_HOME` | Folder data. Bawaan: `~/.ingatan/` |
| `INGATAN_READ_ONLY` | Menimpa `[server].read_only` (`1`/`0`) |
| `INGATAN_REQUIRE_APPROVAL` | Menimpa `require_approval` (`1`/`0`) |
| `INGATAN_TIMEZONE` | Menimpa `[time].timezone` (mis. `Asia/Jakarta`); nilai yang salah menggagalkan start dengan pesan jelas |
| `INGATAN_FEEDBACK_ENABLED` | Menimpa `[feedback].enabled` (`1`/`0`) |
| `INGATAN_CONSOLIDATE_ENABLED` | Menimpa `[consolidate].enabled` (`1`/`0`) |
| `INGATAN_RECORD_MISSES` | Menimpa `[stats].record_misses` (`1`/`0`) |
| `INGATAN_INJECT_RECALL` | Menimpa `[hooks].inject_recall` (`1`/`0`) |
| `INGATAN_HOOK_DIRECTIVES` | Menimpa `[hooks].directives` (`1`/`0`; bawaan nyala): prompt yang berupa instruksi ingatan eksplisit ("ingat bahwa ...", "mulai sekarang ...", "remember: ...") disimpan hook sebagai fakta business, atau usulan bila `require_approval` aktif, dan bisa dibatalkan dengan `ingatan undo` |
| `INGATAN_SUBAGENT_BRIEF`, `INGATAN_FAILURE_RECALL` | Menimpa `[hooks].subagent_brief` dan `[hooks].failure_recall` (`1`/`0`; bawaan nyala) |
| `INGATAN_FILE_RECALL`, `INGATAN_USAGE_REMINDER` | Menimpa `[hooks].file_recall` dan `[hooks].usage_reminder` (`1`/`0`; bawaan mati) |
| `INGATAN_EMBED_PROVIDER` | Menimpa `[embeddings].provider` (`none`, `local`, `static`, `ollama`, `openai`, `gemini`; bawaan `none`) |
| `INGATAN_STATIC_TABLE` | Path absolut tabel vektor statis `ISTV` v1 (hanya config home/env; `STATIC_PROFILE` belum terkalibrasi) |
| `INGATAN_RERANKER`, `INGATAN_RERANKER_MODEL`, `INGATAN_RERANKER_MODEL_DIR`, `INGATAN_RERANKER_MULTILINGUAL`, `INGATAN_RERANKER_TIMEOUT_MS` | Pengaturan cross-encoder reranker opsional (hanya config home/env; bawaan mati, gagal-terbuka) |
| `INGATAN_EMBED_MODEL` | Menimpa `[embeddings].model` |
| `INGATAN_EMBED_THREADS` | Menimpa jumlah thread ONNX `[embeddings].threads` (bawaan: `2`) |
| `INGATAN_EMBED_IDLE_UNLOAD` | Menimpa detik *idle auto-unload* model lokal (bawaan: `300`, `0` = nonaktif) |
| `INGATAN_MODEL_DIR` | Folder berkas model lokal. Bawaan: `<INGATAN_HOME>/models` |
| `INGATAN_EMBED_DEFER`, `INGATAN_EMBED_SHARED` | Menimpa `[embeddings].defer` dan `[embeddings].shared` (`1`/`0`) |
| `INGATAN_LLM_PROVIDER`, `INGATAN_LLM_MODEL`, `INGATAN_LLM_API_BASE`, `INGATAN_LLM_API_KEY_ENV` | Menimpa `[llm]` untuk `ingatan extract` (bawaan `none`: tidak ada yang dikirim ke model) |
| `INGATAN_BIN` | Path lengkap perintah `ingatan`, untuk pemanggil yang harus menyalakan proses model bersama tetapi tidak menemukannya di `PATH` (misalnya plugin Hermes di gateway systemd) |

<a id="id-tool"></a>

### Tool MCP (8 bawaan + 3 opsional)

| Tool | Fungsi |
|---|---|
| `brief()` | Ringkasan awal sesi dalam anggaran token (bawaan 1.000): fakta "check first", lalu fakta global, bisnis, dan agen, jumlah proposal yang menunggu, paling banyak tiga episode untuk dicerna, serta tawaran konsolidasi bila `[consolidate] enabled = true` dan sudah waktunya. |
| `recall(query, ...)` | Fakta valid yang cocok (leksikal + tanggal + alias + semantik opsional), mendukung `max_tokens` (degradasi mulus), `skip_served` (fakta yang sudah tampil di sesi diringkas sebagai id; lewat HTTP hanya untuk permintaan yang membawa header `X-Ingatan-Session` atau `mcp-session-id`), `between` (`[from, to]`), `as_of` (time-travel), `category`, `include_related` (sampai dua tautan jauhnya), `include_closed`, dan `compact` (bawaan `notes=0`). Fakta lama yang sudah diganti (`supersede`) dan cocok dengan kueri diganti di urutannya oleh versi terbarunya yang masih berlaku dan terlihat oleh pemanggil, dengan catatan `(current version of f_...)`; tanpa versi baru yang valid, ia tidak tampil. Kutipan dokumen dari satu berkas yang berurutan mencetak path-nya sekali. |
| `remember(text, ...)` | Menyimpan fakta (`keywords` opsional, `category`, `pinned` dibatasi `[brief].max_pinned`, `related_to`, `part_of`, `derived_from`, `slot`). Teks yang sama persis hanya menyegarkan fakta yang sudah ada (`dedup=true`); teks yang sekadar mirip selalu disimpan. Mengembalikan fakta serupa yang berpotensi konflik atau pemegang `slot` yang sama. |
| `supersede(old, new)` | Menutup fakta lama dan menautkannya ke yang baru (langsung berlaku secara bawaan, atau jadi proposal jika `require_approval = true`). |
| `confirm(id, reason)` | Menyatakan fakta yang diragukan masih benar dan memajukan tanggal tinjaunya. Alasan wajib dan dicatat. |
| `retract(id, reason)` | Menarik fakta yang ternyata tidak pernah benar. Fakta ditutup dan disimpan sebagai *tombstone*, jadi `remember` berikutnya untuk pernyataan yang sama persis ditolak, disertai kapan dan kenapa ditarik. Hanya user yang bisa mengembalikannya (`ingatan undo`). Alasan wajib; aturan siapa yang boleh sama dengan `supersede`. |
| `forget(id)` | Menghapus isi fakta untuk selamanya. Agen hanya boleh menghapus tier `agent`; `business`/`global` lewat CLI. |
| `history(id atau entitas)` | Riwayat perubahan sebuah fakta, proposal, atau entitas. |
| `rate(id, outcome, reason="")` *(opsional)* | Didaftarkan saat `[feedback] enabled = true`. Menilai fakta sebagai `helpful` atau `misleading` (tercatat di log dan bisa di-undo). |
| `consolidate()` *(opsional)* | Didaftarkan saat `[consolidate] enabled = true`. Membuka pass konsolidasi dan mengembalikan daftar kerja terukur (konflik, `check first`, duplikat/slot, koreksi, kelompok fakta terkait). |
| `consolidate_done(pass_id)` *(opsional)* | Didaftarkan saat `[consolidate] enabled = true`. Menutup pass konsolidasi yang terbuka. |

**Konsolidasi berkala ("dreaming", opsional):** saat `[consolidate] enabled = true`, `brief()` menawarkan konsolidasi ketika ambang `min_new_facts` dan `min_hours` tercapai. Agen memanggil `consolidate()` untuk membuka pass dan meninjau daftar kerja yang ketat mengikuti visibilitas tier/agen; pass terbuka dihitung satu jam; selama itu `remember` tanpa `derived_from` ditolak dengan pesan yang menyebut id pass (`remember(episode=...)` boleh). Setelah `consolidate_done(pass_id)`, seluruh mutasi dalam pass itu bisa ditinjau (`ingatan log --pass N`) atau dibatalkan sekaligus (`ingatan undo --pass N`; entri pass hanya milik bisnis itu, tidak menyentuh entri bisnis lain di `global.db`, dan pembatalan bisa dilanjutkan; entri yang tidak bisa dibatalkan, seperti proposal, dilaporkan). Menyelesaikan pass memajukan kursor sehingga tawaran tidak berulang tanpa fakta baru; kelompok yang terpotong anggaran dibawa ke pass berikutnya. Tabel `passes` hanya menyimpan hash, id fakta, jumlah, dan nomor urut, tanpa nama entitas atau slot.

<a id="id-tier"></a>

### Tier, write-then-undo, dan antrean proposal (opsional)

| Tier | Arti | Cara tertulis (bawaan) | Jika `require_approval = true` |
|---|---|---|---|
| `agent` | Pribadi untuk satu agen di satu bisnis | Langsung tersimpan | Langsung tersimpan |
| `business` | Dibagi ke semua agen di satu bisnis | Langsung tersimpan (bisa di-`undo`) | Menjadi proposal |
| `global` | Tentang kamu, terlihat di semua bisnis | Langsung tersimpan (bisa di-`undo`) | Menjadi proposal |

Secara bawaan, Ingatan memakai pola **write-then-undo**: fakta langsung tersimpan agar alur kerja tidak tersendat, dan setiap perubahan tercatat di log append-only sehingga bisa dilihat (`ingatan diff`) atau dibatalkan (`ingatan undo`). Jika kamu ingin persetujuan manual di CLI, aktifkan `require_approval = true` di `.ingatan.toml` / `~/.ingatan/config.toml` atau `INGATAN_REQUIRE_APPROVAL=1` (`.ingatan.toml` proyek bisa menyalakannya, tetapi tidak bisa mematikannya bila `~/.ingatan/config.toml` menyalakannya):

```bash
ingatan proposals list --business tokoku
ingatan proposals approve p_0123456789ab --business tokoku
ingatan proposals approve --all --business tokoku
ingatan proposals reject p_0123456789ab --business tokoku
```

<a id="id-status-fakta"></a>

### Status fakta

- **check first**: fakta `volatile` yang sudah lewat tanggal tinjaunya, fakta yang menyebut berkas proyek yang sudah dihapus atau tidak lagi memuat nama dan nilai di fakta itu (alasannya ikut ditampilkan; berkas yang sekadar berubah tidak menandai apa pun), fakta yang sedang ditunggu proposal penggantinya, fakta turunan (`derived_from`) yang salah satu sumbernya diganti/ditarik/dilupakan (`sources_changed_at`), atau fakta dengan skor umpan balik `<= -1,5` (dua rating `misleading` yang diberikan berdekatan menandai fakta sekitar 12 hari sampai meluruh; satu rating tidak pernah). Brief menaruhnya di bagian tersendiri dan meminta agen tidak bertindak sebelum memeriksa. `confirm` atau `supersede` menghapus tanda ini.
- **possible conflict**: saat `remember` menemukan fakta serupa — atau fakta aktif lain di tier yang sama dengan kunci `slot` yang sama (`same slot`, tanpa menutup otomatis) — pasangan itu dicatat sebagai konflik terbuka. Kedua fakta membawa tanda ini sampai agen menyelesaikannya dengan `supersede`, atau dengan `confirm` yang menyebut id fakta satunya di alasan (atau lewat `ingatan conflicts review` / `ingatan conflicts prune` di CLI). `ingatan slots` mendaftar `slot` yang memiliki lebih dari satu fakta aktif. Pencocokan memadukan aturan leksikal (dengan pelindung ID sumber eksternal dan snapshot berkala beda tanggal) dan kemiripan semantik opsional, namun tetap bisa menandai pasangan yang sebenarnya sejalan. Fakta tanpa `entities` juga diperiksa: kalimat yang hampir sama dengan angka yang berubah ditandai, sedangkan dua subjek pada kalimat yang sama ("paket A" dan "paket B") dan dua pernyataan tanpa angka tidak. Teks yang sama yang disimpan lagi dengan daftar `entities` lain tetap fakta terpisah, tetapi keduanya ditandai.

`ingatan conflicts` melaporkan dari log audit berapa kandidat konflik yang diselesaikan.

<a id="id-forget"></a>

### Forget dan batasannya

`forget` menghapus baris fakta, entri indeks pencarian, pasangan konfliknya, salinan di proposal, episode asalnya, dan isi semua entri log sebelumnya tentang fakta itu. Satu entri log tanpa isi tetap ada, supaya jejak audit menunjukkan bahwa sebuah forget pernah terjadi. Proposal lain yang berisi teks yang sama ikut dikosongkan: pada forget olehmu semua proposal itu (termasuk yang ditolak), pada forget oleh agen hanya proposalnya sendiri.

<details>
<summary><strong>Batasan yang perlu kamu tahu</strong></summary>

- **Cadangan dan salinan lama tidak tersentuh.** Backup, folder sinkronisasi, atau snapshot disk yang dibuat sebelum forget masih memuat fakta itu.
- **Catatan WAL.** Pembersihan butuh database bebas sesaat. Kalau proses Ingatan lain sedang menyibukkannya, `forget` tetap menghapus fakta, lalu dalam beberapa detik melaporkan bahwa pembersihan byte tertunda. Pembersihan itu diselesaikan otomatis oleh `forget` berikutnya, server berikutnya yang dimulai, atau perintah `ingatan` berikutnya.
- Tidak ada janji tentang cara perangkat penyimpanan atau sistem berkas menangani blok yang dibebaskan.
- Forget tidak bisa dibatalkan. Fakta yang ditutup demi fakta yang dilupakan tetap tertutup.
- Agen hanya bisa melupakan fakta tier agen miliknya sendiri. Fakta bisnis atau global butuh kamu: `ingatan forget <fact_id>`.

</details>

<a id="id-cli"></a>

### CLI

Perintah bertindak sebagai kamu untuk bisnis dan agen yang dikonfigurasi. Gunakan `--business NAMA` (`-b`) di perintah mana pun tanpa perlu `cd` ke folder proyek, atau simpan default bersama (`default_agent`, `require_approval`, `[brief].token_budget`) di `~/.ingatan/config.toml`. Entri pribadi agen lain tetap tersembunyi; gunakan `--agent NAMA` untuk membukanya.

| Perintah | Fungsi |
|---|---|
| `ingatan` / `ingatan serve [--read-only]` | Menjalankan server MCP lewat stdio (mode multi-bisnis via `INGATAN_BUSINESSES`; `--read-only` hanya melayani `brief`, `recall`, `history` dengan `PRAGMA query_only`) |
| `ingatan serve --http [--host H] [--port P] [--forwarded-allow-ips IPS] [--read-only]` | Menjalankan server MCP lewat HTTP (bearer token) |
| `ingatan setup [--business B] [--agent A] [--semantic\|--no-semantic] [--client ...] [--scope project\|user] [--all] [--write-gemini-md] [--yes]` | Penyiapan terpandu atau otomatis (`--all` menyambungkan semua harness yang terdeteksi di mesin) |
| `ingatan integrations status` | Memeriksa status konfigurasi MCP, hook/plugin, dan skill lintas harness AI yang terdeteksi |
| `ingatan hook [--harness claude-code\|antigravity\|codex] [--agent NAMA]` | Menjalankan adapter lifecycle hook normalisasi (prompt, brief, atau capture pasca-jawaban) |
| `ingatan episode capture --stdin-json [--quiet-unscoped] [--json]` | Menangkap satu giliran percakapan (`user` + `assistant`) lewat kontrak CLI JSON |
| `ingatan token add --business B --agent A [--label L] [--read-only]`, `list`, `revoke <id>` | Mengelola token mode HTTP (`--read-only` membatasi token ke `brief`, `recall`, `history`) |
| `ingatan init [--business NAMA \| -b NAMA] [--agent NAMA]` | Membuat `.ingatan.toml` dan database |
| `ingatan doctor [--deep] [--business NAMA]` | Memeriksa Python, fitur SQLite, konfigurasi, embedding, kesehatan hook capture, database (`quick_check`, gagal bila rusak), dan folder data (`--deep` menambah `integrity_check`, pemeriksaan FTS5, dan pemeriksaan higienitas memori secara baca-saja) |
| `ingatan gc [--dry-run\|--no-dry-run] [--yes] [--business NAMA]` | Membersihkan `edges`/`conflicts` yatim yang menggantung (lihat `doctor --deep`); `--dry-run` bawaan tidak menghapus apa pun |
| `ingatan recall QUERY [--explain] [--json] [--no-related] [--max-tokens N] [--between FROM..TO] [--business NAMA]` | Pencarian diagnostik lewat CLI (dengan rincian skor per sinyal lewat `--explain`, batas `--max-tokens`, filter tanggal `--between`, dan keluaran `--json`; bawaan `--no-touch`) |
| `ingatan remember TEKS [-k KATA_KUNCI] [-e ENTITAS] [--tier T] [--kind K] [--category C] [--pin] [--review-after TANGGAL] [--valid-until TANGGAL] [--related-to ID] [--part-of ID] [--derived-from ID] [--slot KUNCI] [--business NAMA]` | Menyimpan fakta sebagai user (bawaan tier business; langsung ditulis meski mode persetujuan aktif, tercatat dan bisa di-undo) |
| `ingatan supersede <lama> <baru>`, `ingatan confirm <id> [--reason TEKS]` | Mengganti fakta usang, atau menegaskan fakta masih berlaku, sebagai user |
| `ingatan slots [--business NAMA]` | Mendaftar kunci `slot` yang sedang dipegang lebih dari satu fakta aktif |
| `ingatan rate <fact_id> <helpful\|misleading> [--reason TEKS] [--session ID] [--business NAMA]` | Menilai fakta sebagai `helpful` atau `misleading` (tercatat di log dan bisa di-undo) |
| `ingatan consolidate [--start] [--llm] [--status] [--done PASS_ID] [--budget N] [--business NAMA]` | Tanpa opsi: pratinjau daftar kerja (hanya baca, tidak membuka pass). `--start` membuka pass; `--status` memeriksa; `--done` menutup; `--llm` menjalankan satu pass lewat `[llm]` sebagai proposal (pass dibiarkan terbengkalai bila model gagal) |
| `ingatan brief [--budget N] [--business NAMA]` | Mencetak brief yang diterima agen di awal sesi (tanpa menawarkan episode), beserta ukurannya dalam token |
| `ingatan status [--json] [--usage] [--business NAMA]` | Menghitung fakta terbuka, tertutup, dan ditarik, fakta yang lewat tanggal tinjau, konflik terbuka, proposal tertunda, giliran yang menunggu, dan catatan (`--usage` menambah rincian pemakaian hot/warm/cold) |
| `ingatan review [--list] [--limit N] [--cold] [--business NAMA]` | Menelusuri fakta yang lewat tanggal tinjau (atau `--cold` untuk fakta yang belum dipanggil dan berumur lebih dari 60 hari, atau yang terakhir dipanggil lebih dari 60 hari lalu): konfirmasi, perbarui (ketik teks baru), tarik, atau lewati. Tanpa terminal hanya menampilkan daftarnya |
| `ingatan gaps [--clear] [--limit N] [--business NAMA]` | Melihat atau mengosongkan query recall tanpa hasil yang dicatat saat `[stats] record_misses = true` |
| `ingatan lessons [--half-life-days D] [--min-corroboration N] [--max-dead-ends N] [--format markdown\|json] [--business NAMA]` | Laporan baca-saja (*Preferred*, *Tentative*, *Contested*, *Known dead ends* dari `recall_misses` lintas-agen dalam satu bisnis, *Corrections*) tanpa menulis ke DB |
| `ingatan backup [FOLDER] [--all] [--business NAMA]` | Salinan konsisten database (serta `tokens.json`, `config.toml`) lewat online backup SQLite, aman meski server berjalan. Folder bawaan: `backups/<waktu>` di folder data. Database yang rusak tetap disalin, ditandai, dan perintah berakhir dengan kode bukan nol |
| `ingatan restore FOLDER [--with-config] [--yes]` | Mengembalikan cadangan setelah cek integritas (cadangan dari skema yang lebih baru ditolak); berkas yang diganti disimpan dulu di `backups/pre-restore-<waktu>` bersama manifesnya, juga database yang rusak (salinan mentah). Hentikan semua server dulu |
| `ingatan repair [--apply]` | Memperbaiki database yang rusak. Tanpa `--apply` hanya melaporkan. Indeks yang rusak dibangun ulang di tempat; selain itu baris yang masih terbaca disalin ke berkas baru, dan fakta yang hilang dari tabel dipulihkan dari log audit bila bisa. Berkas lama disimpan di `backups/pre-repair-<waktu>`. Kode keluar: `0` utuh, `3` ada baris yang hilang atau tak bisa dihitung, `1` gagal. Hentikan semua server dulu |
| `ingatan hooks install [--user] [--yes]`, `hooks status` | Memasang tiga hook Claude Code ke `.claude/settings.json` (atau `~/.claude/settings.json`) atau memeriksa status pemasangan dan backlog capture |
| `ingatan log [--limit N] [--fact ID] [--pass N] [--business NAMA] [--agent NAMA]` | Daftar entri log, terbaru dulu (`--pass N` menyaring satu pass konsolidasi) |
| `ingatan diff <log_id> [--business NAMA]` | Sebelum dan sesudah satu entri log |
| `ingatan undo <log_id \| --pass N> [--business NAMA]` | Membatalkan satu entri log (create, supersede, confirm, approve, rate, link, unlink, pin) atau seluruh pass konsolidasi (`--pass N`), bukan forget |
| `ingatan proposals list`, `approve <id...> \| --all`, `reject <id...> \| --all` | Meninjau, menyetujui, atau menolak proposal (satuan atau massal) |
| `ingatan proposals purge <id...> \| --all [--yes]` | Menghapus permanen teks proposal yang ditolak, termasuk salinannya di log |
| `ingatan forget <fact_id \| n_id \| e_id> [--cascade] [--yes] [--business NAMA]` | Melupakan fakta dari tier mana pun (`--cascade` ikut melupakan turunan `derived_from` langsung), satu catatan hasil ingest (`n_<id>`, terlihat di `ingatan log`; berkas di disk tidak disentuh), atau satu episode yang ditangkap (`e_<id>`) |
| `ingatan forget <fact_id> --also-episode-in BISNIS` | Untuk fakta global dari bisnis lain: sekalian menghapus episode asalnya dan giliran lain di bisnis itu yang mengutip fakta tersebut |
| `ingatan retract <fact_id> --reason TEKS [--yes] [--agent NAMA] [--business NAMA]` | Menarik fakta dari tier mana pun sebagai user, tanpa antrean persetujuan |
| `ingatan ingest <path>... \| --connector <github\|notion\|drive> \| --claude-memory [--prune] [--business NAMA]` | Membaca berkas Markdown menjadi catatan yang bisa dicari (atau `--connector` untuk preset folder lokal `github`/`notion`/`drive`, atau `--claude-memory` untuk mengimpor memori proyek Claude Code di `~/.claude/projects/<encoded-cwd>/memory`, batas 64 KiB/berkas). Satu run menulis paling banyak 1.000 berkas yang berubah; jalankan lagi untuk melanjutkan. `--prune` melupakan catatan dari berkas yang sudah dihapus atau berganti nama |
| `ingatan sleep [--once] [--quiet] [--business NAMA]` | Menjalankan satu siklus konsolidasi/peluruhan kepercayaan secara luring (PID-leased, audit-logged, dapat di-`undo`) |
| `ingatan studio [--port P] [--host H] [--allow-non-loopback] [--business NAMA]` | Membuka antarmuka web lokal baca-saja tanpa JavaScript untuk menelusuri fakta, konflik, `check first`, dan catatan |
| `ingatan extract [--limit N] [--dry-run] [--documents] [--retry-failed] [--business NAMA] [--agent NAMA]` | Opsional: model yang kamu atur di `[llm]` membaca episode yang tertunda (atau, dengan `--documents`, catatan hasil ingest yang belum dibaca) dan mengusulkan fakta. Semuanya masuk antrean proposal dengan tanda `extracted by`; tidak ada yang menjadi fakta sebelum kamu setujui. Teks yang tiga kali gagal dibaca model dilewati sampai kamu memakai `--retry-failed`, dan usulan yang sudah kamu tolak tidak diusulkan lagi |
| `ingatan export PATH\|- [--tier T] [--category C] [--entity E] [--include-retracted\|--no-include-retracted] [--include-closed] [--format jsonl\|json] [--aliases] [--force] [--business NAMA]` | Mengekspor snapshot portabel fakta yang terlihat oleh pemanggil (tersaring per tier/kategori/entitas; menjaga *tombstone* pencabutan secara bawaan; `-` menulis ke stdout; berkas yang sudah ada hanya diganti dengan `--force`) |
| `ingatan import <file.jsonl\|json> [--dry-run] [--import-retracted] [--business NAMA] [--scan-conflicts]` | Impor massal fakta dengan tanggal asli (mendukung `--dry-run`). Semua rekaman diperiksa sebelum ada yang ditulis, dan rekaman yang sudah diimpor dilewati; bawaan melewati rekaman retracted/closed, atau pakai `--import-retracted` untuk memulihkan *tombstone* pencabutan hasil ekspor. Juga membaca berkas server memori knowledge-graph MCP dan daftar memori mem0 |
| `ingatan move <fact_id> --to <business> [--business NAMA]` | Memindahkan fakta aktif antar database bisnis; bisnis tujuan harus sudah punya database, dan fakta di sumber tidak dilupakan bila tujuan tidak menyimpan apa pun |
| `ingatan conflicts`, `conflicts list`, `conflicts scan [--dry-run]`, `conflicts prune [--dry-run]` | Laporan audit konflik, daftar konflik terbuka, pindai ulang fakta, dan bersihkan false positive lama tanpa menautkan |
| `ingatan conflicts review [--apply keep_both\|keep_newer\|keep_older\|dismiss --all]` | Menyelesaikan pasangan konflik terbuka satu per satu tanpa mengetik id: simpan keduanya (ditautkan), abaikan/dismiss tanpa menautkan, yang baru atau yang lama menggantikan yang lain, lupakan salah satu, atau lewati. Semuanya tercatat dan bisa di-undo, kecuali lupa |
| `ingatan reindex [--force] [--business NAMA]` | Menghitung/memperbarui vektor embedding untuk fakta & catatan yang sudah ada; fakta yang menunggu di antrean embedding diisi lebih dulu |
| `ingatan embeddings enable [--model NAMA] [--global] [--no-reindex]` | Menyalakan pencarian semantik dalam satu langkah: unduh model bila belum ada, tulis `provider = "local"`, embed fakta yang sudah ada |
| `ingatan embeddings serve [--idle-seconds N]`, `embeddings stop` | Menjalankan atau menghentikan proses model bersama (`[embeddings] shared`); server menyalakannya sendiri saat dibutuhkan |
| `ingatan embeddings pull [--model NAMA]` | Hanya mengunduh dan memverifikasi model embedding lokal. Pengunduhan hanya terjadi lewat perintah ini, `embeddings enable`, dan `setup` |
| `ingatan alias add <term> <canonical>`, `list`, `remove <term>` | Mengelola kamus alias per proyek untuk ekspansi query dua arah |
| `ingatan link <src> <dst> [--relation related_to\|part_of]`, `unlink` | Menautkan fakta yang saling melengkapi (juga menyelesaikan konflik terbuka di antara keduanya) |
| `ingatan pin <fact_id>`, `unpin <fact_id>` | Menyematkan fakta agar diprioritaskan di `brief` dan `recall` |
| `ingatan hook <event>` | Titik masuk hook Claude Code (`session-start`, `user-prompt`, `stop`, atau nama event Claude Code sendiri); selalu keluar dengan kode 0 |

**Optimasi performa (Gelombang 1–3, diukur di Linux x86-64, Python 3.13.5, SQLite 3.46.1 vs `v0.5.0`):** *cold start* `import ingatan.cli` `223,8 → 20,7 ms` (**10,81x**) dan `hook` `369,8 → 166,8 ms` (**2,22x**) lewat lazy loading & jalur cepat; `scripts/bench_scale.py` FTS5-saja (`remember` / `recall` median) turun di 1.300 fakta (`14,6 → 12,3` / `14,0 → 10,7 ms`), 4.300 fakta (`41,7 → 31,8` / `27,9 → 17,8 ms`), dan 16.300 fakta (`120,7 → 98,2` / `68,4 → 41,4 ms`); `_open_conflict_ids` **17,7x**, `_has_superseded` **159x** (`0026_perf_indexes.sql`), cache matriks vektor **9,54x** (`5,61 → 0,59 ms`, 1.000×384d), dan kuantisasi 4-bit `rotsq` **5,73x / 5,86x** (384d / 768d mentah). Untuk model lokal opsional: 3 sesi `--shared` `728,7 → 336,1 MB` (**-392,6 MB**, **-53,9%**, **2,17x** lebih hemat), dan `--defer` (`237262f`) memangkas `remember` `23,3 → 10,8 ms` (800 fakta) serta `26,1 → 14,2 ms` (1.300 fakta). Semua fitur opsional baru mati secara bawaan; `[embeddings] provider = "static"`, `static_table`, dan `reranker*` hanya tepercaya dari `~/.ingatan/config.toml` atau variabel lingkungan, sedangkan `[recall] touch_throttle_seconds` hanya dari `~/.ingatan/config.toml`.

**Pengerasan setelah audit (2026-12-22, median lama → baru, dijalankan bergantian di VM Linux x86-64 yang sama saat ada beban lain):** proses hook `user-prompt` `250 → 164 ms`, `stop` `243 → 155 ms`, `post-tool-use` `246 → 164 ms`, `session-start` `297 → 258 ms` (300 fakta); `remember` di `scripts/bench_scale.py` sekitar `17 → 13 ms` (1.300 fakta) dan `53 → 35 ms` (4.300 fakta) karena pencarian teks persis kini memakai indeks `facts_text_key`; `brief` `16 → 9 ms` (300 fakta) dan `54 → 39 ms` (1.300 fakta); `recall` tidak berubah.

<a id="id-data"></a>

### Data dan privasi

- Folder data adalah `$INGATAN_HOME` bila diatur, selain itu `~/.ingatan/`. Tidak ada yang disimpan di folder proyek, jadi memori tidak bisa ikut ter-commit ke git.
- `<business>.db` menyimpan fakta bisnis dan agen, episode, catatan, dan konflik. `global.db` menyimpan fakta global. Keduanya berkas SQLite biasa.
- `capture-errors.log` di folder data mendapat satu baris saat hook atau plugin gagal. Hook tidak pernah menghentikan sesi agen.
- Penyamaran rahasia memakai pencocokan pola dan bisa meleset. Karakter kontrol (selain tab dan baris baru) dibuang dari teks fakta sebelum disamarkan, dan CLI menampilkan sisa karakter kontrol sebagai escape yang terlihat, sehingga teks tersimpan tidak bisa menyembunyikan isinya dari peninjau.
- Episode yang belum diolah dihapus 30 hari setelah ditangkap. Teks proposal yang ditolak tetap tersimpan sampai kamu menjalankan `ingatan proposals purge`.
- Server tidak melakukan panggilan jaringan, kecuali kamu memilih penyedia embedding jarak jauh (`ollama`, `openai`, `gemini`): saat itu teks fakta dan query dikirim ke endpoint tersebut. Model lokal hanya diunduh ketika kamu menjalankan `ingatan embeddings pull`, atau `ingatan embeddings enable` dan `ingatan setup` yang memanggilnya untukmu.
- `ingatan extract` bersifat opsional dan mati secara bawaan. Kalau kamu mengisi `[llm]`, teks episode (percakapan yang ditangkap, setelah disamarkan) dan paling banyak lima fakta terkait yang sudah tersimpan dikirim ke model yang kamu tunjuk: Ollama di mesinmu, atau endpoint di `~/.ingatan/config.toml` / env (`[llm]` di `.ingatan.toml` proyek hanya boleh `provider = "none"`; `api_base` dan `api_key_env` di sana diabaikan demi keamanan). Klien LLM dan penyedia embedding jarak jauh tidak mengikuti redirect, dan endpoint lokal (loopback/jaringan privat) dihubungi tanpa proxy dari environment. Dengan `--documents` yang dikirim adalah teks tiap bagian catatan hasil ingest beserta nama berkasnya (bukan path lengkapnya). Teks itu tidak dikirim ke penyedia embedding: fakta terkait dicari dengan kata saja. Server dan `remember` tidak pernah memanggil model itu.

<a id="id-angka"></a>

### Angka terukur

Sumber: [evals/reports/latest.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest.md) (dijalankan 2026-12-25, tanpa LLM, tanpa jaringan) dan [evals/reports/latest-semantic.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest-semantic.md) (dijalankan 2026-12-25, model lokal pada 110 skenario), [docs/RAM.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/RAM.md), dan [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md).

Eval terkini berisi 110 skenario dwibahasa Indonesia & Inggris (103 berbasis pola + 7 skenario insiden teranonimisasi). Satu di antaranya butuh model embedding dan dilewati pada run bawaan; dua skenario `paraphrase` ditandai *xfail* tanpa model embedding karena memang tidak berbagi kata atau akar kata; dengan model, satu dari keduanya ditemukan dan satu tidak (lihat di bawah). Angka ini adalah **baseline regresi**, dan kontribusi skenario insiden tambahan tetap sangat terbuka — lihat [CONTRIBUTING.md](https://github.com/araaking/ingatan0-mem/blob/main/CONTRIBUTING.md), [AGENTS.md](https://github.com/araaking/ingatan0-mem/blob/main/AGENTS.md), [docs/INVARIANTS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/INVARIANTS.md), dan [CHANGELOG.md](https://github.com/araaking/ingatan0-mem/blob/main/CHANGELOG.md).

| Metrik | Bawaan (FTS5 saja, 2026-12-25) | Dengan model lokal (2026-12-25) | Target tebakan awal |
|---|---|---|---|
| Skenario | 110: 107 lulus, 2 xfail, 1 dilewati | 110: 108 lulus, 2 xfail, 0 dilewati | tidak ada |
| recall@5 | 98,4% dari 124 pemeriksaan (100% di luar `paraphrase`) | 99,2% dari 126 pemeriksaan | di atas 80% |
| shown@5 (fakta itu juga terbaca di teks jawaban) | 98,4% dari 124 pemeriksaan | 99,2% dari 126 pemeriksaan | sama dengan recall@5 |
| hit@1 / MRR@10 | 92,7% / 0,861 dari 124 pemeriksaan | 95,2% / 0,871 dari 126 pemeriksaan | makin tinggi makin baik |
| Stale rate | 0,0% dari 157 pemeriksaan recall | 0,0% dari 159 pemeriksaan recall | di bawah 5% |
| Leak rate | 0,0% (0 dari 251 hasil) | 0,0% (0 dari 271 hasil) | 0 |
| Token per brief | rata-rata 88, maksimum 256 dari 26 brief | rata-rata 88, maksimum 256 dari 26 brief | sekitar 1.000 |
| Token per recall (seluruh teks jawaban) | rata-rata 107 dari 157 recall | rata-rata 115 dari 159 recall | dilaporkan |
| Waktu recall | p50 3,3 ms, p95 5,8 ms | p50 8,5 ms, p95 13,3 ms | dilaporkan (bergantung mesin) |

Pemeriksaan kode, dijalankan 2026-12-25 di Linux dengan Python 3.13 (perintahnya ada di [Pengembangan](#id-pengembangan)):

| Pemeriksaan | Hasil |
|---|---|
| Test (`pytest`) | 4.520 lulus, 5 dilewati (butuh model embedding lokal `INGATAN_TEST_MODEL_DIR`), 0 gagal |
| Lint dan format (`ruff check`, `ruff format --check`) | bersih (557 berkas terformat) |
| Type check (`pyright`) | 0 error, 0 peringatan |
| Eval (`python -m evals`, 2026-12-25) | 107 lulus, 2 xfail, 1 dilewati, 0 gagal dari 110 skenario; 0 percobaan jaringan |
| Eval dengan model lokal (`--embeddings local`, 2026-12-25) | 108 lulus, 2 xfail, 0 dilewati, 0 gagal dari 110 skenario; 0 percobaan jaringan |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-scenarios-dark.svg">
  <img src="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-scenarios-light.svg" width="720" alt="Grafik batang jumlah skenario eval per kategori: 110 skenario (107 lulus, 2 xfail paraphrase, 1 dilewati semantic).">
</picture>

<details>
<summary>Data grafik: skenario per kategori</summary>

| Kategori | Skenario | Pola | Insiden | Lulus | Xfail | Dilewati |
|---|---|---|---|---|---|---|
| conflict | 14 | 12 | 2 | 14 | 0 | 0 |
| inflection | 10 | 10 | 0 | 10 | 0 | 0 |
| brief | 10 | 8 | 2 | 10 | 0 | 0 |
| temporal | 7 | 7 | 0 | 7 | 0 | 0 |
| usage | 7 | 6 | 1 | 7 | 0 | 0 |
| graph | 6 | 6 | 0 | 6 | 0 | 0 |
| leak-agent | 6 | 6 | 0 | 6 | 0 | 0 |
| proposal | 5 | 5 | 0 | 5 | 0 | 0 |
| ranking | 5 | 5 | 0 | 5 | 0 | 0 |
| leak-business | 4 | 4 | 0 | 4 | 0 | 0 |
| literal | 4 | 4 | 0 | 4 | 0 | 0 |
| partial-word | 4 | 3 | 1 | 4 | 0 | 0 |
| stale | 4 | 4 | 0 | 4 | 0 | 0 |
| stale-files | 4 | 4 | 0 | 4 | 0 | 0 |
| supersede | 4 | 4 | 0 | 4 | 0 | 0 |
| forget | 3 | 3 | 0 | 3 | 0 | 0 |
| dedupe | 2 | 2 | 0 | 2 | 0 | 0 |
| multisession | 2 | 2 | 0 | 2 | 0 | 0 |
| noise | 2 | 1 | 1 | 2 | 0 | 0 |
| paraphrase | 2 | 2 | 0 | 0 | 2 | 0 |
| retract | 2 | 2 | 0 | 2 | 0 | 0 |
| accent | 1 | 1 | 0 | 1 | 0 | 0 |
| filter | 1 | 1 | 0 | 1 | 0 | 0 |
| semantic | 1 | 1 | 0 | 0 | 0 | 1 |
| **Total** | **110** | **103** | **7** | **107** | **2** | **1** |

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-briefs-dark.svg">
  <img src="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-briefs-light.svg" width="720" alt="Grafik batang ukuran tiap brief sebagai porsi dari anggaran tokennya. Empat brief dengan anggaran ketat memakai 85%, 80%, 67%, dan 65% anggarannya; 20 brief lainnya memakai kurang dari 16% dari anggaran 1.000 token. Tidak ada yang melebihi anggaran.">
</picture>

Angka tiap brief (token dan anggarannya) ada di tabel *Briefs measured* di [evals/reports/latest.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest.md). Kedua grafik digambar oleh `scripts/render_eval_charts.py` dari laporan itu; sebuah test gagal bila grafik tertinggal dari laporannya.

Ekstraksi fakta opsional (`ingatan extract`) diukur sekali (2026-12-22) dengan `claude-haiku-5-5` pada 47 kasus sintetis pendek, masing-masing tiga kali: dari 132 usulan, 94,7% benar, 3,0% salah detail, dan 2,3% karangan; tidak ada fakta wajib yang terlewat. Penilaian pertama atas jawaban yang sama memberi 86,4% benar sebelum daftar jawaban empat kasus dikoreksi. Model lokal **belum diukur**, dan kira-kira satu dari dua puluh usulan keliru, jadi periksa setiap usulan. Laporan: [evals/reports/latest-extraction.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest-extraction.md).

Pada run model 2026-12-25 (110 skenario), semua skenario lulus di kedua mode kecuali dua yang memang ditandai *xfail* khusus mode model. Pertama, di `graph-01-dua-lompatan` model E5 memberi fakta yang seharusnya ditemukan lewat tautan skor 0,84, di atas `recall_floor` 0,83, sehingga fakta itu muncul langsung. Kedua, `paraphrase-02-pengiriman-luar-kota`: pertanyaan dan fakta tidak berbagi satu kata pun, model memberi skor 0,815, di bawah `recall_floor` 0,83, jadi fakta itu tidak ditemukan; pasangan `paraphrase-01-jam-tutup-operasional` skornya 0,832, tepat di atas ambang, sehingga ditemukan. Jadi dengan model, satu dari dua skenario `paraphrase` ditemukan (batas model yang tercatat di [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md); ambangnya hanya diubah dengan angka kalibrasi). Jadi angka ini menjaga dari regresi, bukan mengukur seberapa banyak model menambah recall. Ukuran itu ada di [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md): dari 13 pertanyaan yang tidak berbagi satu kata pun dengan faktanya, model lokal menempatkan fakta yang benar di urutan pertama untuk 5.

Memori satu proses server stdio setelah 500 fakta: di satu laptop Windows 11 (Python 3.14.3, mcp 2.3.0): 79,5 MB tanpa model, 275,0 MB dengan model lokal bawaan termuat (puncak 324,1 MB); di satu container Linux x86-64 (Python 3.13.18, 2026-12-02): 75,7 MB tanpa model, 285,9 MB dengan model (puncak 319,8 MB); dan di VM Linux x86-64 (Python 3.13.5, 2026-12-17, tanpa model): 75,5 MB saat diam dan 80,3 MB termuat/puncak. Model dilepas setelah lima menit diam.

Kecepatan di `scripts/bench_scale.py` (korpus sintetis 60 kata, kasus terburuk): di VM Linux x86-64 yang sama (run bersih tanpa beban pesaing, 2026-12-17): 1.300 fakta (`remember` 16,0 ms, `recall` 15,9 ms), 4.300 fakta (`remember` 42,2 ms, `recall` 28,1 ms), dan 16.300 fakta (`remember` 119,7 ms, `recall` 68,9 ms); di laptop Windows 11 sebelumnya: `remember` ~5 / 15 / 40 ms dan `recall` ~5 / 10 / 40 ms (hasil terbaik dari beberapa run).

<a id="id-benchmark"></a>

### Benchmark publik

Dijalankan sendiri, satu kali per konfigurasi, pada LongMemEval-S (470 pertanyaan yang bisa dijawab) dan LoCoMo (1.536 pertanyaan yang bisa dijawab dan punya bukti): run indeks kata dan run model lokal LoCoMo (`locomo-{turn,session}-e5`) pada 2026-12-25 (`38753cc`, Linux, Python 3.13.5), QA `muse-ember-1.1` pada konteks v0.5 (`fc5fec8`) pada 2026-12-17 (Linux, Python 3.13.5), sedangkan `longmemeval-s-turn-e5` dan QA Claude pada 2026-12-06 (Windows 11, Python 3.14.3). Retrieval mengukur apakah sesi bukti masuk 5 teratas, tanpa LLM; tiap giliran percakapan disimpan sebagai satu fakta. "Dengan model" memakai model embedding lokal opsional.

| Dataset | Retrieval | recall_any@5 | recall_all@5 |
|---|---|---|---|
| LongMemEval-S | tanpa model (bawaan) | 0,972 | 0,847 |
| LongMemEval-S | dengan model | 0,981 | 0,874 |
| LoCoMo | tanpa model (bawaan) | 0,899 | 0,787 |
| LoCoMo | dengan model | 0,911 | 0,796 |

Tanya-jawab: model menjawab dari konteks hasil retrieval tanpa model (konteks v0.5 pada `fc5fec8` untuk `muse-ember-1.1`), lalu dinilai terhadap jawaban emas (`muse-ember-1.1` penjawab effort low / penilai effort medium; `claude-haiku-5-5` penjawab / `claude-sonnet-5-5` penilai, effort medium pada baseline 2026-12-06). Akurasi = jawaban benar dari semua pertanyaan yang bisa dijawab; "oracle" memberi penjawab yang sama teks sesi bukti yang sempurna, yaitu batas atasnya.

| Dataset | Satuan terbaik | Penjawab | Ingatan | Oracle |
|---|---|---|---|---|
| LoCoMo | sesi | `muse-ember-1.1` | 85,9% | 90,9% |
| LongMemEval-S | giliran | `muse-ember-1.1` | 81,3% | 95,5% |
| LoCoMo | sesi | `claude-haiku-5-5` | 81,2% | 88,1% |
| LongMemEval-S | giliran | `claude-haiku-5-5` | 78,5% | 94,9% |

Tanpa konteks apa pun, penjawab benar 0 dari 329 pertanyaan LoCoMo yang bisa dijawab. Pada konteks v0.5 (`fc5fec8`), `muse-ember-1.1` mencetak rekor baru di LongMemEval-S `multi-session` (59,5%, naik dari 57,0%) dan `single-session-preference` (76,7%, naik dari 73,3%), serta mencapai 1.668/1.986 keseluruhan (84,0%) dan 77,4% abstention (345/446) di LoCoMo. Pada satuan sesi, indeks kata bawaan mencapai `0,920 / 0,806` (`recall_any@5 / recall_all@5`) di LoCoMo (`~17,7 ms` p50) dan `0,972 / 0,851` di LongMemEval-S (2026-12-25); pada konteks v0.5 dengan anggaran konteks QA 24.000 karakter, cakupan bukti emas mencapai `98,7% / 89,1% / 94,7%` (`any / all / cov`, `+0,4%` pada `all` dan `+0,2%` pada `cov` vs v0.4.0) di LongMemEval-S giliran dan `74,9% -> 78,7%` (`+3,8%` pada `all`) di sesi. Batasnya: dijalankan sendiri, satu kali per konfigurasi; harness menyimpan giliran atau sesi mentah tanpa kata kunci dan entitas, jadi ini lantai tanpa kurasi; akurasi bergantung pada model penjawab, penilai, dan prompt penilai yang longgar; kunci jawaban LoCoMo punya kesalahan yang diketahui dan tidak dikoreksi. Semua tabel, per jenis pertanyaan, biaya, dan cara menghitung ulang ada di [benchmarks/RESULTS.md](https://github.com/araaking/ingatan0-mem/blob/main/benchmarks/RESULTS.md), termasuk angka yang dipublikasikan proyek lain sebagai orientasi saja (tidak kami jalankan ulang).

### Benchmark epistemik & tugas agen

Dua rangkaian evaluasi luring tanpa API key (dijalankan pada commit `30c4d53`, Linux Python 3.13.5, 2026-12-21):

- **`Ingatan-Epistemic-v1`** (`python -m benchmarks epistemic`, [`benchmarks/results/epistemic/ingatan-epistemic-v1.json`](https://github.com/araaking/ingatan0-mem/blob/main/benchmarks/results/epistemic/ingatan-epistemic-v1.json)): **60 / 60 lulus (100,0%)** di 6 sumbu (10 kasus per sumbu: 5 ID + 5 EN), **0,0000 leak rate**, **0 kebocoran byte `forget`**, dan **48,9% penghematan token L0 rata-rata**.

| Sumbu (`Ingatan-Epistemic-v1`) | Kasus | Lulus | Fokus verifikasi |
|---|---:|---:|---|
| `multi_hop_bridge` | 10 | 10 / 10 | Jembatan entitas 2-lompatan lintas sesi tanpa tumpang-tindih kata kunci di hop-2 |
| `multi_session_diversity` | 10 | 10 / 10 | Sesi banjir vs >= 2 sesi emas berbeda di top-5 lewat MMR |
| `epistemic_conflict_crt` | 10 | 10 / 10 | Peluruhan kepercayaan, konflik CRT, veto SKU/IDF, dan `undo` |
| `temporal_anchoring` | 10 | 10 / 10 | Tanggal relatif `event_dates`, urutan kronologis, `as_of` |
| `token_efficiency_disclosure` | 10 | 10 / 10 | Penghematan token L0 (`recall(details=False)`) rata-rata **48,9%** + dedup ledger |
| `privacy_forget_isolation` | 10 | 10 / 10 | 0,0% kebocoran lintas agen/bisnis + nol byte tersisa pasca-`forget` |

- **Action-Verified Agent Tasks v2** (`python -m evals.tasks`, [`evals/reports/latest-tasks.md`](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest-tasks.md)): **20 / 20 lulus (100,0%)** di 5 keluarga tugas (`recall_proxy`: 2, `rule_compliance`: 5, `epistemic_abstention`: 5, `rspm_error_avoidance`: 4, `token_budget_drilldown`: 4), **46,6% penghematan token L0** pada tugas drilldown.

<a id="id-status"></a>

### Status

Yang **belum** diverifikasi:

- Hook Claude Code: terverifikasi di sesi headless nyata (`claude -p`) pada Claude Code 2.1.330 di Windows 11, 2026-12-06: injeksi brief, penangkapan dengan prompt dan balasan yang benar, dan tawaran episode di sesi berikutnya. Masalah yang diketahui di 0.1.0 seperti yang dipublikasikan: hook Stop dipasang sebagai hook latar belakang, yang dimatikan Claude Code saat run headless berakhir, sehingga giliran itu tidak ditangkap. Sudah diperbaiki di 0.1.1. Tingkatkan ke 0.1.1 atau lebih baru dan jalankan `ingatan hooks install` lagi (dengan `--user` bila kamu memasangnya di sana), yang menghapus kunci lama; di 0.1.0 kamu bisa menghapus `"async": true` dari hook Stop di berkas pengaturanmu secara manual. Belum diuji: sesi interaktif, alur compact dan clear, sesi macOS dan Linux, dan server MCP yang dijalankan Claude Code di sesi yang sama. Sesi Claude Code yang nyata belum dijalankan ulang untuk kode saat ini; verifikasi di atas untuk 0.1.1.
- Plugin Hermes baru dijalankan oleh satu pengguna di Hermes v0.23.3; dua bug yang ia laporkan sudah diperbaiki (lihat [docs/setup-hermes.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-hermes.md)). Sisanya ditulis dari dokumentasi upstream dan plugin pihak ketiga, dan belum diverifikasi ujung-ke-ujung oleh pengelola.
- CI (test, lint, type check, eval, dan instalasi wheel di Windows, macOS, Linux) berjalan di GitHub; push terakhir ke `main` hijau. Proteksi branch bisa di-bypass saat push langsung ke `main`, jadi rapor CI bukan penahan otomatis.
- Mode HTTP di balik reverse proxy/balik jaringan privat (Tailscale, WireGuard) dan oleh klien nyata belum diverifikasi ujung-ke-ujung. `scripts/smoke_http.py` menjalankan 7 pemeriksaan (token, mode baca-saja, tool, ledger sesi) terhadap proses `ingatan serve --http` yang nyata di socket loopback.
- Panduan Codex ditulis mengikuti pola klien MCP umum; belum dijalankan terhadap Codex nyata.
- Penyebaran mandiri (`deploy/`, backup/restore) belum pernah dijalankan di VPS nyata.
- Set eval sudah memuat 7 skenario insiden nyata teranonimisasi (target awal sekitar sepuluh); skenario insiden tambahan masih sangat dibutuhkan — lihat [evals/scenarios/incidents/README.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/scenarios/incidents/README.md).
- Porsi kandidat konflik yang benar-benar diselesaikan agen belum diukur dari pemakaian nyata.
- RAM di VPS Linux sungguhan dan di macOS (yang sudah diukur: laptop Windows 11 dan satu container Linux).
- Ambang kemiripan model embedding opsional dikalibrasi pada 33 fakta sintetis di satu mesin x86-64. Model selain `multilingual-e5-small` belum diukur.
- Konkurensi diuji dengan beberapa proses lokal, belum di network drive atau folder sinkronisasi.

<a id="id-struktur"></a>

### Struktur proyek

```text
src/ingatan/
  db/            koneksi, WAL, migrasi bernomor, online backup
  redact/        penyamaran rahasia
  scope/         konfigurasi, tier, visibilitas
  tokens/        token bearer untuk mode HTTP
  audit/         log append-only, diff, undo
  search/        BM25, trigram, jembatan entitas, MMR, IDF vocab, tanggal, router, focus, maxsim, static_vec, rotsq, rerank, embedding int8 opsional
  facts/         remember, supersede, confirm, forget, history, lessons, feedback_signals
  proposals/     antrean proposal
  episodes/      tangkapan percakapan, tawaran digest, dan siklus sleep
  brief/         penyusun brief, berkas aturan, dan peringkat ACT-R opsional (actr.py)
  ingest/        ingest Markdown dan konektor folder lokal
  extract/       ekstraksi fakta opsional dari episode dan catatan
  mcp/           server MCP (schemas, formatters, stdio, dan HTTP di http.py)
  cli/           perintah untuk manusia (termasuk `ingatan studio`, `sleep`)
  integrations/  adaptor & hook untuk Antigravity, Claude Code, Codex, OpenCode, Pi Code, dan Hermes
evals/           harness, 110 skenario, dan 20 tugas agen terverifikasi (`evals.tasks`)
tests/           satu folder per modul
docs/            desain, PRD, peta jalan, kontrak, embedding, RAM, panduan setup
scripts/         pengukuran: RAM, kecepatan, kalibrasi embedding; grafik eval
```

<a id="id-pengembangan"></a>

### Pengembangan

Untuk mengerjakan kode Ingatan, pasang dari hasil clone secara editable, supaya `git pull` langsung terpakai setelah server MCP di-restart:

```bash
uv tool install --editable /path/to/ingatan
```

Pemeriksaan sebelum mengirim perubahan:

```bash
uv sync
uv run python -m pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python -m pyright
uv run python -m evals
uv run python scripts/render_eval_charts.py
```

Peta modul, aturan lapisan, cara menambah skenario eval, dan cara menambah migrasi ada di [CONTRIBUTING.md](https://github.com/araaking/ingatan0-mem/blob/main/CONTRIBUTING.md). Dokumen lain: [DESIGN](https://github.com/araaking/ingatan0-mem/blob/main/docs/DESIGN.md) (alasan), [PRD](https://github.com/araaking/ingatan0-mem/blob/main/docs/PRD.md) (persyaratan), [ARCHITECTURE](https://github.com/araaking/ingatan0-mem/blob/main/docs/ARCHITECTURE.md) (kontrak), [INVARIANTS](https://github.com/araaking/ingatan0-mem/blob/main/docs/INVARIANTS.md) (peta invarian ke tes), [HOOK_FINDINGS](https://github.com/araaking/ingatan0-mem/blob/main/docs/HOOK_FINDINGS.md), [evals/README](https://github.com/araaking/ingatan0-mem/blob/main/evals/README.md). Semua dokumen: [docs/README](https://github.com/araaking/ingatan0-mem/blob/main/docs/README.md); istilah: [GLOSSARY](https://github.com/araaking/ingatan0-mem/blob/main/docs/GLOSSARY.md).

<a id="id-peta-jalan"></a>

### Peta jalan

Setelah MVP, menurut [docs/DESIGN.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/DESIGN.md): pencarian vektor opsional (`ingatan[vector]`, versi pertama sudah ada, lihat [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md)), digest episode oleh LLM di sisi server (`ingatan[llm]`), mode HTTP untuk berbagi antar mesin (versi pertama sudah ada, lihat [docs/setup-http.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-http.md)), integrasi code graph, dan UI. Semuanya opsional; setiap fitur harus tetap berjalan tanpa API key. Rencana berikutnya, beserta alasan dan batasannya, ada di [docs/ROADMAP.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/ROADMAP.md).

<a id="id-masalah"></a>

### Masalah umum

| Gejala | Yang dicoba |
|---|---|
| `ingatan doctor` gagal di FTS5, trigram, atau secure-delete | Pakai build Python dengan SQLite 3.42 atau lebih baru. |
| Server berhenti dengan pesan konfigurasi | Jalankan `ingatan init`, atau atur `INGATAN_BUSINESS` dan `INGATAN_AGENT`. |
| Hook tidak menangkap apa pun | Lihat `capture-errors.log` di folder data. Hook sengaja diam saat gagal. |
| `ingatan doctor` atau agent melaporkan database rusak | Hentikan semua server, jalankan `ingatan repair` untuk melihat apa yang bisa diselamatkan, lalu `ingatan repair --apply`. Atau pulihkan dari cadangan: `ingatan restore FOLDER`. Kedua perintah menyimpan salinan mentah berkas yang rusak lebih dulu. |
| `forget` melaporkan pembersihan tertunda | Faktanya sudah terhapus. Tutup proses Ingatan lain, lalu jalankan `ingatan gc` untuk menyelesaikan pembersihan byte. |
| Perintah `ingatan` tidak ditemukan setelah `uv tool install` | Folder tool uv belum ada di `PATH`: jalankan `uv tool update-shell`, lalu buka terminal baru. |
| `ingatan doctor` gagal di embeddings | Ikuti perintah yang disebutkannya: `pip install numpy onnxruntime sentencepiece` di environment tempat Ingatan berjalan (untuk `uv tool`: pasang ulang dengan `--with numpy --with onnxruntime --with sentencepiece`), atau `ingatan embeddings pull`. Sampai itu beres, recall tetap berjalan dengan FTS5 saja. |
| Setelah upgrade, pencarian semantik tidak menemukan fakta lama | Vektor dari model lain diabaikan. Jalankan `ingatan reindex`. |

<a id="id-lisensi"></a>

### Lisensi dan kredit

Apache-2.0, lihat [LICENSE](https://github.com/araaking/ingatan0-mem/blob/main/LICENSE).

Pemetaan tangkap dan suntik ke hook tiap agen (hook Claude Code, antarmuka memory provider Hermes) disusun dengan claude-mem sebagai referensi, terutama plugin Hermes-nya. Terima kasih kepada para pembuatnya.

<div align="right"><a href="#ingatan">Kembali ke atas</a></div>

---

<a id="english"></a>

## English

**Contents:** [Overview](#en-overview) · [Key features](#en-features) · [Requirements](#en-requirements) · [Installation](#en-installation) · [Quick start](#en-quick-start) · [HTTP mode](#en-http) · [Configuration](#en-configuration) · [The eight tools](#en-tools) · [Tiers and the proposal queue](#en-tiers) · [Fact status](#en-fact-status) · [Forget and its limits](#en-forget) · [CLI](#en-cli) · [Data and privacy](#en-data) · [Measured numbers](#en-numbers) · [Status](#en-status) · [Project structure](#en-structure) · [Development](#en-development) · [Roadmap](#en-roadmap) · [Troubleshooting](#en-troubleshooting) · [License and credits](#en-license)

**Start in three commands:**

```bash
uv tool install ingatan
cd your-project
ingatan setup
```

`ingatan setup` asks for a business and an agent name, whether to use semantic search, and which client to connect, then runs the `doctor` checks.

<a id="en-overview"></a>

### Overview

Ingatan ("memory" in Indonesian) is a shared memory for AI agents. It runs as an MCP server over stdio and keeps everything in SQLite files on your own machine: one file per business, plus one file for facts about you.

It is built for people who use several agents (a general assistant, an SEO agent, a writer, coding agents) across several businesses, and are tired of explaining the same context again.

<a id="en-features"></a>

### Key features

| | What Ingatan does |
|---|---|
| **Facts carry a review date** | A `volatile` fact has a review date (30 days by default, settable per fact). Once it passes, the fact is shown under "check first" instead of as truth. Rules and preferences do not expire unless asked to, and `valid_until` gives a fact its last day. |
| **FTS5 search, optional local semantic search (no API key)** | Search runs on SQLite FTS5 (BM25 + trigram + Indonesian affixes + project aliases) fused through RRF, with no model at all. An offline embedding model (`multilingual-e5-small`, int8, on ONNX Runtime) is opt-in: `ingatan embeddings pull`, then `provider = "local"`. Ollama, OpenAI-compatible endpoints and Gemini work too. What it adds and what it costs is measured in [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md). |
| **Understands Indonesian affixes & aliases** | A lightweight affix stripper widens queries ("dikirim" -> "pengiriman"), paired with a project-scoped alias glossary (`ingatan alias add LP "landing page"`) for bidirectional expansion. |
| **Memory categories, pinning, links & time-travel** | Facts support categories (`fact`, `rule`, `procedure`, `preference`), `pinned`, exact-repeat detection, relation edges (`related_to`, `part_of`), and historical queries via `recall(..., as_of="YYYY-MM-DD")`. |
| **Scope fixed by the server** | The business and the agent come from a config file or environment variables at start-up (or an explicit `allowed_businesses` allowlist in multi-business mode). No cross-business search. |
| **Write-then-undo by default** | Shared writes apply immediately and stay undoable via `ingatan undo`; set `require_approval = true` for a manual CLI proposal queue. |
| **Auditable and reversible** | Every change goes to an append-only log. You can read it, diff it and undo it. |
| **Forget means gone** | `forget` removes a fact's content down to the bytes in the database file and its WAL file. |
| **Wrong values stay out** | `retract` withdraws a fact that was never true and keeps it as a tombstone: an agent that reads the same wrong source and tries to save it again is refused, with the reason. |
| **Secrets are redacted** | Text that looks like an API key, password or token is replaced with `[redacted]` before it is stored. |

The comparison with mem0, Hindsight, Graphiti and claude-mem is in [docs/DESIGN.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/DESIGN.md). It was made by reading their source; nothing was run.

<a id="en-requirements"></a>

### Requirements

- Python 3.10 or newer.
- SQLite 3.42 or newer with FTS5, the trigram tokenizer and FTS5 secure-delete. `ingatan doctor` checks all of it.
- [uv](https://docs.astral.sh/uv/) for installing and developing.
- No Docker, Postgres or other service.

<a id="en-installation"></a>

### Installation

Ingatan is on PyPI. One command installs the `ingatan` command in an environment of its own:

```bash
uv tool install ingatan
```

Without `uv`, `pipx install ingatan` or `pip install ingatan` works too. To install from a checkout (to work on Ingatan, for example), see [Development](#en-development).

> Semantic search is optional and off by default. To switch it on, install with the `vector` extra (`uv tool install "ingatan[vector]"`; from a checkout add `--with numpy --with onnxruntime --with sentencepiece`), then run `ingatan embeddings enable`. That one command downloads the model (123 MB, once), writes `provider = "local"` and embeds the facts you already have. The server itself never downloads anything. Details in [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md).

<a id="en-quick-start"></a>

### Quick start

```bash
cd your-project
ingatan setup --all   # one command to detect and connect every harness on this machine (or guided `ingatan setup`)
```

`setup` is safe to run twice, and every question has an option, so it runs without a terminal: `ingatan setup --business tokoku --agent claude-code --no-semantic --client claude-code --yes`, or `ingatan setup --all --yes` to wire Antigravity, Claude Code, Codex CLI, OpenCode, Pi Code, and Hermes Agent globally.

The guide for each agent (MCP server, skill, and capture hooks/plugins):

| Agent | Guide | Covers |
|---|---|---|
| Antigravity | [docs/setup-antigravity.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-antigravity.md) | Global MCP server, `SessionStart`/`PreInvocation`/`PostToolUse`/`Stop` plugin + incremental transcript reader, skill, and optional `GEMINI.md` block |
| Claude Code | [docs/setup-claude-code.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-claude-code.md) | The MCP server (project/user), plus hooks that inject the brief and capture turns |
| Codex CLI | [docs/setup-codex.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-codex.md) | MCP server in `~/.codex/config.toml`, `notify` / `Stop` capture hooks, and `developer_instructions` |
| OpenCode | [docs/setup-opencode.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-opencode.md) | MCP server and native TypeScript plugin (`~/.config/opencode/plugins/ingatan.ts`) |
| Pi Code | [docs/setup-pi.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-pi.md) | Native TypeScript extension + tools (`~/.pi/agent/extensions/ingatan.ts`) and skill |
| Hermes Agent | [docs/setup-hermes.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-hermes.md) | The MCP server, plus a memory-provider plugin (captures turns, injects the brief, prefetches per-turn recall, mirrors `MEMORY.md`/`USER.md` writes) |

For a new folder without a `.ingatan.toml`, run `ingatan init --business tokoku --agent assistant` followed by `ingatan doctor`.

Once connected, an agent uses the tools like this:

```python
remember(
    text="Harga kopi susu naik jadi Rp 18.000 mulai Senin.",
    keywords=["harga", "naik", "kopi", "menu"],  # synonyms and root words
    entities=["kopi susu"],
)
recall(query="harga kopi susu")
```

<a id="en-http"></a>

### HTTP mode (optional)

One Ingatan server on a machine you control (a VPS or a home server) can serve the same memory to every device. A client needs only a URL and a token; the `ingatan` package does not have to be installed there.

```bash
ingatan token add --business tokoku --agent claude-mac [--read-only]  # the token is shown once
ingatan serve --http [--read-only]                                    # 127.0.0.1:8765, path /mcp
```

Each token is tied to one business and one agent. Ingatan does not encrypt traffic itself: put a reverse proxy or a private network (Tailscale, WireGuard) in front. The hooks and the Hermes plugin do not work over HTTP yet. Full guide: [docs/setup-http.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-http.md).

<a id="en-configuration"></a>

### Configuration

`.ingatan.toml` is found in the current folder or the nearest parent:

```toml
business = "tokoku"
agent = "claude-code"

[brief]
token_budget = 1000
# max_pinned = 20           # pinned fact cap per tier (default: 20)
# episode_share = 0.2       # share of the budget facts may give up for one pending episode (0 to 0.5)
# actr_alpha = 0.0          # opt-in: ACT-R tail re-ranking when regular facts overflow the brief (0.0 to 10.0)

# [recall]
# token_budget = 2000       # default recall output token cap (optional)
# fusion = "rrf"            # opt-in: rrf (default) | interleave | magnitude
# lexical_prf = false       # opt-in: zero-LLM RM3-lite two-pass term expansion (default: off)
# touch_throttle_seconds = 0.0  # ONLY in ~/.ingatan/config.toml: debounce use_count writes (0.0 to 3600.0 s)

# [time]
# timezone = "Asia/Jakarta" # timezone of recall's date parser (default: machine local zone); without zone data (Windows) install the `tzdata` package or use a fixed offset such as `+07:00`

# [server]
# read_only = true          # force read-only mode (PRAGMA query_only, no write tools)

# [feedback]
# enabled = true            # enable the `rate` MCP tool & feedback ranking signal (default: off)

# [consolidate]
# enabled = true            # enable periodic consolidation ("dreaming") & `consolidate` tools (default: off)
# min_new_facts = 30        # minimum new facts before consolidation is offered
# min_hours = 24            # minimum hours since the last pass

# [stats]
# record_misses = true      # log zero-hit recall queries for `ingatan gaps` (default: off)

# In ~/.ingatan/config.toml (or env) only — never in a project .ingatan.toml:
# [hooks]
# inject_recall = true      # inject up to 3 recall hits per prompt in Claude Code (default: off)
# directives = false        # do not save "remember: ..." prompts as facts (default: on; a project .ingatan.toml may turn it off)
# subagent_brief = false    # do not give a new subagent the pinned rules (default: on)
# failure_recall = false    # do not look up related facts when one command keeps failing (default: on)
# file_recall = true        # show the facts that name the file about to be edited (default: off; run `ingatan hooks install` again)
# usage_reminder = true     # remind a session that has not used memory for long (default: off; same)

# Optional semantic search (off by default). See docs/EMBEDDINGS.md.
# [embeddings]
# provider = "local"         # none (default) | local; static | ollama | openai | gemini only in ~/.ingatan/config.toml
# model = "xenova/multilingual-e5-small"   # the default local model (int8, 123 MB download)
# threads = 2                # ONNX threads (affects speed only, not memory)
# idle_unload_seconds = 300  # drop the local model from memory after 5 idle minutes (0 = keep)
# defer = true               # remember saves at once; the server adds the vector and the meaning check afterwards
# shared = true              # one process holds the model for every session (127.0.0.1 only), not one copy each
# recall_floor = 0.83        # similarity cut-off; the defaults are calibrated per model family
# static_table = "/path/to/model.istv"     # ONLY in ~/.ingatan/config.toml / env (absolute); STATIC_PROFILE is uncalibrated
# reranker = "none"          # ONLY in ~/.ingatan/config.toml / env: none (default) | local (opt-in cross-encoder)
# reranker_model = "..."     # ONLY in ~/.ingatan/config.toml / env: subdir inside reranker_model_dir
# reranker_model_dir = "/path/to/rerankers" # ONLY in ~/.ingatan/config.toml / env (absolute)
# reranker_multilingual = false            # ONLY in ~/.ingatan/config.toml / env (skips non-Latin/ID queries when false)
# reranker_timeout_ms = 150  # ONLY in ~/.ingatan/config.toml / env (1..10000 ms, fail-open)

# Optional fact extraction (off by default), used by `ingatan extract` only:
# put [llm] in ~/.ingatan/config.toml, not here.
# [llm]
# provider = "ollama"       # none (default) | ollama | openai (any OpenAI-compatible endpoint)
# model = "..."             # required: Ingatan picks no model for you
# api_base = "http://localhost:11434"
```

A project `.ingatan.toml` can only **tighten** settings, because a cloned repository is not necessarily trusted. Settings that can send text off the machine or loosen a safeguard are read only from `<INGATAN_HOME>/config.toml` (default `~/.ingatan/config.toml`) and environment variables: a remote embedding provider (`ollama`, `openai`, `gemini`), `model_dir`, the `[llm]` provider, `api_base` and `api_key_env`, and `[hooks].inject_recall` (a project file may turn it off, never on). The project file may choose `provider = "none"` or `"local"`, may turn `require_approval` on but not off when the home config turned it on, and its `allowed_businesses` only narrows the home list. Anything set aside is reported on stderr, with where to put it instead.

The business or agent a project `.ingatan.toml` chooses is used only after it is confirmed once from a terminal: run `ingatan status` (or `ingatan init`) in that folder. Hooks and the stdio MCP server never confirm it themselves; they refuse an unconfirmed file with a message naming that command.

| Environment variable | Purpose |
|---|---|
| `INGATAN_BUSINESS` | Overrides `business` from the config file |
| `INGATAN_AGENT` | Overrides `agent` from the config file |
| `INGATAN_HOME` | Data folder. Default: `~/.ingatan/` |
| `INGATAN_READ_ONLY` | Overrides `[server].read_only` (`1`/`0`) |
| `INGATAN_REQUIRE_APPROVAL` | Overrides `require_approval` (`1`/`0`) |
| `INGATAN_TIMEZONE` | Overrides `[time].timezone` (for example `Asia/Jakarta`); a wrong value fails at startup with a clear error |
| `INGATAN_FEEDBACK_ENABLED` | Overrides `[feedback].enabled` (`1`/`0`) |
| `INGATAN_CONSOLIDATE_ENABLED` | Overrides `[consolidate].enabled` (`1`/`0`) |
| `INGATAN_RECORD_MISSES` | Overrides `[stats].record_misses` (`1`/`0`) |
| `INGATAN_INJECT_RECALL` | Overrides `[hooks].inject_recall` (`1`/`0`) |
| `INGATAN_HOOK_DIRECTIVES` | Overrides `[hooks].directives` (`1`/`0`; default on): a prompt that is an explicit memory instruction ("remember: ...", "from now on ...", "ingat bahwa ...") is saved by the hook as a business fact, or a proposal under `require_approval`, and can be undone with `ingatan undo` |
| `INGATAN_SUBAGENT_BRIEF`, `INGATAN_FAILURE_RECALL` | Override `[hooks].subagent_brief` and `[hooks].failure_recall` (`1`/`0`; default on) |
| `INGATAN_FILE_RECALL`, `INGATAN_USAGE_REMINDER` | Override `[hooks].file_recall` and `[hooks].usage_reminder` (`1`/`0`; default off) |
| `INGATAN_EMBED_PROVIDER` | Overrides `[embeddings].provider` (`none`, `local`, `static`, `ollama`, `openai`, `gemini`; default `none`) |
| `INGATAN_STATIC_TABLE` | Absolute path to an `ISTV` v1 static vector table (home/env only; `STATIC_PROFILE` is uncalibrated) |
| `INGATAN_RERANKER`, `INGATAN_RERANKER_MODEL`, `INGATAN_RERANKER_MODEL_DIR`, `INGATAN_RERANKER_MULTILINGUAL`, `INGATAN_RERANKER_TIMEOUT_MS` | Opt-in cross-encoder reranker settings (home/env only; default off, fail-open) |
| `INGATAN_EMBED_MODEL` | Overrides `[embeddings].model` |
| `INGATAN_EMBED_THREADS` | Overrides the ONNX thread count `[embeddings].threads` (default: `2`) |
| `INGATAN_EMBED_IDLE_UNLOAD` | Overrides local model idle auto-unload in seconds (default: `300`, `0` = keep) |
| `INGATAN_MODEL_DIR` | Folder of the local model files. Default: `<INGATAN_HOME>/models` |
| `INGATAN_EMBED_DEFER`, `INGATAN_EMBED_SHARED` | Override `[embeddings].defer` and `[embeddings].shared` (`1`/`0`) |
| `INGATAN_LLM_PROVIDER`, `INGATAN_LLM_MODEL`, `INGATAN_LLM_API_BASE`, `INGATAN_LLM_API_KEY_ENV` | Override `[llm]` for `ingatan extract` (default `none`: nothing is sent to a model) |
| `INGATAN_BIN` | Full path of the `ingatan` command, for a caller that must start the shared model process but cannot find it on `PATH` (the Hermes plugin in a systemd gateway, for example) |

<a id="en-tools"></a>

### MCP tools (8 default + 3 opt-in)

| Tool | What it does |
|---|---|
| `brief()` | Session-start summary within a token budget (default 1,000): "check first" facts, then global, business and agent facts, the number of proposals waiting, up to three captured episodes to digest, and a consolidation offer when `[consolidate] enabled = true` and a pass is due. |
| `recall(query, ...)` | Valid facts matching the query (lexical + dates + aliases + optional semantic), supporting `max_tokens` (smooth degradation), `skip_served` (facts already shown in the session summarized by id; over HTTP only for requests that carry an `X-Ingatan-Session` or `mcp-session-id` header), `between` (`[from, to]`), `as_of` (time-travel), `category`, `include_related` (up to two links away), `include_closed`, and `compact` (defaults `notes=0`). A superseded fact that matches the query is replaced, at its rank, by the live end of its `supersede` chain (when that fact is valid and visible to the caller), marked `(current version of f_...)`; without a valid successor it is not shown. Consecutive document excerpts from one file print their path once. |
| `remember(text, ...)` | Saves a fact (`keywords` optional, `category`, `pinned` capped by `[brief].max_pinned`, `related_to`, `part_of`, `derived_from`, `slot`). An exact repeat of a stored text only refreshes that fact (`dedup=true`); a text that is merely similar is always saved. Returns similar existing facts or holders of the same `slot`. |
| `supersede(old, new)` | Closes the old fact and links it to the new one (applied immediately by default, or queued as a proposal when `require_approval = true`). |
| `confirm(id, reason)` | Says a doubtful fact is still true and moves its review date forward. A reason is required and logged. |
| `retract(id, reason)` | Withdraws a fact that was never true. The fact is closed and kept as a tombstone, so a later `remember` of the exact same statement is refused, saying when and why it was withdrawn. Only the user brings it back (`ingatan undo`). A reason is required; who may retract follows `supersede`. |
| `forget(id)` | Deletes a fact's content for good. Agents can forget `agent`-tier facts only; `business`/`global` require the CLI. |
| `history(id or entity)` | The change history of a fact, a proposal or an entity. |
| `rate(id, outcome, reason="")` *(opt-in)* | Registered when `[feedback] enabled = true`. Rates a fact as `helpful` or `misleading` (auditable and undoable). |
| `consolidate()` *(opt-in)* | Registered when `[consolidate] enabled = true`. Opens a consolidation pass and returns a budgeted work list (conflicts, `check first`, duplicates/slots, corrections, related fact groups). |
| `consolidate_done(pass_id)` *(opt-in)* | Registered when `[consolidate] enabled = true`. Closes an open consolidation pass. |

**Periodic consolidation ("dreaming", opt-in):** when `[consolidate] enabled = true`, `brief()` offers housekeeping once `min_new_facts` and `min_hours` are met. The agent calls `consolidate()` to open a pass and review a work list strictly scoped to tier/agent visibility; a pass counts as open for one hour; while it does, `remember` without `derived_from` is refused with an error naming the pass (`remember(episode=...)` is allowed). After `consolidate_done(pass_id)`, all mutations in that pass can be inspected (`ingatan log --pass N`) or reversed together (`ingatan undo --pass N`; a pass touches only its own business, never another business's entries in `global.db`, and an undo can be resumed; entries that can never be undone, such as a proposal, are reported). Finishing a pass moves the cursor, so the offer does not repeat with no new facts; groups cut off by the budget are carried to the next pass. The `passes` table keeps only hashes, fact ids, counts and seq numbers, never an entity or slot name.

<a id="en-tiers"></a>

### Tiers, write-then-undo, and the optional proposal queue

| Tier | Meaning | Default behaviour | With `require_approval = true` |
|---|---|---|---|
| `agent` | Private to one agent in one business | Saved at once | Saved at once |
| `business` | Shared by every agent of one business | Saved at once (undoable) | Becomes a proposal |
| `global` | About you, visible in every business | Saved at once (undoable) | Becomes a proposal |

By default, Ingatan uses **write-then-undo**: writes take effect immediately so workflows stay fast, while every change is recorded in the append-only audit log and can be inspected (`ingatan diff`) or reversed (`ingatan undo`). To require manual CLI approval for shared tiers, set `require_approval = true` in `.ingatan.toml` / `~/.ingatan/config.toml` or `INGATAN_REQUIRE_APPROVAL=1` (a project `.ingatan.toml` can turn it on, but not off when `~/.ingatan/config.toml` turned it on):

```bash
ingatan proposals list --business tokoku
ingatan proposals approve p_0123456789ab --business tokoku
ingatan proposals approve --all --business tokoku
ingatan proposals reject p_0123456789ab --business tokoku
```

<a id="en-fact-status"></a>

### Fact status

- **check first**: a `volatile` fact past its review date, a fact that names a project file which was removed or no longer holds the names and values the fact states (the reason is shown; a file that merely changed flags nothing), one that a proposal is waiting to replace, a derived fact (`derived_from`) whose source was superseded/retracted/forgotten (`sources_changed_at`), or a fact with a feedback score `<= -1.5` (two `misleading` ratings given close together flag a fact for about 12 days, until they decay; one rating never does). The brief lists these in their own section and tells the agent not to act on them before checking. `confirm` or `supersede` clears the mark.
- **possible conflict**: when `remember` finds a similar fact — or another open fact in the same tier holding the same `slot` key (`same slot`, without auto-closing) — the pair is recorded as an open conflict. Both facts carry this tag until the agent resolves it with `supersede`, or with `confirm` naming the other fact id in the reason (or via `ingatan conflicts review` / `ingatan conflicts prune` in the CLI). `ingatan slots` lists slots with more than one open fact. Matching combines lexical rules (with external resource-ID and distinct dated-snapshot guards) and optional semantic similarity, though it can still flag pairs that agree. Facts with no `entities` are checked too: a nearly identical sentence with a changed figure is flagged, while two subjects on one sentence ("paket A" and "paket B") and two statements with no figure are not. The same text saved again with another `entities` list stays a separate fact, but both are flagged.

`ingatan conflicts` reports, from the audit log, how many conflict candidates were resolved.

<a id="en-forget"></a>

### Forget and its limits

`forget` removes the fact row, its search-index entries, its conflict pairs, the copies in proposals, the episode it was digested from, and the content of every earlier log entry about it. One log entry without content remains, so the audit trail shows that a forget happened. Other proposals that hold the same text are emptied too: all of them (rejected ones included) when you forget, only the agent's own when an agent does.

<details>
<summary><strong>Limits you should know</strong></summary>

- **Earlier backups and copies are not touched.** A backup, sync folder or disk snapshot made before the forget still contains the fact.
- **The WAL note.** The purge needs the database to be free for a moment. If another Ingatan process keeps it busy, `forget` still deletes the fact and reports within a few seconds that the byte scrub is pending. The next `forget`, server start or `ingatan` command completes it.
- Nothing is promised about how the storage hardware or file system handles freed blocks.
- A forget cannot be undone. Facts that were closed in favour of the forgotten one stay closed.
- An agent can forget only its own agent-tier facts. A business or global fact needs you: `ingatan forget <fact_id>`.

</details>

<a id="en-cli"></a>

### CLI

Commands act as you for the configured business and agent. Pass `--business NAME` (`-b`) on any command from any folder, or set shared defaults (`default_agent`, `require_approval`, `[brief].token_budget`) in `~/.ingatan/config.toml`. Another agent's private entries stay hidden unless you pass `--agent NAME`.

| Command | Purpose |
|---|---|
| `ingatan` / `ingatan serve [--read-only]` | Start the MCP server on stdio (supports multi-business allowlist via `INGATAN_BUSINESSES`; `--read-only` serves `brief`, `recall`, `history` with `PRAGMA query_only`) |
| `ingatan serve --http [--host H] [--port P] [--forwarded-allow-ips IPS] [--read-only]` | Start the MCP server over HTTP (bearer tokens) |
| `ingatan setup [--business B] [--agent A] [--semantic\|--no-semantic] [--client ...] [--scope project\|user] [--all] [--write-gemini-md] [--yes]` | Guided setup or one-command `--all` installation across detected AI harnesses |
| `ingatan integrations status` | Inspect global MCP, hook/plugin, and skill configuration across detected AI harnesses |
| `ingatan hook [--harness claude-code\|antigravity\|codex] [--agent NAME]` | Run normalized lifecycle hook adapter (prompt injection, brief, or post-turn capture) |
| `ingatan episode capture --stdin-json [--quiet-unscoped] [--json]` | Capture a conversation turn (`user` + `assistant`) via CLI JSON contract |
| `ingatan token add --business B --agent A [--label L] [--read-only]`, `list`, `revoke <id>` | Manage the HTTP-mode tokens (`--read-only` restricts the token to `brief`, `recall`, `history`) |
| `ingatan init [--business NAME \| -b NAME] [--agent NAME]` | Create `.ingatan.toml` and the databases |
| `ingatan doctor [--deep] [--business NAME]` | Check Python, SQLite features, config, embeddings, capture hook health, databases (`quick_check`, fails on damage) and the data folder (`--deep` adds `integrity_check`, the FTS5 check and read-only memory hygiene checks) |
| `ingatan gc [--dry-run\|--no-dry-run] [--yes] [--business NAME]` | Clean up dangling orphan `edges`/`conflicts` (see `doctor --deep`); `--dry-run` by default deletes nothing |
| `ingatan recall QUERY [--explain] [--json] [--no-related] [--max-tokens N] [--between FROM..TO] [--business NAME]` | Diagnostic search from the CLI (per-signal score breakdown with `--explain`, `--max-tokens` cap, `--between` date filter, `--json` output; defaults to `--no-touch`) |
| `ingatan remember TEXT [-k KEYWORD] [-e ENTITY] [--tier T] [--kind K] [--category C] [--pin] [--review-after DATE] [--valid-until DATE] [--related-to ID] [--part-of ID] [--derived-from ID] [--slot KEY] [--business NAME]` | Save a fact as the user (business tier by default; written at once even in approval mode, logged and undoable) |
| `ingatan supersede <old> <new>`, `ingatan confirm <id> [--reason TEXT]` | Replace an outdated fact, or confirm one still holds, as the user |
| `ingatan slots [--business NAME]` | List `slot` keys that currently hold more than one open fact |
| `ingatan rate <fact_id> <helpful\|misleading> [--reason TEXT] [--session ID] [--business NAME]` | Rate a fact as `helpful` or `misleading` (auditable and undoable) |
| `ingatan consolidate [--start] [--llm] [--status] [--done PASS_ID] [--budget N] [--business NAME]` | Without options: a read-only preview of the work list (no pass is opened). `--start` opens a pass; `--status` inspects; `--done` closes; `--llm` runs one pass through `[llm]` as proposals (the pass is left abandoned when the model fails) |
| `ingatan brief [--budget N] [--business NAME]` | Print the brief an agent gets at session start (no episode is offered), with its size in tokens |
| `ingatan status [--json] [--usage] [--business NAME]` | Count open, closed and retracted facts, overdue facts, open conflicts, pending proposals, waiting turns and notes (`--usage` adds hot/warm/cold recall usage bands) |
| `ingatan review [--list] [--limit N] [--cold] [--business NAME]` | Walk through the facts past their review date (or `--cold` for facts never recalled and older than 60 days, or last recalled more than 60 days ago): confirm, update (type the new text), retract or skip. Without a terminal it only lists them |
| `ingatan gaps [--clear] [--limit N] [--business NAME]` | List or clear zero-hit recall queries logged when `[stats] record_misses = true` |
| `ingatan lessons [--half-life-days D] [--min-corroboration N] [--max-dead-ends N] [--format markdown\|json] [--business NAME]` | Read-only lessons report (*Preferred*, *Tentative*, *Contested*, *Known dead ends* from business-shared `recall_misses`, *Corrections*) with zero DB writes |
| `ingatan backup [FOLDER] [--all] [--business NAME]` | Consistent copy of the databases (and `tokens.json`, `config.toml`) through SQLite's online backup, safe while a server runs. Default folder: `backups/<time>` in the data folder. A damaged database is still copied, marked as such, and the command exits non-zero |
| `ingatan restore FOLDER [--with-config] [--yes]` | Put a backup back after an integrity check (a backup from a newer schema is refused); the files it replaces are kept in `backups/pre-restore-<time>` first, with a manifest, a damaged database as a raw copy. Stop every server first |
| `ingatan repair [--apply]` | Repair a damaged database. Without `--apply` it only reports. Damaged indexes are rebuilt in place; otherwise the readable rows are copied into a fresh file, and facts missing from the table are restored from the audit log where possible. The old files are kept in `backups/pre-repair-<time>`. Exit code: `0` complete, `3` rows were lost or cannot be counted, `1` failed. Stop every server first |
| `ingatan hooks install [--user] [--yes]`, `hooks status` | Add the three Claude Code hooks to `.claude/settings.json` (or `~/.claude/settings.json`), or inspect hook installation and capture backlog |
| `ingatan log [--limit N] [--fact ID] [--pass N] [--business NAME] [--agent NAME]` | List log entries, newest first (`--pass N` filters to one consolidation pass) |
| `ingatan diff <log_id> [--business NAME]` | Before and after of one log entry |
| `ingatan undo <log_id \| --pass N> [--business NAME]` | Reverse one log entry (create, supersede, confirm, approve, rate, link, unlink or pin) or a whole consolidation pass (`--pass N`), not a forget |
| `ingatan proposals list`, `approve <id...> \| --all`, `reject <id...> \| --all` | Review, approve, or reject proposals (single or bulk) |
| `ingatan proposals purge <id...> \| --all [--yes]` | Remove the text of rejected proposals for good, their log copies included |
| `ingatan forget <fact_id \| n_id \| e_id> [--cascade] [--yes] [--business NAME]` | Forget a fact of any tier (`--cascade` also forgets direct `derived_from` dependants), one ingested note (`n_<id>`, shown by `ingatan log`; the file on disk is not touched), or one captured episode (`e_<id>`) |
| `ingatan forget <fact_id> --also-episode-in BUSINESS` | For a global fact from another business: also delete its source episode and the other turns there that quote it |
| `ingatan retract <fact_id> --reason TEXT [--yes] [--agent NAME] [--business NAME]` | Retract a fact of any tier as the user, with no approval queue |
| `ingatan ingest <path>... \| --connector <github\|notion\|drive> \| --claude-memory [--prune] [--business NAME]` | Read Markdown files into searchable notes (or `--connector` for local `github`/`notion`/`drive` presets, or `--claude-memory` to import Claude Code project memory from `~/.claude/projects/<encoded-cwd>/memory`, 64 KiB cap per file). One run writes at most 1,000 changed files; run it again to continue. `--prune` forgets the notes of files that were deleted or renamed |
| `ingatan sleep [--once] [--quiet] [--business NAME]` | Run one offline consolidation/confidence-decay pass (PID-leased, audit-logged, undoable) |
| `ingatan studio [--port P] [--host H] [--allow-non-loopback] [--business NAME]` | Serve the read-only, zero-JS local web UI to inspect facts, conflicts, `check first` items, and notes |
| `ingatan extract [--limit N] [--dry-run] [--documents] [--retry-failed] [--business NAME] [--agent NAME]` | Optional: the model you set under `[llm]` reads pending episodes (or, with `--documents`, ingested notes it has not read yet) and proposes facts. Everything goes to the proposal queue marked `extracted by`; nothing is a fact until you approve it. A text the model failed on three times is left out until you pass `--retry-failed`, and what you rejected is not proposed again |
| `ingatan export PATH\|- [--tier T] [--category C] [--entity E] [--include-retracted\|--no-include-retracted] [--include-closed] [--format jsonl\|json] [--aliases] [--force] [--business NAME]` | Export a portable filtered snapshot of caller-visible facts (preserves retraction tombstones by default; `-` writes to stdout; an existing file is replaced only with `--force`) |
| `ingatan import <file.jsonl\|json> [--dry-run] [--import-retracted] [--business NAME] [--scan-conflicts]` | Bulk-import facts preserving original dates (supports `--dry-run`). Every record is checked before anything is written, and records already imported are skipped; retracted/closed records are skipped by default, or pass `--import-retracted` to restore exported retraction tombstones. Also reads the file of the MCP knowledge-graph memory server and mem0's list of memories |
| `ingatan move <fact_id> --to <business> [--business NAME]` | Move an active fact between business databases; the destination must already have a database, and the source fact is not forgotten when the destination saved nothing |
| `ingatan conflicts`, `conflicts list`, `conflicts scan [--dry-run]`, `conflicts prune [--dry-run]` | Audit conflict report, list open conflicts, scan existing facts, and dismiss legacy false positives without linking |
| `ingatan conflicts review [--apply keep_both\|keep_newer\|keep_older\|dismiss --all]` | Settle the open conflict pairs one by one without typing an id: keep both (they are linked), dismiss without linking, let the newer or the older replace the other, forget one, or skip. Everything but forget is logged and can be undone |
| `ingatan reindex [--force] [--business NAME]` | Compute or refresh semantic embeddings for existing facts and notes; facts waiting in the embedding queue are filled first |
| `ingatan embeddings enable [--model NAME] [--global] [--no-reindex]` | Switch semantic search on in one step: download the model if it is missing, write `provider = "local"`, embed the facts that already exist |
| `ingatan embeddings serve [--idle-seconds N]`, `embeddings stop` | Run or stop the shared model process (`[embeddings] shared`); a server starts it by itself when it needs it |
| `ingatan embeddings pull [--model NAME]` | Only download and verify the local embedding model. Nothing is downloaded except by this command, `embeddings enable` and `setup` |
| `ingatan alias add <term> <canonical>`, `list`, `remove <term>` | Manage project-scoped glossary aliases for bidirectional recall expansion |
| `ingatan link <src> <dst> [--relation related_to\|part_of]`, `unlink` | Link complementary facts (also resolves open conflicts between them) |
| `ingatan pin <fact_id>`, `unpin <fact_id>` | Pin a fact so it stays prioritized in `brief` and `recall` |
| `ingatan hook <event>` | Claude Code hook entry point (`session-start`, `user-prompt`, `stop`, or Claude Code's own event names); always exits 0 |

**Performance (Waves 1–3, measured on Linux x86-64, Python 3.13.5, SQLite 3.46.1 vs `v0.5.0`):** cold start `import ingatan.cli` `223.8 → 20.7 ms` (**10.81x**) and `hook` `369.8 → 166.8 ms` (**2.22x**) via lazy loading and direct dispatch; FTS5-only `scripts/bench_scale.py` (`remember` / `recall` median) improved at 1,300 facts (`14.6 → 12.3` / `14.0 → 10.7 ms`), 4,300 facts (`41.7 → 31.8` / `27.9 → 17.8 ms`), and 16,300 facts (`120.7 → 98.2` / `68.4 → 41.4 ms`); `_open_conflict_ids` **17.7x**, `_has_superseded` **159x** (`0026_perf_indexes.sql`), vector matrix cache **9.54x** (`5.61 → 0.59 ms`, 1,000×384d), and 4-bit `rotsq` **5.73x / 5.86x** (384d / 768d raw). Optional local model: 3-session `--shared` `728.7 → 336.1 MB` (**-392.6 MB**, **-53.9%**, **2.17x** smaller), and `--defer` (`237262f`) cuts `remember` `23.3 → 10.8 ms` (800 facts) and `26.1 → 14.2 ms` (1,300 facts). All new optional modes default off; `[embeddings] provider = "static"`, `static_table`, and `reranker*` are trusted-only from `~/.ingatan/config.toml` or environment variables, and `[recall] touch_throttle_seconds` is trusted-only from `~/.ingatan/config.toml`.

**Hardening after the audit (2026-12-22, old → new medians, alternating runs on the same Linux x86-64 VM under other load):** hook process `user-prompt` `250 → 164 ms`, `stop` `243 → 155 ms`, `post-tool-use` `246 → 164 ms`, `session-start` `297 → 258 ms` (300 facts); `remember` in `scripts/bench_scale.py` about `17 → 13 ms` (1,300 facts) and `53 → 35 ms` (4,300 facts), because exact-text lookups now use the `facts_text_key` index; `brief` `16 → 9 ms` (300 facts) and `54 → 39 ms` (1,300 facts); `recall` is unchanged.

<a id="en-data"></a>

### Data and privacy

- The data folder is `$INGATAN_HOME` if set, otherwise `~/.ingatan/`. Nothing is stored in the project folder, so memory cannot be committed to git by accident.
- `<business>.db` holds business and agent facts, episodes, notes and conflicts. `global.db` holds global facts. Both are plain SQLite files.
- `capture-errors.log` in the data folder gets one line when a hook or plugin fails. Hooks never stop the agent session.
- Redaction is pattern matching and can miss secrets. Control characters (other than tab and newline) are removed from fact text before redaction, and the CLI prints any that remain as visible escapes, so stored text cannot hide itself from a reviewer.
- Undigested episodes are deleted 30 days after capture. The text of a rejected proposal stays until you run `ingatan proposals purge`.
- The server makes no network call, unless you choose a remote embedding provider (`ollama`, `openai`, `gemini`): then the text of facts and queries is sent to that endpoint. The local model is downloaded only when you run `ingatan embeddings pull`, or `ingatan embeddings enable` and `ingatan setup`, which run it for you.
- `ingatan extract` is optional and off by default. If you fill in `[llm]`, the text of episodes (captured conversations, after redaction) and of at most five related facts already in memory is sent to the model you name: Ollama on your machine, or the endpoint configured in `~/.ingatan/config.toml` / env (`[llm]` in a project `.ingatan.toml` may only say `provider = "none"`; `api_base` and `api_key_env` there are ignored as a trust boundary). The LLM client and remote embedding providers do not follow redirects, and local (loopback/private network) endpoints are reached without the environment's proxy. With `--documents` it is the text of each section of an ingested note, with the file's name (not its full path). That text is not sent to the embedding provider: the related facts are looked up by words alone. The server and `remember` never call that model.

<a id="en-numbers"></a>

### Measured numbers

Sources: [evals/reports/latest.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest.md) (run on 2026-12-25, no LLM, no network) and [evals/reports/latest-semantic.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest-semantic.md) (run on 2026-12-25, local model over 110 scenarios), [docs/RAM.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/RAM.md) and [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md).

The current eval contains 110 bilingual scenarios in Indonesian and English (103 pattern-based + 7 anonymized incident scenarios). One needs an embedding model and is skipped in the default run; two `paraphrase` scenarios are expected failures (`xfail`) without an embedding model because query and fact share zero words or roots; with the model, one of the two is found and one is not (see below). These numbers serve as a **regression baseline**; open-source contributions and additional anonymized incident scenarios are welcome — see [CONTRIBUTING.md](https://github.com/araaking/ingatan0-mem/blob/main/CONTRIBUTING.md), [AGENTS.md](https://github.com/araaking/ingatan0-mem/blob/main/AGENTS.md), [docs/INVARIANTS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/INVARIANTS.md), and [CHANGELOG.md](https://github.com/araaking/ingatan0-mem/blob/main/CHANGELOG.md).

| Metric | Default (FTS5 only, 2026-12-22) | With the local model (2026-12-22) | First-guess target |
|---|---|---|---|
| Scenarios | 110: 107 pass, 2 xfail, 1 skipped | 110: 108 pass, 2 xfail, 0 skipped | none |
| recall@5 | 98.4% over 124 checks (100% outside `paraphrase`) | 99.2% over 126 checks | over 80% |
| shown@5 (the fact can also be read in the printed answer) | 98.4% over 124 checks | 99.2% over 126 checks | equal to recall@5 |
| hit@1 / MRR@10 | 92.7% / 0.861 over 124 checks | 95.2% / 0.871 over 126 checks | higher is better |
| Stale rate | 0.0% over 157 recall checks | 0.0% over 159 recall checks | under 5% |
| Leak rate | 0.0% (0 of 251 results) | 0.0% (0 of 271 results) | 0 |
| Tokens per brief | mean 88, max 256 over 26 briefs | mean 88, max 256 over 26 briefs | about 1,000 |
| Tokens per recall (the whole printed answer) | mean 107 over 157 recalls | mean 115 over 159 recalls | reported |
| Recall time | p50 3.3 ms, p95 5.8 ms | p50 8.5 ms, p95 13.3 ms | reported (machine-dependent) |

Code checks, run on 2026-12-25 on Linux with Python 3.13 (the commands are under [Development](#en-development)):

| Check | Result |
|---|---|
| Tests (`pytest`) | 4,520 pass, 5 skipped (need the local embedding model `INGATAN_TEST_MODEL_DIR`), 0 fail |
| Lint and format (`ruff check`, `ruff format --check`) | clean (557 files formatted) |
| Type check (`pyright`) | 0 errors, 0 warnings |
| Evals (`python -m evals`, 2026-12-25) | 107 pass, 2 xfail, 1 skipped, 0 fail over 110 scenarios; 0 network attempts |
| Evals with the local model (`--embeddings local`, 2026-12-25) | 108 pass, 2 xfail, 0 skipped, 0 fail over 110 scenarios; 0 network attempts |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-scenarios-dark.svg">
  <img src="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-scenarios-light.svg" width="720" alt="Bar chart of eval scenarios per category: 110 scenarios (107 pass, 2 xfail paraphrase, 1 skipped semantic).">
</picture>

<details>
<summary>Chart data: scenarios per category</summary>

| Category | Scenarios | Pattern | Incident | Pass | Xfail | Skipped |
|---|---|---|---|---|---|---|
| conflict | 14 | 12 | 2 | 14 | 0 | 0 |
| inflection | 10 | 10 | 0 | 10 | 0 | 0 |
| brief | 10 | 8 | 2 | 10 | 0 | 0 |
| temporal | 7 | 7 | 0 | 7 | 0 | 0 |
| usage | 7 | 6 | 1 | 7 | 0 | 0 |
| graph | 6 | 6 | 0 | 6 | 0 | 0 |
| leak-agent | 6 | 6 | 0 | 6 | 0 | 0 |
| proposal | 5 | 5 | 0 | 5 | 0 | 0 |
| ranking | 5 | 5 | 0 | 5 | 0 | 0 |
| leak-business | 4 | 4 | 0 | 4 | 0 | 0 |
| literal | 4 | 4 | 0 | 4 | 0 | 0 |
| partial-word | 4 | 3 | 1 | 4 | 0 | 0 |
| stale | 4 | 4 | 0 | 4 | 0 | 0 |
| stale-files | 4 | 4 | 0 | 4 | 0 | 0 |
| supersede | 4 | 4 | 0 | 4 | 0 | 0 |
| forget | 3 | 3 | 0 | 3 | 0 | 0 |
| dedupe | 2 | 2 | 0 | 2 | 0 | 0 |
| multisession | 2 | 2 | 0 | 2 | 0 | 0 |
| noise | 2 | 1 | 1 | 2 | 0 | 0 |
| paraphrase | 2 | 2 | 0 | 0 | 2 | 0 |
| retract | 2 | 2 | 0 | 2 | 0 | 0 |
| accent | 1 | 1 | 0 | 1 | 0 | 0 |
| filter | 1 | 1 | 0 | 1 | 0 | 0 |
| semantic | 1 | 1 | 0 | 0 | 0 | 1 |
| **Total** | **110** | **103** | **7** | **107** | **2** | **1** |

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-briefs-dark.svg">
  <img src="https://raw.githubusercontent.com/araaking/ingatan0-mem/main/assets/eval-briefs-light.svg" width="720" alt="Bar chart of each brief's size as a share of its token budget. The four briefs with tight budgets use 85%, 80%, 67% and 65% of them; the other 20 use under 16% of a 1,000-token budget. None is over budget.">
</picture>

The figures for each brief (tokens and budget) are in the *Briefs measured* table of [evals/reports/latest.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest.md). Both charts are drawn by `scripts/render_eval_charts.py` from that report; a test fails when a chart falls behind it.

The optional fact extraction (`ingatan extract`) was measured once (2026-12-22) with `claude-haiku-5-5` on 47 short synthetic cases, three runs each: of 132 proposals 94.7% were correct, 3.0% had a wrong detail and 2.3% were invented; no required fact was missed. The first scoring of the same answers gave 86.4% correct, before the answer lists of four cases were corrected. Local models are **not measured yet**, and about one proposal in twenty is not right, so review every one. Report: [evals/reports/latest-extraction.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest-extraction.md).

In the model run of 2026-12-25 (110 scenarios), every scenario passes in both modes except two marked *xfail* for model runs only. First, in `graph-01-dua-lompatan` the E5 model scores the fact that should be reached through a link 0.84, above its `recall_floor` of 0.83, so it is returned directly. Second, `paraphrase-02-pengiriman-luar-kota`: query and fact share no word, the model scores the pair 0.815, below the `recall_floor` of 0.83, so the fact is not found; its sister `paraphrase-01-jam-tutup-operasional` scores 0.832, just over the floor, and is found. So with the model, one of the two `paraphrase` scenarios is found (the model limit recorded in [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md); the cut-off changes only with calibration numbers). So these numbers guard against regressions; they do not measure how much recall the model adds. That measurement is in [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md): of 13 questions that share no word with their fact, the local model ranks the right fact first for 5.

Memory of one stdio server process after 500 facts: on one Windows 11 laptop (Python 3.14.3, mcp 2.3.0): 79.5 MB without a model, 275.0 MB with the default local model loaded (peak 324.1 MB); on one Linux x86-64 container (Python 3.13.18, 2026-12-02): 75.7 MB without a model, 285.9 MB with it (peak 319.8 MB); and on a Linux x86-64 VM (Python 3.13.5, 2026-12-17, no model): 75.5 MB idle and 80.3 MB loaded/peak. The model is unloaded after five idle minutes.

Speed in `scripts/bench_scale.py` (a synthetic 60-word corpus, a hard case): on the same Linux x86-64 VM (clean uncontended run, 2026-12-17): 1,300 facts (`remember` 16.0 ms, `recall` 15.9 ms), 4,300 facts (`remember` 42.2 ms, `recall` 28.1 ms), and 16,300 facts (`remember` 119.7 ms, `recall` 68.9 ms); on the Windows 11 laptop earlier: `remember` ~5 / 15 / 40 ms and `recall` ~5 / 10 / 40 ms (the better of repeated runs).

<a id="en-benchmark"></a>

### Public benchmarks

Run by us, once per configuration, on LongMemEval-S (470 answerable questions) and LoCoMo (1,536 answerable questions with evidence): the word-index runs and the local-model LoCoMo runs (`locomo-{turn,session}-e5`) on 2026-12-25 (`38753cc`, Linux, Python 3.13.5), live `muse-ember-1.1` QA runs on the v0.5 contexts (`fc5fec8`) on 2026-12-17 (Linux, Python 3.13.5), and `longmemeval-s-turn-e5` plus Claude QA runs on 2026-12-06 (Windows 11, Python 3.14.3). Retrieval measures whether the gold evidence sessions come back in the top 5, with no LLM; every conversation turn is stored as one fact. "With the model" uses the optional local embedding model.

| Dataset | Retrieval | recall_any@5 | recall_all@5 |
|---|---|---|---|
| LongMemEval-S | without the model (default) | 0.972 | 0.847 |
| LongMemEval-S | with the model | 0.981 | 0.874 |
| LoCoMo | without the model (default) | 0.899 | 0.787 |
| LoCoMo | with the model | 0.911 | 0.796 |

Question answering: a model answers from the context that the retrieval without the model returned (v0.5 contexts at `fc5fec8` for `muse-ember-1.1`), and a judge grades it against the gold answer (`muse-ember-1.1` answerer effort low / judge effort medium; `claude-haiku-5-5` answerer / `claude-sonnet-5-5` judge, effort medium on the 2026-12-06 baseline). Accuracy = correct answers over all answerable questions; "oracle" gives the same answerer the perfect evidence sessions, which is the ceiling.

| Dataset | Best unit | Answerer | Ingatan | Oracle |
|---|---|---|---|---|
| LoCoMo | session | `muse-ember-1.1` | 85.9% | 90.9% |
| LongMemEval-S | turn | `muse-ember-1.1` | 81.3% | 95.5% |
| LoCoMo | session | `claude-haiku-5-5` | 81.2% | 88.1% |
| LongMemEval-S | turn | `claude-haiku-5-5` | 78.5% | 94.9% |

With no context at all, the answerer gets 0 of 329 answerable LoCoMo questions right. On the v0.5 contexts (`fc5fec8`), `muse-ember-1.1` reaches new highs on LongMemEval-S `multi-session` (59.5%, up from 57.0%) and `single-session-preference` (76.7%, up from 73.3%), and achieves 1,668/1,986 overall (84.0%) with 77.4% abstention (345/446) on LoCoMo. On the session unit, the default word index reaches `0.920 / 0.806` (`recall_any@5 / recall_all@5`) on LoCoMo (`~17.7 ms` p50) and `0.972 / 0.851` on LongMemEval-S (2026-12-25); on the v0.5 contexts, within the 24,000-char QA context budget, gold-session coverage reaches `98.7% / 89.1% / 94.7%` (`any / all / cov`, `+0.4%` on `all` and `+0.2%` on `cov` vs v0.4.0) on LongMemEval-S turn and `74.9% -> 78.7%` (`+3.8%` on `all`) on session. Limits: self-run, one run per configuration; the harness stores raw turns or sessions with no keywords or entities, so this is the floor without curation; accuracy depends on the answering model, the judge and the lenient judge prompt; LoCoMo's answer key has known errors that were not corrected. All tables, the per-type rows, costs and how to recompute them are in [benchmarks/RESULTS.md](https://github.com/araaking/ingatan0-mem/blob/main/benchmarks/RESULTS.md), which also lists figures other projects publish, for orientation only (we did not rerun them).

### Epistemic & agent-task benchmarks

Two offline, zero-API-key suites run at commit `30c4d53` (Linux, Python 3.13.5, 2026-12-21):

- **`Ingatan-Epistemic-v1`** (`python -m benchmarks epistemic`, [`benchmarks/results/epistemic/ingatan-epistemic-v1.json`](https://github.com/araaking/ingatan0-mem/blob/main/benchmarks/results/epistemic/ingatan-epistemic-v1.json)): **60 / 60 PASS (100.0%)** across 6 axes (10 cases each: 5 ID + 5 EN), **0.0000 leak rate**, **0 forget byte leaks**, and **48.9% mean L0 token savings**.

| Axis (`Ingatan-Epistemic-v1`) | Cases | Pass | Coverage focus |
|---|---:|---:|---|
| `multi_hop_bridge` | 10 | 10 / 10 | 2-hop entity bridge across sessions with zero hop-2 keyword overlap |
| `multi_session_diversity` | 10 | 10 / 10 | Flooding session vs >= 2 distinct gold sessions in top-5 via MMR |
| `epistemic_conflict_crt` | 10 | 10 / 10 | Confidence decay, CRT conflict priority, SKU/IDF vetoes, and `undo` |
| `temporal_anchoring` | 10 | 10 / 10 | Relative `event_dates`, chronological ordering, `as_of` |
| `token_efficiency_disclosure` | 10 | 10 / 10 | L0 `recall(details=False)` token savings (**48.9%** mean) + ledger dedup |
| `privacy_forget_isolation` | 10 | 10 / 10 | 0.0% cross-agent/business leaks + zero residual bytes after `forget` |

- **Action-Verified Agent Tasks v2** (`python -m evals.tasks`, [`evals/reports/latest-tasks.md`](https://github.com/araaking/ingatan0-mem/blob/main/evals/reports/latest-tasks.md)): **20 / 20 PASS (100.0%)** across 5 task families (`recall_proxy`: 2, `rule_compliance`: 5, `epistemic_abstention`: 5, `rspm_error_avoidance`: 4, `token_budget_drilldown`: 4), **46.6% L0 token savings** on drilldown tasks.

<a id="en-status"></a>

### Status

What is **not** verified yet:

- Claude Code hooks: verified in real headless sessions (`claude -p`) on Claude Code 2.1.330 on Windows 11, 2026-12-06: brief injection, capture with the right prompt and reply, and the episode offer in a later session. Known issue in 0.1.0 as published: the Stop hook was installed as a background hook, which Claude Code kills when a headless run ends, so those turns are not captured. It is fixed in 0.1.1. Upgrade to 0.1.1 or later and run `ingatan hooks install` again (with `--user` if you installed it there), which removes the old key; on 0.1.0 you can delete `"async": true` from the Stop hook in your settings file by hand. Not tested: interactive sessions, the compact and clear flows, macOS and Linux sessions, and the MCP server started by Claude Code in the same session. Real Claude Code sessions have not been rerun for the current code; the verification above is for 0.1.1.
- The Hermes plugin has been run by one user on Hermes v0.23.3; the two bugs they reported are fixed (see [docs/setup-hermes.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-hermes.md)). The rest is written from upstream docs and third-party plugins and has not been verified end to end by the maintainers.
- CI (tests, lint, type check, evals, and a wheel install on Windows, macOS and Linux) runs on GitHub; recent pushes to `main` are green. Branch protection can be bypassed on direct pushes to `main`, so the CI report is not an automatic gate.
- HTTP behind a reverse proxy or private network (Tailscale, WireGuard) and via a real client is not yet verified end to end. `scripts/smoke_http.py` runs 7 checks (tokens, read-only mode, tools, session ledger) against a real `ingatan serve --http` process on a loopback socket.
- The Codex guide follows generic MCP-client patterns; it has not run against a real Codex.
- Self-host deployment (`deploy/`, backup/restore) has not run on a real VPS.
- The eval set currently has 7 anonymized real-incident scenarios (against an initial target of about ten); additional real incidents are still wanted — see [evals/scenarios/incidents/README.md](https://github.com/araaking/ingatan0-mem/blob/main/evals/scenarios/incidents/README.md).
- The share of conflict candidates that agents actually resolve has not been measured from real use.
- RAM on a real Linux VPS and on macOS (measured so far: a Windows 11 laptop and one Linux container).
- The similarity cut-offs of the optional embedding model were calibrated on 33 synthetic facts on one x86-64 machine. No model other than `multilingual-e5-small` has been measured.
- Concurrency is tested with several local processes, not on network drives or synced folders.

<a id="en-structure"></a>

### Project structure

```text
src/ingatan/
  db/            connections, WAL, numbered migrations, online backup
  redact/        secret redaction
  scope/         config, tiers, visibility
  tokens/        bearer tokens for HTTP mode
  audit/         append-only log, diff, undo
  search/        BM25, trigram, entity bridge, MMR, vocab IDF, dates, router, focus, maxsim, static_vec, rotsq, rerank, optional int8 embeddings
  facts/         remember, supersede, confirm, forget, history, lessons, feedback_signals
  proposals/     proposal queue
  episodes/      captured turns, digest offer, and sleep cycles
  brief/         brief builder, rules files, and opt-in ACT-R ranking (actr.py)
  ingest/        Markdown ingest and local folder connectors
  extract/       optional LLM fact extraction from episodes and notes
  mcp/           MCP server (schemas, formatters, stdio, and HTTP in http.py)
  cli/           commands for humans (including `ingatan studio`, `sleep`)
  integrations/  adapters & hooks for Antigravity, Claude Code, Codex, OpenCode, Pi Code, and Hermes
evals/           harness, 110 scenarios, and 20 action-verified tasks (`evals.tasks`)
tests/           one folder per module
docs/            design, PRD, roadmap, contract, embeddings, RAM, setup guides
scripts/         measurements: RAM, speed, embedding calibration; eval charts
```

<a id="en-development"></a>

### Development

To work on Ingatan, install from a checkout in editable mode, so a `git pull` takes effect after the MCP server restarts:

```bash
uv tool install --editable /path/to/ingatan
```

The checks to run before sending a change:

```bash
uv sync
uv run python -m pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python -m pyright
uv run python -m evals
uv run python scripts/render_eval_charts.py
```

The module map, the layering rule, how to add an eval scenario and how to add a migration are in [CONTRIBUTING.md](https://github.com/araaking/ingatan0-mem/blob/main/CONTRIBUTING.md). Other documents: [DESIGN](https://github.com/araaking/ingatan0-mem/blob/main/docs/DESIGN.md) (why), [PRD](https://github.com/araaking/ingatan0-mem/blob/main/docs/PRD.md) (requirements), [ARCHITECTURE](https://github.com/araaking/ingatan0-mem/blob/main/docs/ARCHITECTURE.md) (contract), [INVARIANTS](https://github.com/araaking/ingatan0-mem/blob/main/docs/INVARIANTS.md) (invariants-to-tests map), [HOOK_FINDINGS](https://github.com/araaking/ingatan0-mem/blob/main/docs/HOOK_FINDINGS.md), [evals/README](https://github.com/araaking/ingatan0-mem/blob/main/evals/README.md). All documents: [docs/README](https://github.com/araaking/ingatan0-mem/blob/main/docs/README.md); terms: [GLOSSARY](https://github.com/araaking/ingatan0-mem/blob/main/docs/GLOSSARY.md).

<a id="en-roadmap"></a>

### Roadmap

After the MVP, per [docs/DESIGN.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/DESIGN.md): optional vector search (`ingatan[vector]`, a first version exists, see [docs/EMBEDDINGS.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/EMBEDDINGS.md)), server-side LLM digest of episodes (`ingatan[llm]`), an HTTP mode for sharing across machines (a first version exists, see [docs/setup-http.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/setup-http.md)), code-graph integration, and a UI. All optional; every feature must keep working with no API key. What is planned next, with the reasons and constraints, is in [docs/ROADMAP.md](https://github.com/araaking/ingatan0-mem/blob/main/docs/ROADMAP.md).

<a id="en-troubleshooting"></a>

### Troubleshooting

| Symptom | What to try |
|---|---|
| `ingatan doctor` fails on FTS5, trigram or secure-delete | Use a Python build with SQLite 3.42 or newer. |
| The server exits with a config message | Run `ingatan init`, or set `INGATAN_BUSINESS` and `INGATAN_AGENT`. |
| Hooks capture nothing | Look at `capture-errors.log` in the data folder. Hooks stay silent on failure by design. |
| `ingatan doctor` or an agent reports a damaged database | Stop every server, run `ingatan repair` to see what can be saved, then `ingatan repair --apply`. Or restore a backup: `ingatan restore FOLDER`. Both keep a raw copy of the damaged files first. |
| `forget` reports a pending scrub | The fact is already deleted. Close other Ingatan processes, then run `ingatan gc` to finish the byte scrub. |
| The `ingatan` command is not found after `uv tool install` | uv's tool folder is not on `PATH`: run `uv tool update-shell` and open a new terminal. |
| `ingatan doctor` fails on embeddings | Run the command it names: `pip install numpy onnxruntime sentencepiece` in the environment Ingatan runs in (for `uv tool`: reinstall with `--with numpy --with onnxruntime --with sentencepiece`), or `ingatan embeddings pull`. Until then recall keeps working on FTS5 alone. |
| After an upgrade, semantic search no longer finds older facts | Vectors made by another model are ignored. Run `ingatan reindex`. |

<a id="en-license"></a>

### License and credits

Apache-2.0, see [LICENSE](https://github.com/araaking/ingatan0-mem/blob/main/LICENSE).

The mapping of capture and injection onto each agent's hooks (Claude Code hooks, the Hermes memory-provider interface) was worked out with claude-mem as a reference, in particular its Hermes plugin. Thank you to its authors.

<div align="right"><a href="#ingatan">Back to top</a></div>
