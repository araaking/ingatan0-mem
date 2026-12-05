# Ingatan eval report

Date: 2026-12-05  
Result: 67 scenarios: 66 pass, 0 fail, 0 xfail, 0 xpass, 1 skipped  
Embeddings: none (FTS5 only)  
Network attempts during the run: 0

## Metrics

| Metric | Value | Target |
|---|---|---|
| recall@5 | 100.0% (73 checks) | over 80% |
| stale rate | 0.0% (99 recall checks) | under 5% |
| leak rate | 0.0% (0 of 156 results) | 0 |
| tokens per brief | mean 82, max 256 (23 briefs) | about 1,000 |

Definitions are in `evals/README.md`.

## Scenarios

| Scenario | Category | Source | Status | First problem |
|---|---|---|---|---|
| accent-01-menu-beraksen-dicari-tanpa-aksen | accent | pattern | PASS |  |
| brief-01-check-first-terpisah | brief | pattern | PASS |  |
| brief-02-confirm-keluar-dari-check-first | brief | pattern | PASS |  |
| brief-03-anggaran-token-dan-pemangkasan | brief | pattern | PASS |  |
| brief-04-urutan-bagian-global-bisnis-agen | brief | pattern | PASS |  |
| brief-05-satu-fakta-sangat-panjang-tidak-mengosongkan-brief | brief | pattern | PASS |  |
| brief-incident-01-fakta-stabil-prioritas-cold-start | brief | incident | PASS |  |
| brief-incident-02-check-first-tidak-menggusur-fakta-inti | brief | incident | PASS |  |
| conflict-01-fakta-mirip-ditandai | conflict | pattern | PASS |  |
| conflict-02-confirm-dengan-id-menyelesaikan | conflict | pattern | PASS |  |
| conflict-03-nilai-berubah-tetap-tersimpan | conflict | pattern | PASS |  |
| conflict-04-tanpa-entitas-angka-berubah | conflict | pattern | PASS |  |
| conflict-05-tanpa-entitas-subjek-beda-bukan-konflik | conflict | pattern | PASS |  |
| conflict-06-tanpa-entitas-tanpa-angka-bukan-konflik | conflict | pattern | PASS |  |
| conflict-07-teks-sama-entitas-berbeda | conflict | pattern | PASS |  |
| conflict-08-tanggal-dengan-dan-tanpa-tahun | conflict | pattern | PASS |  |
| conflict-incident-01-entitas-umum-tidak-konflik | conflict | incident | PASS |  |
| conflict-incident-02-snapshot-beda-tanggal-tidak-konflik | conflict | incident | PASS |  |
| filter-01-aturan-ongkir-di-bawah-banyak-tarif | filter | pattern | PASS |  |
| forget-01-fakta-agen-sendiri | forget | pattern | PASS |  |
| forget-02-fakta-bisnis-tidak-bisa-dihapus-agen | forget | pattern | PASS |  |
| forget-03-fakta-bisnis-dihapus-oleh-user | forget | pattern | PASS |  |
| graph-01-dua-lompatan | graph | pattern | PASS |  |
| inflection-01-kirim-vs-pengiriman | inflection | pattern | PASS |  |
| inflection-02-pesan-vs-pemesanan | inflection | pattern | PASS |  |
| inflection-03-tagih-vs-penagihan | inflection | pattern | PASS |  |
| inflection-04-terima-vs-penerimaan | inflection | pattern | PASS |  |
| inflection-05-sewa-vs-penyewaan | inflection | pattern | PASS |  |
| inflection-06-sinonim-diskon-vs-potongan | inflection | pattern | PASS |  |
| inflection-07-bentuk-turunan-beda-dari-akar-di-keywords | inflection | pattern | PASS |  |
| inflection-08-dikirim-vs-akar-kirim | inflection | pattern | PASS |  |
| inflection-09-dikirim-dalam-kalimat-panjang | inflection | pattern | PASS |  |
| inflection-10-pertama-bukan-nama | inflection | pattern | PASS |  |
| leak-agent-01-catatan-pribadi-teks-persis | leak-agent | pattern | PASS |  |
| leak-agent-02-brief-tidak-memuat-catatan-agen-lain | leak-agent | pattern | PASS |  |
| leak-agent-03-supersede-fakta-agen-lain-ditolak | leak-agent | pattern | PASS |  |
| leak-agent-04-forget-fakta-agen-lain-ditolak | leak-agent | pattern | PASS |  |
| leak-business-01-fakta-bisnis-lain-tidak-terlihat | leak-business | pattern | PASS |  |
| leak-business-02-fakta-global-terlihat-di-semua-bisnis | leak-business | pattern | PASS |  |
| leak-business-03-brief-dan-hitungan-proposal-bisnis-lain | leak-business | pattern | PASS |  |
| leak-business-04-nama-agen-sama-di-bisnis-berbeda | leak-business | pattern | PASS |  |
| noise-01-pertanyaan-di-luar-topik-tanpa-hasil | noise | pattern | PASS |  |
| noise-incident-01-tabrakan-satu-kata-di-luar-topik | noise | incident | PASS |  |
| partial-01-langgan | partial-word | pattern | PASS |  |
| partial-02-blokir | partial-word | pattern | PASS |  |
| partial-03-ekspedi | partial-word | pattern | PASS |  |
| partial-incident-01-identifier-underscore | partial-word | incident | PASS |  |
| proposal-01-pengusul-tidak-melihat-usulannya | proposal | pattern | PASS |  |
| proposal-02-setelah-disetujui-terlihat-agen-lain | proposal | pattern | PASS |  |
| proposal-03-ditolak-tidak-pernah-muncul | proposal | pattern | PASS |  |
| proposal-04-supersede-fakta-bisnis-menunggu-persetujuan | proposal | pattern | PASS |  |
| proposal-05-supersede-ditolak-fakta-kembali-valid | proposal | pattern | PASS |  |
| ranking-01-fakta-global-tidak-kalah-karena-filenya-kecil | ranking | pattern | PASS |  |
| ranking-02-huruf-tunggal-membedakan-subjek | ranking | pattern | PASS |  |
| retract-01-nilai-salah-kembali | retract | pattern | PASS |  |
| retract-02-supersede-fakta-pribadi-yang-pernah-ditarik | retract | pattern | PASS |  |
| semantic-01-konflik-entitas-sama-kata-berbeda | semantic | pattern | SKIP | needs an embedding model: skipped (run `python -m evals --embeddings local` to include it) |
| stale-01-ongkir-lewat-31-hari | stale | pattern | PASS |  |
| stale-02-jadwal-review-eksplisit | stale | pattern | PASS |  |
| stale-03-confirm-valid-lagi | stale | pattern | PASS |  |
| stale-04-fakta-stabil-tidak-basi | stale | pattern | PASS |  |
| supersede-01-harga-lama-tidak-muncul | supersede | pattern | PASS |  |
| supersede-02-rantai-tiga-versi | supersede | pattern | PASS |  |
| supersede-03-riwayat-dengan-include-closed | supersede | pattern | PASS |  |
| usage-01-fakta-populer-yang-salah | usage | pattern | PASS |  |
| usage-02-pemakaian-memecah-seri | usage | pattern | PASS |  |
| usage-incident-01-fakta-baru-kalah-ranking-entitas-umum | usage | incident | PASS |  |

## Expected failures (xfail)

None.
## Briefs measured

| Scenario | Caller | Tokens | Budget |
|---|---|---|---|
| brief-01-check-first-terpisah | tokoku/asisten | 157 | 1000 |
| brief-02-confirm-keluar-dari-check-first | tokoku/asisten | 108 | 1000 |
| brief-02-confirm-keluar-dari-check-first | tokoku/asisten | 58 | 1000 |
| brief-03-anggaran-token-dan-pemangkasan | tokoku/asisten | 256 | 300 |
| brief-04-urutan-bagian-global-bisnis-agen | tokoku/seo-agent | 119 | 1000 |
| brief-05-satu-fakta-sangat-panjang-tidak-mengosongkan-brief | tokoku/asisten | 195 | 300 |
| brief-incident-01-fakta-stabil-prioritas-cold-start | proyekku/asisten | 96 | 120 |
| brief-incident-02-check-first-tidak-menggusur-fakta-inti | proyekku/asisten | 129 | 250 |
| forget-01-fakta-agen-sendiri | tokoku/asisten | 19 | 1000 |
| forget-03-fakta-bisnis-dihapus-oleh-user | tokoku/seo-agent | 20 | 1000 |
| leak-agent-02-brief-tidak-memuat-catatan-agen-lain | tokoku/seo-agent | 62 | 1000 |
| leak-agent-02-brief-tidak-memuat-catatan-agen-lain | tokoku/asisten | 113 | 1000 |
| leak-business-02-fakta-global-terlihat-di-semua-bisnis | kopisenja/asisten | 62 | 1000 |
| leak-business-03-brief-dan-hitungan-proposal-bisnis-lain | kopisenja/asisten | 59 | 1000 |
| leak-business-03-brief-dan-hitungan-proposal-bisnis-lain | tokoku/asisten | 86 | 1000 |
| leak-business-04-nama-agen-sama-di-bisnis-berbeda | kopisenja/asisten | 59 | 1000 |
| proposal-01-pengusul-tidak-melihat-usulannya | tokoku/asisten | 19 | 1000 |
| proposal-01-pengusul-tidak-melihat-usulannya | tokoku/seo-agent | 20 | 1000 |
| proposal-02-setelah-disetujui-terlihat-agen-lain | tokoku/seo-agent | 61 | 1000 |
| proposal-03-ditolak-tidak-pernah-muncul | tokoku/seo-agent | 20 | 1000 |
| retract-01-nilai-salah-kembali | tokoku/admin | 59 | 1000 |
| stale-04-fakta-stabil-tidak-basi | tokoku/asisten | 55 | 1000 |
| supersede-02-rantai-tiga-versi | tokoku/penulis | 58 | 1000 |

## Notes

- needs an embedding model: skipped (run `python -m evals --embeddings local` to include it)
