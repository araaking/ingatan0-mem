# Ingatan eval report

Date: 2026-12-25  
Result: 110 scenarios: 108 pass, 0 fail, 2 xfail, 0 xpass, 0 skipped  
Embeddings: local (xenova/multilingual-e5-small)  
Network attempts during the run: 0

## Metrics

| Metric | Value | Target |
|---|---|---|
| recall@5 | 99.2% (126 checks) | over 80% |
| shown@5 | 99.2% (126 checks) | equal to recall@5 |
| hit@1 | 95.2% (126 checks) | higher is better |
| MRR@10 | 0.871 (126 checks) | higher is better |
| stale rate | 0.0% (159 recall checks) | under 5% |
| leak rate | 0.0% (0 of 271 results) | 0 |
| tokens per brief | mean 88, max 256 (26 briefs) | about 1,000 |
| tokens per recall | mean 115 (159 recalls) | reported |
| recall time | p50 8.5 ms, p95 13.3 ms | reported (machine-dependent) |

## Per-category metrics

| Category | Checks | recall@5 | hit@1 | MRR@10 |
|---|---|---|---|---|
| accent | 1 | 100.0% | 100.0% | 1.000 |
| brief | 4 | 100.0% | 100.0% | 1.000 |
| conflict | 18 | 100.0% | 100.0% | 0.800 |
| dedupe | 2 | 100.0% | 100.0% | 0.750 |
| filter | 1 | 100.0% | 100.0% | 1.000 |
| forget | 3 | 100.0% | 100.0% | 1.000 |
| graph | 5 | 100.0% | 100.0% | 0.812 |
| inflection | 10 | 100.0% | 90.0% | 0.933 |
| leak-agent | 4 | 100.0% | 100.0% | 1.000 |
| leak-business | 4 | 100.0% | 100.0% | 1.000 |
| literal | 4 | 100.0% | 100.0% | 1.000 |
| multisession | 2 | 100.0% | 100.0% | 0.708 |
| noise | 2 | 100.0% | 100.0% | 1.000 |
| paraphrase | 2 | 50.0% | 50.0% | 0.500 |
| partial-word | 4 | 100.0% | 75.0% | 0.875 |
| proposal | 6 | 100.0% | 50.0% | 0.750 |
| ranking | 5 | 100.0% | 100.0% | 0.812 |
| retract | 2 | 100.0% | 100.0% | 1.000 |
| semantic | 2 | 100.0% | 100.0% | 0.750 |
| stale | 9 | 100.0% | 100.0% | 1.000 |
| stale-files | 9 | 100.0% | 100.0% | 1.000 |
| supersede | 5 | 100.0% | 100.0% | 0.917 |
| temporal | 9 | 100.0% | 100.0% | 0.789 |
| usage | 13 | 100.0% | 100.0% | 0.933 |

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
| brief-06-pins-di-atas-batas | brief | pattern | PASS |  |
| brief-07-koreksi-pengguna | brief | pattern | PASS |  |
| brief-08-aturan-tidak-kedaluwarsa | brief | pattern | PASS |  |
| brief-incident-01-fakta-stabil-prioritas-cold-start | brief | incident | PASS |  |
| brief-incident-02-check-first-tidak-menggusur-fakta-inti | brief | incident | PASS |  |
| conflict-01-fakta-mirip-ditandai | conflict | pattern | PASS |  |
| conflict-02-confirm-dengan-id-menyelesaikan | conflict | pattern | PASS |  |
| conflict-03-nilai-berubah-tetap-tersimpan | conflict | pattern | PASS |  |
| conflict-04-tanpa-entitas-angka-berubah | conflict | pattern | PASS |  |
| conflict-05-tanpa-entitas-subjek-beda-bukan-konflik | conflict | pattern | PASS |  |
| conflict-06-tanpa-entitas-tanpa-angka-bukan-konflik | conflict | pattern | PASS |  |
| conflict-07-teks-sama-entitas-berbeda | conflict | pattern | PASS |  |
| conflict-08-ejaan-entitas-berbeda | conflict | pattern | PASS |  |
| conflict-08-tanggal-dengan-dan-tanpa-tahun | conflict | pattern | PASS |  |
| conflict-09-slot-tiga-nilai | conflict | pattern | PASS |  |
| conflict-10-konsolidasi-bersihkan-toko | conflict | pattern | PASS |  |
| conflict-12-idf-veto | conflict | pattern | PASS |  |
| conflict-incident-01-entitas-umum-tidak-konflik | conflict | incident | PASS |  |
| conflict-incident-02-snapshot-beda-tanggal-tidak-konflik | conflict | incident | PASS |  |
| dedupe-01-duplikat-teks-sama | dedupe | pattern | PASS |  |
| dedupe-02-kembar-entitas-beda | dedupe | pattern | PASS |  |
| filter-01-aturan-ongkir-di-bawah-banyak-tarif | filter | pattern | PASS |  |
| forget-01-fakta-agen-sendiri | forget | pattern | PASS |  |
| forget-02-fakta-bisnis-tidak-bisa-dihapus-agen | forget | pattern | PASS |  |
| forget-03-fakta-bisnis-dihapus-oleh-user | forget | pattern | PASS |  |
| gap-01-kata-tanpa-fakta-disebut | usage | pattern | PASS |  |
| gap-02-fakta-agen-lain-sama-dengan-tidak-ada | leak-agent | pattern | PASS |  |
| graph-01-dua-lompatan | graph | pattern | XFAIL | step 6 (recall): query 'pesanan besar minggu ini': expected among the related facts: vendor_cetak; related was vendor_tutup[valid] (+1) |
| graph-02-derived-check-first | graph | pattern | PASS |  |
| graph-03-entity-bridge-id | graph | pattern | PASS |  |
| graph-04-entity-bridge-en | graph | pattern | PASS |  |
| graph-05-superhub-guard | graph | pattern | PASS |  |
| graph-06-auto-entity-dialogue | graph | pattern | PASS |  |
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
| leak-agent-04-konsolidasi-privat | leak-agent | pattern | PASS |  |
| leak-business-01-fakta-bisnis-lain-tidak-terlihat | leak-business | pattern | PASS |  |
| leak-business-02-fakta-global-terlihat-di-semua-bisnis | leak-business | pattern | PASS |  |
| leak-business-03-brief-dan-hitungan-proposal-bisnis-lain | leak-business | pattern | PASS |  |
| leak-business-04-nama-agen-sama-di-bisnis-berbeda | leak-business | pattern | PASS |  |
| literal-01-error-code | literal | pattern | PASS |  |
| literal-02-camel-case | literal | pattern | PASS |  |
| literal-03-file-path | literal | pattern | PASS |  |
| literal-04-quoted-phrase | literal | pattern | PASS |  |
| miss-01-fakta-disimpan-setelah-pencarian-gagal | usage | pattern | PASS |  |
| miss-02-found-by-a-second-wording | usage | pattern | PASS |  |
| multisession-01-ringkasan-3-sesi | multisession | pattern | PASS |  |
| multisession-02-neighbor-turn | multisession | pattern | PASS |  |
| noise-01-pertanyaan-di-luar-topik-tanpa-hasil | noise | pattern | PASS |  |
| noise-incident-01-tabrakan-satu-kata-di-luar-topik | noise | incident | PASS |  |
| paraphrase-01-jam-tutup-operasional | paraphrase | pattern | PASS |  |
| paraphrase-02-pengiriman-luar-kota | paraphrase | pattern | XFAIL | step 2 (recall): query 'ekspedisi pengiriman luar kota': expected in top 5: f1; top 5 was nothing |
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
| ranking-03-multi-facet-perbandingan | ranking | pattern | PASS |  |
| ranking-04-proper-noun-dan-bigram | ranking | pattern | PASS |  |
| ranking-05-dialog-user-chunk-note | ranking | pattern | PASS |  |
| retract-01-nilai-salah-kembali | retract | pattern | PASS |  |
| retract-02-supersede-fakta-pribadi-yang-pernah-ditarik | retract | pattern | PASS |  |
| semantic-01-konflik-entitas-sama-kata-berbeda | semantic | pattern | PASS |  |
| stale-01-ongkir-lewat-31-hari | stale | pattern | PASS |  |
| stale-02-jadwal-review-eksplisit | stale | pattern | PASS |  |
| stale-03-confirm-valid-lagi | stale | pattern | PASS |  |
| stale-04-fakta-stabil-tidak-basi | stale | pattern | PASS |  |
| stale-file-01-nilai-berubah | stale-files | pattern | PASS |  |
| stale-file-02-perubahan-lain-tidak-menandai | stale-files | pattern | PASS |  |
| stale-file-03-berkas-dihapus | stale-files | pattern | PASS |  |
| stale-file-04-fungsi-diganti-nama | stale-files | pattern | PASS |  |
| supersede-01-harga-lama-tidak-muncul | supersede | pattern | PASS |  |
| supersede-02-rantai-tiga-versi | supersede | pattern | PASS |  |
| supersede-03-riwayat-dengan-include-closed | supersede | pattern | PASS |  |
| supersede-04-koreksi-berbeda-kata-tetap-ditemukan | supersede | pattern | PASS |  |
| temporal-01-bulan-lalu | temporal | pattern | PASS |  |
| temporal-02-between-filter | temporal | pattern | PASS |  |
| temporal-03-hari-dan-pertama-kali | temporal | pattern | PASS |  |
| temporal-04-kemarin-anchor | temporal | pattern | PASS |  |
| temporal-05-urutan-kronologis | temporal | pattern | PASS |  |
| temporal-06-rencana-masa-depan | temporal | pattern | PASS |  |
| temporal-07-selisih-hari-en | temporal | pattern | PASS |  |
| usage-01-fakta-populer-yang-salah | usage | pattern | PASS |  |
| usage-02-pemakaian-memecah-seri | usage | pattern | PASS |  |
| usage-03-umpan-balik-fakta | usage | pattern | PASS |  |
| usage-incident-01-fakta-baru-kalah-ranking-entitas-umum | usage | incident | PASS |  |

## Expected failures (xfail)

### graph-01-dua-lompatan (XFAIL)

Reason: Dengan model E5 lokal, 'Kaos sablon dicetak oleh toko-b.' mendapat kemiripan 0,84 dengan pertanyaan 'pesanan besar minggu ini', di atas recall_floor 0,83, jadi muncul sebagai hasil langsung (lewat makna), bukan hanya sebagai fakta terkait. Ini batas E5 yang dicatat di docs/EMBEDDINGS.md (fakta yang tidak sejalan pun skornya tinggi); recall_floor hanya boleh diubah dengan angka dari scripts/calibrate_embeddings.py. Tanpa model skenario ini lulus.

- step 6 (recall): query 'pesanan besar minggu ini': expected among the related facts: vendor_cetak; related was vendor_tutup[valid]
- step 6 (recall): query 'pesanan besar minggu ini': vendor_cetak must not be returned, but it was (pesanan[valid], vendor_cetak[valid])

### paraphrase-02-pengiriman-luar-kota (XFAIL)

Reason: Model E5 lokal bawaan memberi pasangan ini kemiripan 0,815, di bawah recall_floor 0,83 miliknya (diukur 2026-12-06), jadi fakta tidak ditemukan lewat makna. recall_floor hanya boleh diubah dengan angka dari scripts/calibrate_embeddings.py. Tanpa model skenario ini juga gagal sesuai harapan (xfail).

- step 2 (recall): query 'ekspedisi pengiriman luar kota': expected in top 5: f1; top 5 was nothing

## Briefs measured

| Scenario | Caller | Tokens | Budget |
|---|---|---|---|
| brief-01-check-first-terpisah | tokoku/asisten | 157 | 1000 |
| brief-02-confirm-keluar-dari-check-first | tokoku/asisten | 108 | 1000 |
| brief-02-confirm-keluar-dari-check-first | tokoku/asisten | 58 | 1000 |
| brief-03-anggaran-token-dan-pemangkasan | tokoku/asisten | 256 | 300 |
| brief-04-urutan-bagian-global-bisnis-agen | tokoku/seo-agent | 119 | 1000 |
| brief-05-satu-fakta-sangat-panjang-tidak-mengosongkan-brief | tokoku/asisten | 195 | 300 |
| brief-06-pins-di-atas-batas | tokoku/asisten | 96 | 1000 |
| brief-08-aturan-tidak-kedaluwarsa | tokoku/asisten | 149 | 1000 |
| brief-incident-01-fakta-stabil-prioritas-cold-start | proyekku/asisten | 96 | 120 |
| brief-incident-02-check-first-tidak-menggusur-fakta-inti | proyekku/asisten | 168 | 250 |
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
| stale-file-01-nilai-berubah | proyekku/asisten | 109 | 1000 |
| supersede-02-rantai-tiga-versi | tokoku/penulis | 58 | 1000 |
