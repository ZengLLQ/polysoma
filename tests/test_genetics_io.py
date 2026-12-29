"""Tests for codon genetics, wobble pairing metrics, and FASTA/GFF3/JSON I/O."""

from __future__ import annotations

from pathlib import Path

import pytest

from polysoma.genetics import (
    AA_TO_CODONS,
    GENETIC_CODE,
    codon_elongation_rates,
    compute_cai,
    compute_codon_metrics,
    compute_dicodon_cps,
    compute_enc,
    compute_rscu,
    compute_tai,
    generate_synthetic_transcriptome,
    normalize_rna,
    reverse_complement_rna,
    translate_rna,
    verify_amino_acid_identity,
)
from polysoma.io_formats import (
    export_csv,
    export_json,
    read_fasta,
    read_gff3_cds,
    simulate_riboseq_dataset,
    write_fasta,
    write_gff3,
)


def test_normalize_and_reverse_complement() -> None:
    assert normalize_rna("atg cgt\naaa") == "AUGCGUAAA"
    assert reverse_complement_rna("AUGCGA") == "UCGCAU"
    with pytest.raises(ValueError):
        normalize_rna("AUGXAA")


def test_genetic_code_translation_and_identity() -> None:
    seq_a = "AUGUUUUUAUGGUAA"
    seq_b = "AUGUUCCUGUGGUAG"
    assert translate_rna(seq_a, stop_at_first=True) == "MFLW"
    assert translate_rna(seq_b, stop_at_first=True) == "MFLW"
    assert verify_amino_acid_identity(seq_a[:-3], seq_b[:-3])
    assert len(GENETIC_CODE) == 64
    assert len(AA_TO_CODONS["L"]) == 6


def test_codon_bias_metrics_bounds_and_ordering() -> None:
    opt_seq = "AUG" + "CUGAAGAUCGUGGGCACC" * 6
    rare_seq = "AUG" + "UUAAAAAUAGUA" * 9
    assert compute_cai(opt_seq) > compute_cai(rare_seq)
    assert compute_tai(opt_seq) > compute_tai(rare_seq)
    enc_opt = compute_enc(opt_seq)
    assert 20.0 <= enc_opt <= 61.0
    rscu = compute_rscu(opt_seq)
    assert rscu["CUG"] > rscu["UUA"]
    cps = compute_dicodon_cps("AUGCGACGA" * 4)
    assert cps < compute_dicodon_cps(opt_seq)
    metrics = compute_codon_metrics(opt_seq)
    assert 0.0 <= metrics.gc_content <= 1.0
    assert 0.0 <= metrics.uridine_fraction <= 1.0
    rates = codon_elongation_rates("AUGCGACUG", stall_positions={1: 0.2})
    assert rates[1] < rates[2]


def test_synthetic_transcriptome_archetypes() -> None:
    txs = generate_synthetic_transcriptome(n_genes=24, seed=3)
    cats = {tx.category for tx in txs}
    assert {"isr_target", "protein_coding", "stalled", "uorf_bearing", "lncrna"} <= cats
    atf4 = next(t for t in txs if t.gene_symbol == "ATF4_SYN")
    assert "uorf_span" in atf4.metadata
    assert atf4.cds_sequence.startswith("AUG")
    assert atf4.cds_sequence[-3:] in {"UAA", "UAG", "UGA"}


def test_fasta_gff3_and_json_roundtrip(tmp_path: Path) -> None:
    txs = generate_synthetic_transcriptome(n_genes=6, seed=5)
    fa = tmp_path / "tx.fa.gz"
    gff = tmp_path / "tx.gff3"
    js = tmp_path / "out.json"
    cs = tmp_path / "out.csv"

    write_fasta(txs, fa)
    read_back = read_fasta(fa)
    assert read_back[txs[0].transcript_id] == txs[0].sequence

    write_gff3(txs, gff)
    spans = read_gff3_cds(gff)
    assert spans[txs[0].transcript_id] == (txs[0].cds_start, txs[0].cds_end)

    export_json({"count": len(txs), "ok": True}, js)
    assert '"count": 6' in js.read_text(encoding="ascii")

    export_csv([{"id": "a", "val": 1.5}, {"id": "b", "val": 2.5}], cs)
    assert len(cs.read_text(encoding="ascii").strip().splitlines()) == 3


def test_riboseq_dataset_simulator_structure() -> None:
    ds = simulate_riboseq_dataset(n_replicates=2, reads_per_sample=2500, seed=11)
    assert len(ds.samples) == 4
    assert len(ds.reads) > 5000
    assert len(ds.true_stalls) >= 2
    assert all(26 <= r.length <= 32 for r in ds.reads)
