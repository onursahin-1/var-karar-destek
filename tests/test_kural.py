"""Kural modülü testleri (#17). Örnek metin testler için yazılmış kısa bir taslaktır,
resmî kural metni değildir."""

from __future__ import annotations

from faul_analizi.rules import metin, retrieval
from faul_analizi.rules.retrieval import KuralDizini, normalize, sorgu_metni, tokenize

ORNEK = """
KURAL 11 - OFSAYT

1. Ofsayt pozisyonu
Oyuncunun ofsayt pozisyonunda bulunması tek başına ihlal değildir.

KURAL 12 - FAULLER VE KÖTÜ DAVRANIŞLAR

1. Direkt serbest vuruş
Bir oyuncu rakibe dikkatsiz, pervasız ya da aşırı güç kullanarak çelme takar,
tekme atar, iter veya müdahale ederse direkt serbest vuruş verilir.

Rakibi tutan ya da topa el veya kol ile kasıtlı dokunan oyuncu için de direkt
serbest vuruş verilir.

2. Endirekt serbest vuruş
Tehlikeli biçimde oynayan ya da rakibin ilerlemesini temas olmadan engelleyen
oyuncu için endirekt serbest vuruş verilir.

3. Disiplin yaptırımları
Pervasız müdahale ihtar (sarı kart) gerektirir. Hakemi aldatma girişimi, örneğin
faul yapılmış gibi yere düşme, sportmenliğe aykırı davranıştır ve ihtar gerektirir.

Aşırı güç kullanılarak yapılan ve rakibin güvenliğini tehlikeye atan müdahale
ciddi faul sayılır; oyuncu oyundan ihraç edilir (kırmızı kart). Rakibe dirsek
vurmak şiddetli harekettir ve oyundan ihraç gerektirir.
"""


def test_normalize_turkce():
    assert normalize("İHTAR ışık Şut") == "ihtar isik sut"
    assert tokenize("müdahalesi müdahalede")[0] == tokenize("müdahale")[0]
    assert "ve" not in tokenize("tutma ve itme")


def test_parcala_kural_ve_bolumler():
    parcalar = metin.parcala(ORNEK, "ORNEK", kural=12, max_kelime=40)
    maddeler = {p.article for p in parcalar}
    assert maddeler == {
        "Kural 12 › 1. Direkt serbest vuruş",
        "Kural 12 › 2. Endirekt serbest vuruş",
        "Kural 12 › 3. Disiplin yaptırımları",
    }
    assert all(len(p.text.split()) <= 40 for p in parcalar)
    disiplin = [p for p in parcalar if p.article.endswith("yaptırımları")]
    assert len(disiplin) == 2  # 40 kelime sınırı iki parçaya böler
    assert disiplin[0].chunk_id.endswith("-p1") and disiplin[1].chunk_id.endswith("-p2")
    # cümle gibi biten numaralı satır başlık sayılmaz
    assert not metin._baslik_mi("1. Oyuncu topu elle oynarsa direkt serbest vuruş verilir.")


PDF_GIBI = "\f".join(
    [
        # sayfa 1: başka kural, içinde Kural 12'ye cümle içi atıf
        "40Oyun Kuralları 202 6/2 7 | Kural 5 | Hakem\n1. Hakemin yetkisi\n"
        "Kural 12.4 ve VAR protokolü hakeme yol gösterir.\n40",
        # sayfa 2: Kural 12 başlangıcı; başlık parça parça, paragraf boşluksuz
        "12\nKural\n12\n113Oyun Kuralları 202 6/2 7 | Kural 12 | Faul ve Fena Hareketler\n"
        "1. Direkt Serbest Vuruş\n"
        + " ".join(f"Cümle {i} rakibe pervasız müdahale anlatır." for i in range(30))
        + "\n113",
        # sayfa 3: aynı bölüm sürer, sonra yeni bölüm; bozuk fi bağ harfi
        "114Oyun Kuralları 202 6/2 7 | Kural 12 | Faul ve Fena Hareketler\n"
        "Rakibe \ufffdiziksel temas devam eder.\n4. Disiplin Cezaları\n"
        "Pervasız müdahale ihtar gerektirir. • Aşırı güç ihraç gerektirir.",
        # sayfa 4: değişiklik özeti, kural numarasız başlık
        "150Oyun Kuralları 202 6/2 7 | Kural Değişiklikleri\nKural 12 – Faul ve Fena Hareketler\n"
        "4. Disiplin cezaları\nAçıklama metni.",
    ]
)


def test_pdf_sayfa_basliklari():
    parcalar = metin.parcala(PDF_GIBI.replace("\ufffd", "f"), "TFF", kural=12, max_kelime=60)
    maddeler = sorted({p.article for p in parcalar})
    assert maddeler == [
        "Kural 12 › 1. Direkt Serbest Vuruş",
        "Kural 12 › 4. Disiplin Cezaları",
    ]
    direkt = [p for p in parcalar if "Direkt" in p.article]
    assert len(direkt) >= 4 and all(len(p.text.split()) <= 60 for p in direkt)
    assert "fiziksel" in direkt[-1].text  # sayfa 3'teki devam aynı bölümde
    assert not any("Oyun Kuralları" in p.text or "113" in p.text.split() for p in parcalar)
    hepsi = metin.parcala(PDF_GIBI, "TFF")
    assert {p.article.split(" › ")[0] for p in hepsi} == {"Kural 5", "Kural 12"}


def test_bag_harfi_onarimi(tmp_path):
    f = tmp_path / "k.txt"
    f.write_text("\ufffdiziksel \ufb01ziksel", encoding="utf-8")
    assert metin.metni_oku(f) == "fiziksel fiziksel"


def test_cumle_ici_atif_kural_baslatmaz():
    assert metin.KURAL_RE.match("Kural 12 – Faul ve Fena Hareketler")
    assert metin.KURAL_RE.match("KURAL 12")
    assert not metin.KURAL_RE.match("Kural 12.4 ve VAR protokolünde")
    assert not metin.KURAL_RE.match("Kural 12’yi (Faul ve Fena Hareketler) dikkate")


def test_tum_kurallar_ve_kayit(tmp_path):
    parcalar = metin.parcala(ORNEK, "ORNEK")
    assert any(p.article.startswith("Kural 11") for p in parcalar)
    f = tmp_path / "p.jsonl"
    metin.kaydet(parcalar, f)
    assert metin.yukle(f) == parcalar


def _dizin():
    return KuralDizini(metin.parcala(ORNEK, "ORNEK", kural=12, max_kelime=40))


def test_oneri_karara_gore():
    d = _dizin()
    kirmizi = [c.article for c in retrieval.oner(d, {"tur": "elbowing", "karar": "offence_red"})]
    assert kirmizi[0] == "Kural 12 › 3. Disiplin yaptırımları"
    serbest = retrieval.oner(d, {"tur": "holding", "karar": "offence_no_card"})
    assert serbest[0].article == "Kural 12 › 1. Direkt serbest vuruş"
    assert retrieval.oner(d, {"tur": "tackling", "karar": "no_offence"}) == []


def test_ara_maddeleri_tekillestirir():
    sonuc = _dizin().ara("direkt serbest vuruş ihtar", k=3)
    maddeler = [c.article for c, _ in sonuc]
    assert len(maddeler) == len(set(maddeler))


def test_degerlendir():
    ciftler = [
        {"tur": "elbowing", "karar": "offence_red", "beklenen": ["Kural 12 › 3."]},
        {"tur": "holding", "karar": "offence_no_card", "beklenen": ["Kural 12 › 1."]},
        {"sorgu": "ofsayt", "tur": "", "karar": "", "beklenen": ["Kural 11"]},
    ]
    r = retrieval.degerlendir(_dizin(), ciftler)
    assert r["n"] == 3 and abs(r["top3_isabet"] - 2 / 3) < 1e-9


def test_sorgu_metni_ve_top_k():
    assert "dirsek" in sorgu_metni("elbowing", "offence_red")
    chunks = metin.parcala(ORNEK, "ORNEK", kural=12)
    assert retrieval.top_k("tehlikeli oynama", chunks, k=1)[0].article.endswith(
        "Endirekt serbest vuruş"
    )


def test_cli(tmp_path, capsys):
    txt = tmp_path / "k.txt"
    txt.write_text(ORNEK, encoding="utf-8")
    out = tmp_path / "p.jsonl"
    assert metin.main(["--girdi", str(txt), "--kural", "12", "--cikti", str(out)]) == 0
    assert (
        retrieval.main(["--parcalar", str(out), "--tur", "dive", "--karar", "offence_yellow"]) == 0
    )
    assert "Disiplin" in capsys.readouterr().out


def test_oneri_elle_oynama_kapsam_disi():
    d = _dizin()
    # Kapsam dışı tahmin: karar "faul değil" olsa bile elle oynama maddesi önerilir
    tahmin = {"tur": "challenge", "kural_tur": "handball", "karar": "no_offence"}
    oneriler = retrieval.oner(d, tahmin)
    assert oneriler and oneriler[0].article == "Kural 12 › 1. Direkt serbest vuruş"
    assert "el veya kol" in oneriler[0].text
