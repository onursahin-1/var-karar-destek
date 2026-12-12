"""SoccerNet-v2 maçlarından ek pozisyon bulma ve klip kesme (#42).

İki adım:

1. **Aday listeleri** (``adaylar``): SoccerNet-v2 ``Labels-v2.json`` damgalarından konu başına
   CSV yazar (``labels/adaylar/<konu>.csv``). Listelerde video yok, yalnızca zaman bilgisi
   var; depoya girer. MVFoul ek açıklamaları verilirse her satıra maçın MVFoul bölümü
   (``mvfoul_split``) ve aynı maçta ±10 sn içinde bir MVFoul olayı olup olmadığı
   (``mvfoul_yakin``) yazılır; ``evet`` olan satırlar MVFoul'da zaten var, atlanır.
   ``Labels-cameras.json`` varsa damgaya bağlı tekrar görüntülerinin aralıkları
   (``tekrarlar``) da yazılır. ``Penalty`` ve ``Direct free-kick`` damgaları vuruş
   anıdır; bu satırlarda zaman, vuruşa yol açan faulün anıdır (``vurulan_faul``), vuruş
   anı ``vurus_ms`` sütununda kalır.

2. **Klip kesme** (``kes``): bir aday satırı için maç videosunun damga −3 / +2 sn aralığını
   ``data/soccernet_v2/<maç>/<yarı>_<dk-sn>_aci1.mp4`` olarak keser. ``--tekrar`` ile
   tekrar görüntüleri ``_aci2``, ``_aci3`` … olarak eklenir; inceleme aracı aynı
   pozisyonun açılarını bu adlardan tanır.

Etiketler Hugging Face'teki herkese açık ``SoccerNet/SN-Labels`` deposundan, maç
videoları erişim onayı gerektiren ``SoccerNet/SoccerNet_raw_HQ`` deposundan iner
(SoccerNet paketi ``downloadGame``).
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Konu → SoccerNet-v2 etiketleri (docs/veri-ekleme.md §1)
KONULAR: dict[str, tuple[str, ...]] = {
    "kirmizi_kart": ("Red card", "Yellow->red card"),
    "elle_oynama": ("Penalty", "Direct free-kick"),
    "faul": ("Foul",),
}
#: Kart damgası faulden sonra verilir: tekrar görüntüsü bu kadar önceki bir olaya bağlı olabilir
KART_GERI_MS = 60_000
#: Vuruş damgaları: olayın kendisi değil, faulden sonra kullanılan vuruş
VURUSLAR = ("Penalty", "Direct free-kick")
#: Vuruşa yol açan faul en çok bu kadar önce aranır (ortanca: penaltı 63 sn, serbest vuruş 47 sn)
VURUS_GERI_MS = 150_000
#: Tekrar görüntüsü damgadan en geç bu kadar sonra başlamalı (daha geç olanlar devre arası özetleri)
TEKRAR_ILERI_MS = 90_000
#: Her tekrar parçasından kesilecek en uzun süre. Yayın tekrarlarının çoğu 6 sn'den uzun;
#: faul tekrarın sonlarına denk gelebilir. Eğitim yalnızca temas çevresini okur.
TEKRAR_EN_UZUN_MS = 15_000
SUTUNLAR = [
    "mac",
    "yari",
    "zaman",
    "etiket",
    "mvfoul_split",
    "mvfoul_yakin",
    "konum_ms",
    "gorunurluk",
    "takim",
    "tekrarlar",
]
#: Yalnızca vuruş damgası içeren listelerde (``elle_oynama``) yazılan ek sütun
VURUS_SUTUNU = "vurus_ms"
MVFOUL_SPLIT = {"train": "train", "valid": "val", "test": "test"}
SOCCERNET_V2_DIR = "soccernet_v2"
VIDEO_ADLARI = ("{yari}_720p.mkv", "{yari}_224p.mkv", "{yari}_HQ.mkv", "{yari}.mkv")


def mac_yolu(url: str) -> str:
    """``UrlLocal`` → ``lig/sezon/maç`` (POSIX ayırıcı, baş/son ``/`` yok)."""
    return str(url).replace("\\", "/").strip().strip("/")


def zaman_metni(ms: int) -> str:
    dk, sn = divmod(int(ms) // 1000, 60)
    return f"{dk:02d}:{sn:02d}"


def zaman_ms(metin: str) -> int:
    """``"13:10"`` → 790000."""
    dk, sn = metin.strip().split(":")
    return (int(dk) * 60 + int(sn)) * 1000


# --- MVFoul -----------------------------------------------------------------------------


@dataclass
class MVFoulOlay:
    mac: str
    split: str
    konum_ms: int | None
    yari: int | None


def _yari_ve_konum(action: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """MVFoul olayının yarısı ve canlı yayın klibinin zamanı (ms).

    ``gameTime`` ("1 - 13:10") varsa yarı oradan alınır. Yoksa yarı bilinmez; o zaman
    yakınlık her iki yarıda da aranır (temkinli: kopyayı kaçırmaktansa fazla işaretler).
    """
    yari = None
    gt = str(action.get("gameTime") or "")
    m = re.match(r"\s*([12])\s*-", gt)
    if m:
        yari = int(m.group(1))
    konum = None
    clips = action.get("Clips") or []
    if clips:
        try:
            konum = int(float(clips[0].get("Timestamp")))
        except (TypeError, ValueError):
            konum = None
    return yari, konum


def mvfoul_oku(mvfoul_root: Path) -> list[MVFoulOlay]:
    """``<root>/{train,valid,test}/annotations.json`` içindeki olaylar."""
    olaylar = []
    for klasor, split in MVFOUL_SPLIT.items():
        path = Path(mvfoul_root) / klasor / "annotations.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for action in (data.get("Actions") or {}).values():
            mac = mac_yolu(action.get("UrlLocal") or "")
            if not mac:
                continue
            yari, konum = _yari_ve_konum(action)
            olaylar.append(MVFoulOlay(mac, split, konum, yari))
    return olaylar


def yari_cikar(
    olaylar: list[MVFoulOlay],
    etiketler: Mapping[str, Mapping[str, Any]],
    pencere_ms: int = 3000,
) -> int:
    """MVFoul'da yarı bilgisi yok; olayın yarısını SoccerNet-v2 damgalarından çıkarır.

    MVFoul olayları SoccerNet-v2 faul damgalarından üretildi. Canlı yayın klibinin zamanına
    ±``pencere_ms`` içinde faul/kart damgası yalnızca bir yarıda varsa yarı odur. Döndürür:
    yarısı bulunan olay sayısı (yerinde günceller).
    """
    hedef = {"Foul", "Yellow card", "Red card", "Yellow->red card", "Penalty", "Direct free-kick"}
    konumlar: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for mac, data in etiketler.items():
        for a in data.get("annotations", []):
            if a.get("label") in hedef:
                try:
                    konumlar[mac].append(_yari_konum(a))
                except (KeyError, ValueError):
                    continue
    bulunan = 0
    for o in olaylar:
        if o.yari is not None or o.konum_ms is None:
            continue
        yarilar = {y for y, t in konumlar.get(o.mac, []) if abs(t - o.konum_ms) <= pencere_ms}
        if len(yarilar) == 1:
            o.yari = yarilar.pop()
            bulunan += 1
    return bulunan


class MVFoulDizini:
    """Maç → bölüm ve maç → olay zamanları."""

    def __init__(self, olaylar: Iterable[MVFoulOlay], yakin_ms: int = 10_000):
        self.split: dict[str, str] = {}
        self.zamanlar: dict[str, list[tuple[int | None, int]]] = defaultdict(list)
        self.yakin_ms = yakin_ms
        for o in olaylar:
            self.split.setdefault(o.mac, o.split)
            if o.konum_ms is not None:
                self.zamanlar[o.mac].append((o.yari, o.konum_ms))

    def yakin_mi(self, mac: str, yari: int, konum_ms: int, once_ms: int | None = None) -> bool:
        """Aynı maçta ``[konum − once_ms, konum + yakin_ms]`` içinde MVFoul olayı var mı.

        ``once_ms`` verilmezse pencere simetriktir (±``yakin_ms``). Kart damgaları faulden
        sonra verildiği için kartlarda ``once_ms = KART_GERI_MS`` kullanılır.
        """
        once = self.yakin_ms if once_ms is None else once_ms
        return any(
            (y is None or y == yari) and konum_ms - once <= t <= konum_ms + self.yakin_ms
            for y, t in self.zamanlar.get(mac, [])
        )


def kart_mi(etiket: str) -> bool:
    """SoccerNet-v2 kart damgası mı (``Red card``, ``Yellow->red card`` …)."""
    return "card" in str(etiket).lower()


# --- SoccerNet-v2 etiketleri ------------------------------------------------------------


def etiket_dosyalari(kok: Path, ad: str = "Labels-v2.json") -> dict[str, Path]:
    """``kok`` altındaki ``<maç>/<ad>`` dosyaları: maç yolu → dosya."""
    kok = Path(kok)
    return {mac_yolu(p.parent.relative_to(kok).as_posix()): p for p in sorted(kok.rglob(ad))}


def _yari_konum(ann: Mapping[str, Any]) -> tuple[int, int]:
    yari = int(str(ann["gameTime"]).split("-")[0].strip())
    konum = int(float(ann.get("position") or zaman_ms(str(ann["gameTime"]).split("-", 1)[1])))
    return yari, konum


def tekrar_araliklari(kameralar: Mapping[str, Any] | None) -> list[dict[str, int]]:
    """``Labels-cameras.json``'dan tekrar parçaları: yarı, başlangıç, bitiş, bağlı olay.

    Bir parça, kamera değişiminden bir sonraki değişime kadar sürer.
    """
    if not kameralar:
        return []
    anns = []
    for a in kameralar.get("annotations", []):
        try:
            yari, konum = _yari_konum(a)
        except (KeyError, ValueError):
            continue
        anns.append((yari, konum, a))
    anns.sort(key=lambda x: (x[0], x[1]))
    out = []
    for i, (yari, konum, a) in enumerate(anns):
        if a.get("replay") != "replay" or not isinstance(a.get("link"), Mapping):
            continue
        link = a["link"]
        try:
            l_yari, l_konum = int(link["half"]), int(float(link["position"]))
        except (KeyError, ValueError, TypeError):
            continue
        son = anns[i + 1][1] if i + 1 < len(anns) and anns[i + 1][0] == yari else konum + 6000
        out.append({"yari": yari, "bas": konum, "son": son, "olay_yari": l_yari, "olay": l_konum})
    return out


def bagli_tekrarlar(
    tekrarlar: list[dict[str, int]], yari: int, konum: int, etiket: str, en_fazla: int = 3
) -> list[tuple[int, int]]:
    """Damgaya bağlı tekrar parçaları (başlangıç, bitiş) ms.

    Kart damgalarında tekrar genellikle öncesindeki faule bağlıdır; bu yüzden kartlarda
    damgadan ``KART_GERI_MS`` öncesine kadar bağlı olaylar da sayılır.
    """
    geri = KART_GERI_MS if "card" in etiket else 2000
    secilen = [
        (t["bas"], t["son"])
        for t in tekrarlar
        if t["olay_yari"] == yari
        and t["yari"] == yari
        and konum - geri <= t["olay"] <= konum + 2000
        and t["olay"] < t["bas"] <= konum + TEKRAR_ILERI_MS
    ]
    return sorted(set(secilen))[:en_fazla]


def vurulan_faul(
    annotations: Iterable[Mapping[str, Any]], vurus: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    """Vuruşa yol açan faul damgası: aynı yarıda vuruştan önceki son ``Foul``.

    Faul en çok ``VURUS_GERI_MS`` önce olmalı ve vuruşu kullanan takımın rakibi yapmış
    olmalı; takım bilgisi uymuyorsa yanlış faule bağlamamak için ``None`` döner.
    """
    yari, konum = _yari_konum(vurus)
    son, son_konum = None, -1
    for a in annotations:
        if a.get("label") != "Foul":
            continue
        f_yari, f_konum = _yari_konum(a)
        if f_yari == yari and konum - VURUS_GERI_MS <= f_konum < konum and f_konum > son_konum:
            son, son_konum = a, f_konum
    if son is None or son.get("team") == vurus.get("team"):
        return None
    return son


def adaylar(
    etiketler: Mapping[str, Mapping[str, Any]],
    konu: str,
    mvfoul: MVFoulDizini | None = None,
    kameralar: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Konunun aday satırları (maç, yarı, zamana göre sıralı).

    Vuruş damgalarında satırın zamanı, görünürlüğü ve tekrarları vuruşa yol açan faule
    aittir. Faul bulunamazsa vuruş anı kalır (``konum_ms == vurus_ms``) ve MVFoul yakınlığı
    ``VURUS_GERI_MS`` öncesine kadar aranır. Aynı faule bağlı ikinci vuruş (ör. tekrarlanan
    penaltı) yazılmaz.
    """
    hedef = set(KONULAR[konu])
    rows = []
    for mac, data in etiketler.items():
        tekrar = tekrar_araliklari((kameralar or {}).get(mac))
        yazilan_fauller: set[tuple[int, int]] = set()
        for a in data.get("annotations", []):
            if a.get("label") not in hedef:
                continue
            yari, konum = _yari_konum(a)
            olay, geri, vurus = a, KART_GERI_MS if kart_mi(a["label"]) else None, None
            if a["label"] in VURUSLAR:
                vurus = konum
                faul = vurulan_faul(data.get("annotations", []), a)
                if faul is None:
                    geri = VURUS_GERI_MS
                else:
                    olay, konum = faul, _yari_konum(faul)[1]
                    if (yari, konum) in yazilan_fauller:
                        continue
                    yazilan_fauller.add((yari, konum))
            row = {
                "mac": mac,
                "yari": str(yari),
                "zaman": zaman_metni(konum),
                "etiket": a["label"],
                "mvfoul_split": mvfoul.split.get(mac, "") if mvfoul else "",
                "mvfoul_yakin": (
                    ("evet" if mvfoul.yakin_mi(mac, yari, konum, geri) else "hayır")
                    if mvfoul
                    else ""
                ),
                "konum_ms": str(konum),
                "gorunurluk": str(olay.get("visibility", "")),
                "takim": str(a.get("team", "")),
                "tekrarlar": ";".join(
                    f"{b}-{s}" for b, s in bagli_tekrarlar(tekrar, yari, konum, olay["label"])
                ),
            }
            if vurus is not None:
                row[VURUS_SUTUNU] = str(vurus)
            rows.append(row)
    rows.sort(key=lambda r: (r["mac"], int(r["yari"]), int(r["konum_ms"])))
    return rows


def csv_yaz(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        ek = [VURUS_SUTUNU] if any(VURUS_SUTUNU in r for r in rows) else []
        w = csv.DictWriter(f, fieldnames=SUTUNLAR + ek, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def csv_oku(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def etiketleri_indir(hedef: Path, dosyalar: tuple[str, ...] = ("Labels-v2.json",)) -> None:
    """Herkese açık ``SoccerNet/SN-Labels`` deposundan etiket dosyalarını indirir."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        "SoccerNet/SN-Labels",
        repo_type="dataset",
        allow_patterns=[f"*/{d}" for d in dosyalar],
        local_dir=str(hedef),
    )


# --- Klip kesme -------------------------------------------------------------------------


def klip_adi(yari: int | str, konum_ms: int, aci: int) -> str:
    dk, sn = divmod(int(konum_ms) // 1000, 60)
    return f"{yari}_{dk:02d}-{sn:02d}_aci{aci}.mp4"


def mac_videosu(video_kok: Path, mac: str, yari: int | str) -> Path | None:
    """Maçın yarı videosu (``1_720p.mkv``, yoksa ``1_224p.mkv`` …)."""
    for ad in VIDEO_ADLARI:
        p = Path(video_kok) / mac / ad.format(yari=yari)
        if p.exists():
            return p
    return None


def video_indir(video_kok: Path, mac: str, yari: int | str, cozunurluk: str = "720p") -> Path:
    """SoccerNet paketiyle yalnızca bu maçın bu yarısını indirir (Hugging Face erişimi gerekir)."""
    from SoccerNet.Downloader import SoccerNetDownloader

    dosya = f"{yari}_{cozunurluk}.mkv"
    SoccerNetDownloader(LocalDirectory=str(video_kok)).downloadGame(mac, files=[dosya])
    path = Path(video_kok) / mac / dosya
    if not path.exists():
        raise FileNotFoundError(
            f"{dosya} inmedi. Hugging Face'te SoccerNet/SoccerNet_raw_HQ için erişim onayı "
            "ve `hf auth login` gerekir (docs/veri-ekleme.md §3)."
        )
    return path


def kes(kaynak: Path, hedef: Path, bas_ms: int, son_ms: int) -> int:
    """Videonun ``[bas_ms, son_ms)`` aralığını H.264 mp4 olarak yazar (PyAV).

    Yalnızca yakındaki anahtar kareye atlanır; tüm yarı çözülmez. Döndürür: kare sayısı.
    """
    from fractions import Fraction

    import av

    hedef.parent.mkdir(parents=True, exist_ok=True)
    bas_ms = max(0, int(bas_ms))
    n = 0
    with av.open(str(kaynak)) as src:
        vs = src.streams.video[0]
        vs.thread_type = "AUTO"
        rate = vs.average_rate or vs.guessed_rate or 25
        tb = vs.time_base
        t0 = vs.start_time or 0
        src.seek(int(max(0.0, bas_ms / 1000 - 2.0) / tb) + t0, stream=vs, backward=True)
        with av.open(str(hedef), "w") as dst:
            out = dst.add_stream("libx264", rate=rate)
            out.pix_fmt = "yuv420p"
            out.options = {"crf": "18", "preset": "veryfast"}
            for frame in src.decode(vs):
                if frame.pts is None:
                    continue
                ms = float((frame.pts - t0) * tb) * 1000
                if ms < bas_ms:
                    continue
                if ms >= son_ms:
                    break
                if n == 0:
                    out.width = frame.width - frame.width % 2
                    out.height = frame.height - frame.height % 2
                img = frame.reformat(width=out.width, height=out.height, format="yuv420p")
                img.pts = n  # kaynak zaman damgaları yerine 0'dan başlayan sıra
                img.time_base = 1 / Fraction(rate)  # PyAV 18'de codec_context.time_base None
                for pkt in out.encode(img):
                    dst.mux(pkt)
                n += 1
            for pkt in out.encode():
                dst.mux(pkt)
    if n == 0:
        hedef.unlink(missing_ok=True)
        raise ValueError(f"{kaynak}: {zaman_metni(bas_ms)} aralığında kare yok")
    return n


def satir_kes(
    row: Mapping[str, str],
    veri: Path,
    *,
    video_kok: Path | None = None,
    once_ms: int = 3000,
    sonra_ms: int = 2000,
    tekrar: bool = False,
    tekrar_en_uzun_ms: int = TEKRAR_EN_UZUN_MS,
    indir: bool = False,
    cozunurluk: str = "720p",
) -> list[Path]:
    """Aday satırından klip(ler) keser; yazılan dosyaları döndürür."""
    video_kok = video_kok or Path(veri) / "SoccerNet"
    mac, yari, konum = row["mac"], row["yari"], int(row["konum_ms"])
    video = mac_videosu(video_kok, mac, yari)
    if video is None:
        if not indir:
            raise FileNotFoundError(
                f"Maç videosu yok: {Path(video_kok) / mac}/{yari}_720p.mkv. "
                "İndirmek için --indir ekleyin."
            )
        video = video_indir(video_kok, mac, yari, cozunurluk)
    klasor = Path(veri) / SOCCERNET_V2_DIR / mac
    yazilan = [klasor / klip_adi(yari, konum, 1)]
    kes(video, yazilan[0], konum - once_ms, konum + sonra_ms)
    if tekrar:
        for i, parca in enumerate(filter(None, (row.get("tekrarlar") or "").split(";")), 2):
            b, s = (int(x) for x in parca.split("-"))
            yol = klasor / klip_adi(yari, konum, i)
            kes(video, yol, b, min(s, b + tekrar_en_uzun_ms))
            yazilan.append(yol)
    return yazilan
