"""Çok açılı inceleme ve etiketleme penceresi (PySide6).

Kısayollar:
    Boşluk        oynat / duraklat
    ← / →         bir kare geri / ileri   (Shift ile 1 saniye)
    1 / 2 / 3 / 4 açı seç
    B / T / S     seçili açıda başlangıç / temas / son işaretle
    H             temas anına hizalamayı aç / kapat
    Ctrl+O        video aç   ·   Ctrl+S  kaydet   ·   Ctrl+N  yeni pozisyon
    Ctrl+E        kayıtlı olayı aç ve düzenle
    PgDn / PgUp   aday listesinde sıradaki (geç) / önceki aday
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from faul_analizi.app import aday as aday_mod
from faul_analizi.app import olay

VIDEO_FILTER = "Videolar (*.mp4 *.mkv *.avi *.mov *.webm);;Tüm dosyalar (*)"
SPEEDS = [("0.25×", 0.25), ("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0)]
DRIFT_MS = 60


def fmt_ms(ms: int | None) -> str:
    if ms is None:
        return "—"
    s, msr = divmod(int(ms), 1000)
    m, s = divmod(s, 60)
    return f"{m:02d}:{s:02d}.{msr:03d}"


class VideoPane(QFrame):
    """Tek bir kamera açısı: video, oynatıcı ve işaret bilgisi."""

    def __init__(self, index: int, path: Path, on_select) -> None:
        super().__init__()
        self.index = index
        self.marks = olay.ViewMarks(path=path, fps=olay.probe_fps(path))
        self._on_select = on_select

        self.video = QVideoWidget()
        self.video.setMinimumSize(320, 180)
        self.audio = QAudioOutput()
        self.audio.setMuted(True)
        self.player = QMediaPlayer()
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video)
        self.player.setSource(QUrl.fromLocalFile(str(path)))

        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.title)
        layout.addWidget(self.video, 1)
        self.video.installEventFilter(self)
        self.set_selected(False)
        self.refresh()

    def eventFilter(self, obj, event):  # noqa: N802 (Qt adı)
        if event.type() == event.Type.MouseButtonPress:
            self._on_select(self.index)
        return False

    def mousePressEvent(self, event):  # noqa: N802
        self._on_select(self.index)
        super().mousePressEvent(event)

    def set_selected(self, selected: bool) -> None:
        color = "#2f81f7" if selected else "#444"
        self.setStyleSheet(f"VideoPane {{ border: 3px solid {color}; border-radius: 4px; }}")

    def refresh(self) -> None:
        m = self.marks
        self.title.setText(
            f"Açı {self.index + 1} · {m.path.name} · {m.fps:.2f} fps   "
            f"B {fmt_ms(m.start_ms)}   T {fmt_ms(m.contact_ms)}   S {fmt_ms(m.end_ms)}"
        )

    @property
    def frame_ms(self) -> float:
        return 1000.0 / self.marks.fps

    def close_media(self) -> None:
        self.player.stop()
        self.player.setSource(QUrl())


class Inceleme(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Faul Analizi · İnceleme ve Etiketleme")
        self.resize(1400, 820)
        self.settings = QSettings("var-karar-destek", "inceleme")
        self.panes: list[VideoPane] = []
        self.selected = 0
        self.offsets: list[int] = []
        self._slider_dragging = False
        self.editing_id: str | None = None  # düzenlenen kayıtlı olay
        self._mvfoul_splits: dict[str, str] = {}
        self.adaylar: list[aday_mod.Aday] = []  # açık aday listesi
        self.aday_i = -1
        self.aday_dosya: Path | None = None

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.placeholder = QLabel(f"Video açmak için Ctrl+O (en fazla {olay.MAX_VIEWS} açı).")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.grid.addWidget(self.placeholder, 0, 0)

        splitter = QSplitter()
        splitter.addWidget(self._build_video_side())
        splitter.addWidget(self._build_label_panel())
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        self.sync_timer = QTimer(self)
        self.sync_timer.setInterval(250)
        self.sync_timer.timeout.connect(self._correct_drift)
        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(40)
        self.ui_timer.timeout.connect(self._update_position_ui)
        self.ui_timer.start()

        self._shortcuts()
        self.statusBar().showMessage("Hazır.")

    # ---------- arayüz ----------
    def _build_video_side(self) -> QWidget:
        side = QWidget()
        v = QVBoxLayout(side)
        v.addWidget(self.grid_host, 1)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_slider_dragging", True))
        self.slider.sliderReleased.connect(self._slider_released)
        self.slider.sliderMoved.connect(self._seek_all)
        self.time_label = QLabel("00:00.000 / 00:00.000")
        row1 = QHBoxLayout()
        row1.addWidget(self.slider, 1)
        row1.addWidget(self.time_label)
        v.addLayout(row1)

        row2 = QHBoxLayout()
        b_open = QPushButton("Video aç…")
        b_open.setToolTip(
            "Tek dosya seçerseniz aynı pozisyonun diğer açıları (_aci1, _aci2…) da açılır."
        )
        b_open.clicked.connect(self.open_videos)
        b_add = QPushButton("Açı ekle…")
        b_add.clicked.connect(self.add_view)
        self.b_play = QPushButton("Oynat")
        self.b_play.clicked.connect(self.toggle_play)
        b_prev = QPushButton("◀ Kare")
        b_prev.clicked.connect(lambda: self.step(-1))
        b_next = QPushButton("Kare ▶")
        b_next.clicked.connect(lambda: self.step(1))
        self.speed = QComboBox()
        for name, _ in SPEEDS:
            self.speed.addItem(name)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self._apply_speed)
        self.align = QCheckBox("Temasa hizala (H)")
        self.align.toggled.connect(self._on_align)
        for w in (
            b_open,
            b_add,
            self.b_play,
            b_prev,
            b_next,
            QLabel("Hız:"),
            self.speed,
            self.align,
        ):
            row2.addWidget(w)
        row2.addStretch(1)
        for kind, text in (("B", "B başlangıç"), ("T", "T temas"), ("S", "S son")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, k=kind: self.mark(k))
            row2.addWidget(b)
        v.addLayout(row2)
        return side

    def _build_label_panel(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)

        karar = QGroupBox("Karar")
        f = QFormLayout(karar)
        self.c_offence = self._combo(olay.OFFENCE_TR)
        self.c_action = self._combo(olay.ACTION_TR)
        self.c_severity = self._combo(olay.SEVERITY_TR)
        f.addRow("Faul mü?*", self.c_offence)
        f.addRow("Müdahale türü", self.c_action)
        f.addRow("Şiddet", self.c_severity)
        v.addWidget(karar)

        kaynak = QGroupBox("Kaynak (video depoya girmez)")
        f2 = QFormLayout(kaynak)
        self.c_source = QComboBox()
        for tr, value in olay.SOURCE_TR.items():
            self.c_source.addItem(tr, value)
        self._set_combo(self.c_source, self.settings.value("source", "soccernet_v2", str))
        self.c_split = QComboBox()
        for tr, value in olay.SPLIT_TR.items():
            self.c_split.addItem(tr, value)
        self.c_split.setToolTip(
            "Eklenen veri varsayılan olarak eğitime girer. SoccerNet-v2 maçı MVFoul'da "
            "başka bir bölümdeyse o bölüm kullanılır (sızıntı olmasın diye)."
        )
        f2.addRow("Veri kaynağı", self.c_source)
        f2.addRow("Kullanım", self.c_split)
        self.e_match = QLineEdit(placeholderText="Galatasaray - Fenerbahçe")
        self.e_comp = QLineEdit(placeholderText="Süper Lig 2025-26")
        self.e_date = QLineEdit(placeholderText="2026-03-14")
        self.e_minute = QLineEdit(placeholderText="67")
        self.e_url = QLineEdit(placeholderText="https://…")
        for name, w in (
            ("Maç", self.e_match),
            ("Organizasyon", self.e_comp),
            ("Tarih", self.e_date),
            ("Dakika", self.e_minute),
            ("Bağlantı", self.e_url),
        ):
            f2.addRow(name, w)
        v.addWidget(kaynak)

        diger = QGroupBox("Diğer")
        f3 = QFormLayout(diger)
        self.e_annotator = QLineEdit(self.settings.value("annotator", "", str))
        self.e_notes = QPlainTextEdit()
        self.e_notes.setPlaceholderText("Kural maddesi, tartışmalı noktalar…")
        self.e_notes.setMaximumHeight(90)
        default_out = self.settings.value("labels_file", str(olay.default_labels_file()), str)
        if (
            Path(default_out).name == "internet_pozisyonlar.jsonl"
        ):  # eski dosya ek_olaylar'a taşındı
            default_out = str(olay.default_labels_file())
        self.e_out = QLineEdit(default_out)
        b_out = QPushButton("…")
        b_out.setFixedWidth(30)
        b_out.clicked.connect(self._choose_out)
        out_row = QHBoxLayout()
        out_row.addWidget(self.e_out, 1)
        out_row.addWidget(b_out)
        f3.addRow("Etiketleyen", self.e_annotator)
        f3.addRow("Not", self.e_notes)
        f3.addRow("Etiket dosyası", out_row)
        v.addWidget(diger)

        b_save = QPushButton("Kaydet (Ctrl+S)")
        b_save.clicked.connect(self.save)
        b_new = QPushButton("Yeni pozisyon (Ctrl+N)")
        b_new.clicked.connect(self.new_event)
        b_open = QPushButton("Kayıtlı olayı aç / düzenle (Ctrl+E)")
        b_open.clicked.connect(self.open_saved)
        self.edit_label = QLabel()
        self.edit_label.setTextFormat(Qt.TextFormat.PlainText)
        self.edit_label.setWordWrap(True)
        v.addWidget(b_save)
        v.addWidget(b_new)
        v.addWidget(b_open)
        v.addWidget(self.edit_label)

        aday_kutu = QGroupBox("Aday listesi (SoccerNet-v2)")
        av = QVBoxLayout(aday_kutu)
        b_aday = QPushButton("Aday listesi aç…")
        b_aday.setToolTip(
            "labels/adaylar/<konu>.csv: klibi kesilmiş adaylar sırayla açılır; faul ve "
            "hakemin kartı hazır gelir. Türü seçip kaydedin ya da PgDn ile geçin."
        )
        b_aday.clicked.connect(self.open_candidates)
        nav = QHBoxLayout()
        b_onceki = QPushButton("◀ Önceki (PgUp)")
        b_onceki.clicked.connect(lambda: self.goto_candidate(self.aday_i - 1))
        b_sonraki = QPushButton("Geç / sıradaki (PgDn) ▶")
        b_sonraki.clicked.connect(lambda: self.goto_candidate(self.aday_i + 1))
        nav.addWidget(b_onceki)
        nav.addWidget(b_sonraki)
        self.aday_label = QLabel("Liste açık değil.")
        self.aday_label.setTextFormat(Qt.TextFormat.PlainText)
        self.aday_label.setWordWrap(True)
        av.addWidget(b_aday)
        av.addLayout(nav)
        av.addWidget(self.aday_label)
        v.addWidget(aday_kutu)
        self.count_label = QLabel()
        v.addWidget(self.count_label)
        v.addStretch(1)
        self._update_count()
        return panel

    @staticmethod
    def _set_combo(combo: QComboBox, value) -> None:
        i = combo.findData(value)
        combo.setCurrentIndex(max(0, i))

    @staticmethod
    def _combo(mapping: dict[str, str]) -> QComboBox:
        c = QComboBox()
        c.addItem("— seçin —", None)
        for tr, value in mapping.items():
            c.addItem(tr, value)
        return c

    def _shortcuts(self) -> None:
        def sc(key, fn):
            QShortcut(QKeySequence(key), self, activated=fn)

        sc(Qt.Key.Key_Space, self.toggle_play)
        sc(Qt.Key.Key_Left, lambda: self.step(-1))
        sc(Qt.Key.Key_Right, lambda: self.step(1))
        sc("Shift+Left", lambda: self.step_ms(-1000))
        sc("Shift+Right", lambda: self.step_ms(1000))
        for i in range(olay.MAX_VIEWS):
            sc(str(i + 1), lambda i=i: self.select(i))
        for k in "BTS":
            sc(k, lambda k=k: self.mark(k))
        sc("H", self.align.toggle)
        sc(QKeySequence.StandardKey.Open, self.open_videos)
        sc(QKeySequence.StandardKey.Save, self.save)
        sc(QKeySequence.StandardKey.New, self.new_event)
        sc("Ctrl+E", self.open_saved)
        sc(Qt.Key.Key_PageDown, lambda: self.goto_candidate(self.aday_i + 1))
        sc(Qt.Key.Key_PageUp, lambda: self.goto_candidate(self.aday_i - 1))

    # ---------- video ----------
    def open_videos(self) -> None:
        start = self.settings.value("last_dir", str(olay.default_data_dir()), str)
        files, _ = QFileDialog.getOpenFileNames(
            self, f"Açıları seçin (en fazla {olay.MAX_VIEWS})", start, VIDEO_FILTER
        )
        if not files:
            return
        self._set_editing(None)
        paths = [Path(p) for p in files]
        if len(paths) == 1:
            siblings = olay.sibling_angles(paths[0])
            if len(siblings) > 1:
                paths = siblings
        self.load_videos(paths)

    def add_view(self) -> None:
        if len(self.panes) >= olay.MAX_VIEWS:
            self.statusBar().showMessage(f"En fazla {olay.MAX_VIEWS} açı açılabilir.", 5000)
            return
        start = self.settings.value("last_dir", str(olay.default_data_dir()), str)
        path, _ = QFileDialog.getOpenFileName(self, "Açı ekle", start, VIDEO_FILTER)
        if not path:
            return
        if not self.panes:
            self.load_videos([Path(path)])
            return
        self.pause()
        i = len(self.panes)
        pane = VideoPane(i, Path(path), self.select)
        pane.player.durationChanged.connect(self._update_slider_range)
        self.panes.append(pane)
        self.grid.addWidget(pane, i // 2, i % 2)
        self._apply_speed()
        self._recompute_offsets()
        self.select(i)
        self.statusBar().showMessage(f"Açı {i + 1} eklendi; işaretler korundu.", 4000)

    def load_videos(self, paths: list[Path]) -> None:
        if len(paths) > olay.MAX_VIEWS:
            self.statusBar().showMessage(f"İlk {olay.MAX_VIEWS} video açıldı.", 5000)
            paths = paths[: olay.MAX_VIEWS]
        self._clear_panes()
        self.placeholder.hide()
        self.settings.setValue("last_dir", str(paths[0].parent))
        for i, p in enumerate(paths):
            pane = VideoPane(i, p, self.select)
            pane.player.durationChanged.connect(self._update_slider_range)
            self.panes.append(pane)
            self.grid.addWidget(pane, i // 2, i % 2)
        self._apply_speed()
        self.select(0)
        self._recompute_offsets()
        self._guess_source(paths[0])
        self.statusBar().showMessage(f"{len(paths)} açı yüklendi. Temas anını T ile işaretleyin.")

    def _guess_source(self, path: Path) -> None:
        """Klip soccernet_v2/ altındaysa kaynağı SoccerNet-v2 yapar, değilse internet."""
        if olay.soccernet_game(path, olay.default_data_dir()):
            self._set_combo(self.c_source, "soccernet_v2")
        elif self.c_source.currentData() == "soccernet_v2":
            self._set_combo(self.c_source, "internet")

    def _clear_panes(self) -> None:
        self.pause()
        for pane in self.panes:
            pane.close_media()
            self.grid.removeWidget(pane)
            pane.deleteLater()
        self.panes = []
        self.offsets = []

    @property
    def master(self) -> VideoPane | None:
        return self.panes[self.selected] if self.panes else None

    def select(self, idx: int) -> None:
        if idx >= len(self.panes):
            return
        self.selected = idx
        for p in self.panes:
            p.set_selected(p.index == idx)
        self._update_slider_range()

    def is_playing(self) -> bool:
        m = self.master
        return bool(m) and m.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def toggle_play(self) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def _linked(self) -> bool:
        """Açılar yalnızca temasa hizalıyken (en az iki T) birlikte hareket eder.

        Hizalama kapalıyken her açı bağımsızdır: tek videodan iki açı (canlı +
        tekrar) işaretlenirken birinde gezinmek diğerini kaydırmaz.
        """
        return (
            self.align.isChecked() and sum(p.marks.contact_ms is not None for p in self.panes) >= 2
        )

    def play(self) -> None:
        if not self.panes:
            return
        self._sync_to_master()
        for p in self.panes if self._linked() else [self.master]:
            p.player.play()
        if self._linked():
            self.sync_timer.start()
        self.b_play.setText("Duraklat")

    def pause(self) -> None:
        self.sync_timer.stop()
        for p in self.panes:
            p.player.pause()
        self.b_play.setText("Oynat")
        self._sync_to_master()

    def step(self, frames: int) -> None:
        if self.master:
            self.step_ms(round(frames * self.master.frame_ms))

    def step_ms(self, delta: int) -> None:
        m = self.master
        if not m:
            return
        self.pause()
        self._seek_all(max(0, m.player.position() + delta))

    def _seek_all(self, master_ms: int) -> None:
        if not self.panes:
            return
        if not self._linked():
            self.master.player.setPosition(max(0, int(master_ms)))
            return
        positions = olay.synced_positions(int(master_ms), self.selected, self.offsets)
        for p, pos in zip(self.panes, positions, strict=True):
            p.player.setPosition(pos)

    def _sync_to_master(self) -> None:
        if self.master and self._linked():
            self._seek_all(self.master.player.position())

    def _correct_drift(self) -> None:
        m = self.master
        if not m or not self._linked():
            return
        target = olay.synced_positions(m.player.position(), self.selected, self.offsets)
        for p, pos in zip(self.panes, target, strict=True):
            if p is not m and abs(p.player.position() - pos) > DRIFT_MS:
                p.player.setPosition(pos)

    def _apply_speed(self) -> None:
        rate = SPEEDS[self.speed.currentIndex()][1]
        for p in self.panes:
            p.player.setPlaybackRate(rate)

    def _recompute_offsets(self) -> None:
        views = [p.marks for p in self.panes]
        self.offsets = olay.alignment_offsets(views) if self.align.isChecked() else [0] * len(views)
        self._sync_to_master()
        if self.align.isChecked() and self.panes:
            if sum(p.marks.contact_ms is not None for p in self.panes) < 2:
                self.statusBar().showMessage("Hizalama için en az iki açıda T işaretleyin.", 5000)
            else:
                self.statusBar().showMessage("Açılar temas anına hizalandı.", 3000)

    def _on_align(self, checked: bool) -> None:
        """H / "Temasa hizala": açılar hizalanır ve hepsi temas anına gider."""
        self._recompute_offsets()
        m = self.master
        if not checked or not m or not self._linked():
            return
        self.pause()
        hedef = m.marks.contact_ms
        if hedef is None:  # seçili açıda T yoksa ilk işaretli açının temasına git
            ilk = next(p for p in self.panes if p.marks.contact_ms is not None)
            hedef = ilk.marks.contact_ms - self.offsets[ilk.index] + self.offsets[m.index]
        self._seek_all(hedef)

    def _slider_released(self) -> None:
        self._slider_dragging = False
        self._seek_all(self.slider.value())

    def _update_slider_range(self, *_):
        if self.master:
            self.slider.setRange(0, max(0, self.master.player.duration()))

    def _update_position_ui(self) -> None:
        m = self.master
        if not m:
            return
        pos = m.player.position()
        if not self._slider_dragging:
            self.slider.blockSignals(True)
            self.slider.setValue(pos)
            self.slider.blockSignals(False)
        frame = olay.ms_to_frame(pos, m.marks.fps)
        self.time_label.setText(f"{fmt_ms(pos)} / {fmt_ms(m.player.duration())}  · kare {frame}")

    # ---------- işaret ve kayıt ----------
    def mark(self, kind: str) -> None:
        m = self.master
        if not m:
            return
        m.marks.mark(kind, m.player.position())
        m.refresh()
        if kind == "T":
            self._recompute_offsets()
        name = {"B": "Başlangıç", "T": "Temas", "S": "Son"}[kind]
        self.statusBar().showMessage(
            f"Açı {m.index + 1}: {name} = {fmt_ms(m.player.position())}", 3000
        )

    def _draft(self) -> olay.EventDraft:
        return olay.EventDraft(
            views=[p.marks for p in self.panes],
            offence=self.c_offence.currentData(),
            action=self.c_action.currentData(),
            severity=self.c_severity.currentData(),
            source_info={
                "match": self.e_match.text(),
                "competition": self.e_comp.text(),
                "date": self.e_date.text(),
                "minute": self.e_minute.text(),
                "url": self.e_url.text(),
            },
            notes=self.e_notes.toPlainText(),
            annotator=self.e_annotator.text(),
        )

    def _mvfoul(self) -> dict[str, str]:
        if not self._mvfoul_splits:  # veri sonradan dönüştürülmüş olabilir
            self._mvfoul_splits = olay.load_mvfoul_splits(olay.default_mvfoul_dir())
        return self._mvfoul_splits

    def _set_editing(self, event_id: str | None) -> None:
        self.editing_id = event_id
        self.edit_label.setText(f"Düzenleniyor: {event_id}" if event_id else "")

    def save(self) -> None:
        draft = self._draft()
        problems = olay.check_draft(draft)
        if problems:
            QMessageBox.warning(self, "Eksik bilgi", "\n".join(problems))
            return
        source = self.c_source.currentData()
        data_dir = olay.default_data_dir()
        out = Path(self.e_out.text().strip() or olay.default_labels_file())
        try:
            mvfoul = self._mvfoul() if source == "soccernet_v2" else None
            group, split = olay.resolve_source(
                source, draft.views, data_dir, mvfoul, self.c_split.currentData()
            )
            event = olay.build_event(
                draft,
                data_dir,
                source=source,
                split=split,
                group_id=group,
                event_id=self.editing_id,
            )
            conflict = olay.split_conflict(event, olay.read_events(out))
            if conflict:
                raise ValueError(conflict)
            updated = olay.upsert_event(event, out)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Kaydedilemedi", str(exc))
            return
        self.settings.setValue("annotator", self.e_annotator.text())
        self.settings.setValue("labels_file", str(out))
        self.settings.setValue("source", source)
        # Yeni kayıttan sonra düzenleme moduna geçilmez ve işaretler temizlenir: aynı
        # videodaki sıradaki pozisyon temiz başlar ve yeni satır olur. Ctrl+E ile
        # açılan olay ise kaydedildikten sonra da düzenlenebilir.
        yeni = self.editing_id is None
        if yeni:
            self._clear_marks()
        self._update_count()
        where = {
            "train": "eğitim",
            "val": "doğrulama",
            "test": "test",
            "independent": "bağımsız test",
        }
        note = ""
        if split != self.c_split.currentData():
            note = " (maç MVFoul'da bu bölümde olduğu için)"
        self.statusBar().showMessage(
            f"{'Güncellendi' if updated else 'Kaydedildi'}: {event['event_id']} → "
            f"{where.get(split, split)}{note} · {out}"
            + ("" if updated else " · işaretler temizlendi, sıradaki pozisyonu işaretleyin"),
            10000,
        )
        if yeni and self.adaylar and self.aday_i >= 0:
            self.goto_candidate(self.aday_i + 1, f"Kaydedildi: {event['event_id']}. ")

    def _clear_marks(self) -> None:
        self.align.setChecked(False)
        for p in self.panes:
            p.marks.start_ms = p.marks.contact_ms = p.marks.end_ms = None
            p.refresh()
        self._recompute_offsets()

    def open_saved(self) -> None:
        out = Path(self.e_out.text().strip() or olay.default_labels_file())
        try:
            events = olay.read_events(out)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Okunamadı", str(exc))
            return
        if not events:
            self.statusBar().showMessage(f"{out} içinde kayıtlı olay yok.", 5000)
            return
        titles = [olay.event_title(e) for e in events]
        choice, ok = QInputDialog.getItem(
            self, "Kayıtlı olayı aç", "Düzenlenecek olay:", titles, len(titles) - 1, False
        )
        if not ok:
            return
        event = events[titles.index(choice)]
        draft = olay.event_to_draft(event, olay.default_data_dir())
        missing = [str(v.path) for v in draft.views if not v.path.exists()]
        if missing:
            QMessageBox.warning(
                self,
                "Video bulunamadı",
                "Bu olayın videoları bilgisayarınızda yok:\n" + "\n".join(missing),
            )
            return
        self.load_videos([v.path for v in draft.views])
        for pane, saved in zip(self.panes, draft.views, strict=False):
            pane.marks.fps = saved.fps
            pane.marks.start_ms = saved.start_ms
            pane.marks.contact_ms = saved.contact_ms
            pane.marks.end_ms = saved.end_ms
            pane.refresh()
        self._recompute_offsets()
        self._set_combo(self.c_offence, draft.offence)
        self._set_combo(self.c_action, draft.action)
        self._set_combo(self.c_severity, draft.severity)
        self._set_combo(self.c_source, event.get("source"))
        self._set_combo(
            self.c_split, "independent" if event.get("split") == "independent" else "train"
        )
        info = draft.source_info
        self.e_match.setText(info.get("match", ""))
        self.e_comp.setText(info.get("competition", ""))
        self.e_date.setText(info.get("date", ""))
        self.e_minute.setText(info.get("minute", ""))
        self.e_url.setText(info.get("url", ""))
        self.e_notes.setPlainText(draft.notes)
        if draft.annotator:
            self.e_annotator.setText(draft.annotator)
        self._set_editing(event["event_id"])
        self.statusBar().showMessage("Kayıtlı olay açıldı. Düzeltip Ctrl+S ile kaydedin.", 6000)

    # ---------- aday listesi ----------
    def open_candidates(self) -> None:
        start = self.settings.value(
            "aday_dosya", str(olay.default_labels_file().parent / "adaylar"), str
        )
        path, _ = QFileDialog.getOpenFileName(self, "Aday listesi", start, "Aday listesi (*.csv)")
        if not path:
            return
        try:
            adaylar = aday_mod.aday_listesi(Path(path), olay.default_data_dir())
        except (OSError, KeyError, ValueError) as exc:
            QMessageBox.critical(self, "Okunamadı", f"{path}: {exc}")
            return
        if not adaylar:
            QMessageBox.information(
                self,
                "Klip yok",
                "Bu listenin hiçbir adayının klibi kesilmemiş.\n"
                "Önce scripts/klip_kes.py ile klipleri kesin (docs/veri-ekleme.md).",
            )
            return
        self.adaylar, self.aday_dosya = adaylar, Path(path)
        self.settings.setValue("aday_dosya", path)
        sira = self.settings.value(f"aday_sira/{Path(path).name}", 0, int)
        self.goto_candidate(min(max(0, sira), len(adaylar) - 1))

    def goto_candidate(self, i: int, onek: str = "") -> None:
        if not self.adaylar:
            self.statusBar().showMessage("Önce aday listesi açın.", 4000)
            return
        if not 0 <= i < len(self.adaylar):
            self.statusBar().showMessage(
                onek + ("Listenin sonu." if i >= len(self.adaylar) else "Listenin başı."), 6000
            )
            return
        a = self.adaylar[i]
        self.aday_i = i
        self.settings.setValue(f"aday_sira/{self.aday_dosya.name}", i)
        self.new_event()
        self.load_videos(olay.sibling_angles(a.klip))
        self._set_combo(self.c_offence, "offence")  # hakem faul vermiş (damga)
        self._set_combo(self.c_severity, a.siddet)
        self._set_combo(self.c_source, "soccernet_v2")
        info = a.source_info
        self.e_match.setText(info["match"])
        self.e_comp.setText(info["competition"])
        self.e_date.setText(info["date"])
        self.e_minute.setText(info["minute"])
        self.e_notes.setPlainText(a.not_metni(self.aday_dosya.stem))
        try:
            kayitli = aday_mod.kaydedilmis_klipler(
                olay.read_events(Path(self.e_out.text().strip() or olay.default_labels_file()))
            )
        except (OSError, ValueError):
            kayitli = set()
        durum = (
            " · ✓ bu klip kayıtlı"
            if aday_mod.klip_anahtari(a, olay.default_data_dir()) in kayitli
            else ""
        )
        kart = {"no_card": "kart yok", "yellow": "sarı", "red": "kırmızı"}[a.siddet]
        self.aday_label.setText(
            f"Aday {i + 1}/{len(self.adaylar)} · {info['match']} · {info['minute']}\n"
            f"Hakem: faul, {kart}{durum}"
        )
        self.statusBar().showMessage(
            onek + "Türü seçip T'leri işaretleyin ve kaydedin; değilse PgDn ile geçin.", 8000
        )

    def new_event(self) -> None:
        self._set_editing(None)
        self._clear_panes()
        self.placeholder.show()
        for c in (self.c_offence, self.c_action, self.c_severity):
            c.setCurrentIndex(0)
        for e in (self.e_minute, self.e_url):
            e.clear()  # maç, organizasyon ve tarih aynı maçtan sonraki pozisyon için kalır
        self.e_notes.clear()
        self.statusBar().showMessage("Yeni pozisyon. Maç bilgisi korundu.", 4000)

    def _choose_out(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Etiket dosyası", self.e_out.text(), "JSON Lines (*.jsonl)"
        )
        if path:
            self.e_out.setText(path)
            self._update_count()

    def _update_count(self) -> None:
        try:
            n = len(olay.read_events(Path(self.e_out.text())))
        except (OSError, ValueError):
            n = 0
        self.count_label.setText(f"Bu dosyada {n} pozisyon var.")

    def closeEvent(self, event):  # noqa: N802
        self._clear_panes()
        super().closeEvent(event)
