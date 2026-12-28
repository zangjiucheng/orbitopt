"""An optional first tour alongside the real Research form."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton, QVBoxLayout

from orbitopt.solve.tour import TourQuestion

from .card import text_label
from .solve_card import SolveCard

MARS = TourQuestion(("earth", "mars"), "2028-10-01", "2029-03-01", effort="quick")
_STEPS = (
    ("Choose a direct route",
     ("Set Launch from to Earth. Click Remove flybys if any are shown, then set Go to to Mars. "
     "The route preview should show only Earth and Mars.")),
    ("Set the launch window",
     ("Under Launch between, enter 2028-10-01 and 2029-03-01. Choose Quick under Effort. "
     "Keep the default flight and orbit limits to match the guide.")),
    ("Start the search",
     ("Click Solve below to run eight local searches without a model. If the search already exists, "
     "choose Go on or Show the answer. Use Tasks to find it while working elsewhere.")),
    ("Read the route",
     ("When the search finishes, open Route. Compare the flight time and total delta-v, then read the "
     "checks. Agreement between searches does not prove a minimum. Try Launch next or open the route in 3D.")),
)


class FirstTour(QFrame):
    """Teach on the live form. Only the normal Solve button can submit a question."""

    form_requested = Signal()

    def __init__(self, card: SolveCard):
        super().__init__()
        self.card = card
        self.setObjectName("firstTour")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 10, 20, 12)
        layout.setSpacing(6)
        row = QHBoxLayout()
        self.heading = text_label("", "cardTitle")
        row.addWidget(self.heading, 1)
        self.back = QPushButton("Back")
        self.next_button = QPushButton()
        self.dismiss = QPushButton("Close tutorial")
        for button in (self.back, self.next_button, self.dismiss):
            row.addWidget(button)
        layout.addLayout(row)
        self.body = text_label("", "note")
        layout.addWidget(self.body)
        self.feedback = text_label("", "cardWarning")
        layout.addWidget(self.feedback)
        self.back.clicked.connect(lambda: self.show_step(self.step - 1))
        self.next_button.clicked.connect(self._next)
        self.dismiss.clicked.connect(self.hide)
        self.step = 0
        self.hide()

    def show_step(self, step: int = 0) -> None:
        self.step = step
        title, body = _STEPS[step]
        self.heading.setText(f"First tour   {step + 1} / {len(_STEPS)}     {title}")
        self.body.setText(body)
        self.feedback.hide()
        self.back.setEnabled(step > 0)
        self.next_button.setText(("Check route", "Check settings", "Preview results guide", "Finish")[step])
        self.dismiss.setVisible(step != len(_STEPS) - 1)
        self.show()
        if step < 3:
            self.form_requested.emit()

    def _next(self) -> None:
        if self.step == 3:
            self.hide()
            return
        if self.step < 2:
            if not self.card.isVisible():
                self.form_requested.emit()
                return
            try:
                question = self.card.question()
            except ValueError:
                self._problem("Correct the highlighted fields in the form first.")
                return
            if question.planets != MARS.planets:
                self._problem("Choose Earth and Mars with no intermediate planets.")
                return
            if self.step == 1 and question != MARS:
                self._problem("Check both dates, Quick effort, no flight limit, the default leg times "
                              "and a 400 to 44,500 km arrival orbit.")
                return
        self.show_step(self.step + 1)

    def submitted(self, question: TourQuestion) -> None:
        if not self.isHidden() and question == MARS:
            self.show_step(3)

    def _problem(self, text: str) -> None:
        self.feedback.setText(text)
        self.feedback.show()
