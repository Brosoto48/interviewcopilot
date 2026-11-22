"""Your own speech must never reach the transcript, the clipboard or an export."""

from modules.live_session import CANDIDATE, INTERVIEWER, LiveSession
from modules.question_detector import QuestionDetector
from modules.transcript_export import to_text, transcript_lines

CONVERSATION = [
    (INTERVIEWER, 0.0, "Tell me about yourself."),
    (
        CANDIDATE,
        3.0,
        "I'm an Information Systems graduate with experience in data processing.",
    ),
    (INTERVIEWER, 9.0, "What experience do you have in data management?"),
    (CANDIDATE, 13.0, "I worked with supplier and buyer master data."),
]


def _build() -> LiveSession:
    session = LiveSession(detector=QuestionDetector())
    for speaker, start, text in CONVERSATION:
        session.add_transcript(text, speaker, start=start)
    return session


def test_transcript_shows_only_the_interviewer():
    session = _build()

    text = session.transcript_text()

    assert "Tell me about yourself." in text
    assert "What experience do you have in data management?" in text
    assert "Information Systems graduate" not in text
    assert "supplier and buyer master data" not in text
    assert "You:" not in text
    assert len(session.lines) == 2
    assert all(line.speaker == INTERVIEWER for line in session.lines)


def test_both_interviewer_questions_are_detected_and_none_repeat():
    session = _build()

    questions = [item["question"] for item in session.questions]

    assert questions == [
        "Tell me about yourself.",
        "What experience do you have in data management?",
    ]


def test_copy_and_export_contain_only_interviewer_speech():
    session = _build()

    copied = session.transcript_text()
    exported = to_text(transcript_lines(session))

    for text in (copied, exported):
        assert "Tell me about yourself." in text
        assert "data management" in text
        assert "Information Systems graduate" not in text
        assert "supplier and buyer" not in text
        assert "You:" not in text


def test_my_speech_can_never_ask_a_question():
    session = LiveSession(detector=QuestionDetector())

    detected = session.add_transcript("What is your SQL experience?", CANDIDATE, start=1.0)

    assert detected is None
    assert session.questions == []
    assert session.transcript_text() == ""
    assert session.candidate_lines  # remembered privately, never displayed


def test_interviewer_statement_without_a_question_mark_is_kept():
    session = LiveSession(detector=QuestionDetector())

    session.add_transcript("This role is based in Manila and starts next month.", INTERVIEWER)

    assert "This role is based in Manila" in session.transcript_text()


def test_last_sentence_can_be_re_labelled_as_the_interviewer():
    session = LiveSession(detector=QuestionDetector())
    session.add_transcript(
        "Can you explain your experience with data management?", CANDIDATE, start=2.0
    )

    assert session.last_candidate_text().startswith("Can you explain")

    result = session.promote_last_candidate()

    assert result is not None
    line, detected = result
    assert line.speaker == INTERVIEWER
    assert "Can you explain your experience" in session.transcript_text()
    assert detected is not None
    assert session.questions[0]["question"].startswith("Can you explain")
    assert session.last_candidate_text() == ""


def test_interviewer_audio_leaking_into_the_microphone_is_not_offered_back():
    session = LiveSession(detector=QuestionDetector())
    session.add_transcript("What experience do you have in data management?", INTERVIEWER, start=1.0)
    # No headphones: the microphone records the same sentence a moment later.
    session.add_transcript("What experience do you have in data management?", CANDIDATE, start=1.6)

    assert session.last_candidate_text() == ""
    assert session.promote_last_candidate() is None
    assert len(session.lines) == 1


def test_overlapping_speech_is_marked_instead_of_hidden():
    session = LiveSession(detector=QuestionDetector())
    session.add_transcript("I worked with supplier master data.", CANDIDATE, start=10.0)
    session.add_transcript("How would you handle duplicate suppliers?", INTERVIEWER, start=11.0)
    session.add_transcript("Do you have any questions for us?", INTERVIEWER, start=90.0)

    first, second = session.lines

    assert first.overlap is True
    assert "overlapping speech" in first.render()
    assert second.overlap is False
    assert "overlapping" not in second.render()
    # The words are still shown: nothing is dropped just because it overlaps.
    assert "duplicate suppliers" in session.transcript_text()


def test_clear_forgets_both_sides():
    session = _build()
    assert session.candidate_lines

    session.clear()

    assert session.lines == []
    assert session.candidate_lines == []
    assert session.questions == []
