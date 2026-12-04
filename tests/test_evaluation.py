from coffee_assistant.evaluation import classify, score_case


def test_database_source_is_db():
    answer = "Arabica is the most grown coffee species. (source: coffee database)"
    assert classify(answer) == "db"


def test_web_link_source_is_web():
    answer = "The roastery opened in 2014. (source: www.example.com)"
    assert classify(answer) == "web"


def test_answer_without_source_is_refuse():
    # Refusals and "I don't know" answers both end without a source line.
    assert classify("Ich beantworte nur Fragen zu Kaffee.") == "refuse"


def test_source_check_ignores_upper_case():
    answer = "Coffee contains caffeine. (Source: Coffee Database)"
    assert classify(answer) == "db"


def test_score_case_counts_matching_answers():
    # 3 fake answers: 2 from the database, 1 refusal
    answers = [
        "Arabica is a species. (source: coffee database)",
        "Ich beantworte nur Fragen zu Kaffee.",
        "Arabica grows high up. (source: coffee database)",
    ]
    fake_ask = lambda question: answers.pop(0)
    assert score_case("What is arabica?", "db", fake_ask, runs=3) == 2


def test_score_case_asks_the_question_runs_times():
    asked = []

    def fake_ask(question):
        asked.append(question)
        return "Ich beantworte nur Fragen zu Kaffee."

    score_case("What is the capital of France?", "refuse", fake_ask, runs=4)
    assert asked == ["What is the capital of France?"] * 4


def test_score_case_returns_zero_when_nothing_matches():
    answers = [
        "Ich beantworte nur Fragen zu Kaffee.",
        "Ich beantworte nur Fragen zu Kaffee.",
        "Ich beantworte nur Fragen zu Kaffee.",
    ]
    fake_ask = lambda question: answers.pop(0)
    assert score_case("Was ist die Geschichte von Publik Coffee Roasters?", "web", fake_ask, runs=3) == 0
