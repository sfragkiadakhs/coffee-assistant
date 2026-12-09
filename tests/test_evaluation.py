from coffee_assistant.evaluation import classify, score_case, hit_rate, mrr, evaluate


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


def test_hit_rate_is_share_of_questions_with_a_hit():
    relevance_total = [[True, False, False, False],
                       [False, False, True, False],
                       [True, False, False, False],
                       [False, False, False, False]]
    assert hit_rate(relevance_total) == 0.75


def test_hit_rate_is_zero_when_no_question_has_a_hit():
    relevance_total = [[False, False, False, False],
                       [False, False, False, False],
                       [False, False, False, False],
                       [False, False, False, False]]
    assert hit_rate(relevance_total) == 0


def test_hit_rate_ignores_the_rank_of_the_hit():
    hit_at_rank_2 = [[False, True, False, False, False, False, False, False, False, False]]
    hit_at_rank_4 = [[False, False, False, True, False, False, False, False, False, False]]
    assert hit_rate(hit_at_rank_2) == hit_rate(hit_at_rank_4)
    assert hit_rate(hit_at_rank_2) == 1.0


def test_mrr_is_average_of_one_over_rank():
    # ranks 1, 2, not found, 4: (1 + 1/2 + 0 + 1/4) / 4 = 0.4375
    relevance_total = [[True, False, False, False],
                       [False, True, False, False],
                       [False, False, False, False],
                       [False, False, False, True]]
    assert mrr(relevance_total) == 0.4375


def test_mrr_is_zero_when_no_question_has_a_hit():
    relevance_total = [[False, False, False, False],
                       [False, False, False, False]]
    assert mrr(relevance_total) == 0


def test_mrr_is_lower_when_the_hit_is_further_down():
    hit_at_rank_2 = [[False, True, False, False]]
    hit_at_rank_4 = [[False, False, False, True]]
    assert mrr(hit_at_rank_2) == 0.5
    assert mrr(hit_at_rank_4) == 0.25


def test_mrr_counts_only_the_first_hit():
    multiple_hit = [[False, True, True, False]]

    assert mrr(multiple_hit) == 0.5


def test_evaluate_works():
    ground_truth = [
        {"question": "What is arabica?", "chunk_id": "1"},
        {"question": "What is robusta?", "chunk_id": "2"},
    ]
    
    results_per_question = {
        "What is arabica?": [{"chunk_id": "1"}, {"chunk_id": "5"}],  # right chunk at rank 1
        "What is robusta?": [{"chunk_id": "3"}, {"chunk_id": "4"}],  # right chunk "2" missing
    }

    def fake_search(q):
        # q is one ground-truth item, so look up its question
        return results_per_question[q["question"]]

    result = evaluate(ground_truth, fake_search)

    assert result == {"hit_rate": 0.5, "mrr": 0.5}