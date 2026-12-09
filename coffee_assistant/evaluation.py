def classify(answer):
    """Say what kind of answer the bot gave: "db", "web" or "refuse"."""
    if "source: coffee database" in answer.lower():
        return "db"
    if "source:" in answer.lower():
        return "web"
    return "refuse"


def score_case(question, expected, ask, runs=3):
    """Ask the same question `runs` times and count how often the answer type is `expected`."""
    counter = 0
    for _ in range(runs):
        answer = ask(question)
        if classify(answer) == expected:
            counter += 1
    return counter


def hit_rate(relevance_total):
    """Fraction of questions whose right chunk is anywhere in the results (position ignored)."""
    cnt = 0

    for line in relevance_total:
        if True in line:
            cnt = cnt + 1

    return cnt / len(relevance_total)


def mrr(relevance_total):
    """Mean Reciprocal Rank: average of 1/rank of the right chunk (0 if it wasn't found)."""
    total_score = 0.0

    for line in relevance_total:
        for rank, relevant in enumerate(line, start=1):
            if relevant:
                total_score = total_score + 1 / rank
                break

    return total_score / len(relevance_total)


def evaluate(ground_truth, search_function):
    """Run a search over every ground-truth question and return its hit rate and MRR."""
    relevance_total = []

    for q in ground_truth:
        chunk_id = q['chunk_id']
        results = search_function(q)
        relevance = [d['chunk_id'] == chunk_id for d in results]
        relevance_total.append(relevance)

    return {
        'hit_rate': hit_rate(relevance_total),
        'mrr': mrr(relevance_total),
    }